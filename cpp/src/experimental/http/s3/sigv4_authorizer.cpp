/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/s3/sigv4_authorizer.hpp"

#include <openssl/crypto.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include "experimental/http/header_validation.hpp"
#include "experimental/http/s3/sigv4.hpp"
#include "experimental/http/uri_parser.hpp"

namespace kvikio::experimental::detail::http::s3 {

namespace {

constexpr std::string_view k_empty_sha256 =
  "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

[[nodiscard]] bool has_ascii_ctl(std::string_view sv) noexcept
{
  for (char const c : sv) {
    auto const b = static_cast<unsigned char>(c);
    if (b <= 0x1FU || b == 0x7FU) { return true; }
  }
  return false;
}

[[nodiscard]] std::pair<std::string, std::string> parse_service_endpoint(std::string_view endpoint)
{
  if (endpoint.empty()) { throw CredentialError("kvikio: SigV4 authorizer endpoint is empty"); }
  if (has_ascii_ctl(endpoint)) {
    throw CredentialError("kvikio: SigV4 authorizer endpoint contains control characters");
  }
  auto const sep = endpoint.find("://");
  if (sep == std::string_view::npos) {
    throw CredentialError(
      "kvikio: SigV4 authorizer endpoint missing scheme (expected http:// or https://)");
  }
  std::string scheme = ascii_to_lower(endpoint.substr(0, sep));
  if (scheme != "http" && scheme != "https") {
    throw CredentialError("kvikio: SigV4 authorizer endpoint scheme must be http or https");
  }
  auto const remainder = endpoint.substr(sep + 3U);
  if (remainder.find_first_of("/?#") != std::string_view::npos) {
    throw CredentialError(
      "kvikio: SigV4 authorizer endpoint must be scheme://host[:port] with no path, query, or "
      "fragment");
  }
  std::uint16_t const default_port = (scheme == "https") ? 443U : 80U;
  try {
    auto const auth = parse_authority(remainder, default_port);
    return {std::move(scheme), auth.canonical_host_header(default_port)};
  } catch (std::invalid_argument const& e) {
    throw CredentialError(std::string{"kvikio: invalid SigV4 endpoint authority: "} + e.what());
  }
}

[[nodiscard]] std::string make_canonical_uri(ObjectRef const& object)
{
  if (object.bucket.empty()) { throw CredentialError("kvikio: SigV4 authorizer empty bucket"); }
  if (object.key.empty()) { throw CredentialError("kvikio: SigV4 authorizer empty key"); }
  std::string uri = "/";
  uri += uri_encode(object.bucket, /*encode_slash=*/true);
  uri += '/';
  uri += uri_encode(object.key, /*encode_slash=*/false);
  return uri;
}

[[nodiscard]] std::string_view method_to_str(HttpMethod method)
{
  switch (method) {
    case HttpMethod::GET: return "GET";
    case HttpMethod::HEAD: return "HEAD";
  }
  throw CredentialError("kvikio: SigV4 authorizer unsupported HTTP method");
}

void validate_list_canonical_query(std::string_view canonical_query)
{
  for (char const c : canonical_query) {
    auto const b = static_cast<unsigned char>(c);
    if (b <= 0x20U || b >= 0x7FU || c == '#' || c == '?') {
      throw CredentialError(
        "kvikio: SigV4 LIST canonical query contains illegal, control, whitespace, or non-ASCII "
        "characters");
    }
  }
  for (std::size_t b = 0; b < canonical_query.size();) {
    auto const amp    = canonical_query.find('&', b);
    auto const len    = (amp == std::string_view::npos ? canonical_query.size() : amp) - b;
    auto const pair   = canonical_query.substr(b, len);
    auto const eq     = pair.find('=');
    auto const key_sv = pair.substr(0, std::min(eq, len));
    if (ascii_istarts_with(key_sv, "x-amz-")) {
      throw CredentialError("kvikio: X-Amz-* keys are forbidden in a LIST canonical query");
    }
    if (amp == std::string_view::npos) { break; }
    b = amp + 1U;
  }
}

}  // namespace

sigv4_authorizer_core::cleansed_signer::~cleansed_signer() noexcept
{
  if (!config.secret_key.empty()) {
    ::OPENSSL_cleanse(config.secret_key.data(), config.secret_key.size());
  }
  if (!config.session_token.empty()) {
    ::OPENSSL_cleanse(config.session_token.data(), config.session_token.size());
  }
}

sigv4_authorizer_core::sigv4_authorizer_core(S3Credentials credentials,
                                             std::string region,
                                             std::string endpoint)
{
  _signer.config.access_key    = std::move(credentials.access_key_id);
  _signer.config.secret_key    = std::move(credentials.secret_access_key);
  _signer.config.region        = std::move(region);
  _signer.config.session_token = std::move(credentials.session_token);

  if (_signer.config.access_key.empty() || _signer.config.secret_key.empty()) {
    throw CredentialError(
      "kvikio: SigV4 authorizer access_key_id and secret_access_key must be non-empty");
  }
  if (_signer.config.region.empty()) {
    throw CredentialError("kvikio: SigV4 authorizer region must be non-empty");
  }
  if (has_ascii_ctl(_signer.config.access_key) || has_ascii_ctl(_signer.config.secret_key) ||
      has_ascii_ctl(_signer.config.session_token) || has_ascii_ctl(_signer.config.region)) {
    throw CredentialError(
      "kvikio: SigV4 authorizer credentials and region must not contain control characters");
  }

  auto [scheme, host] = parse_service_endpoint(endpoint);
  _scheme             = std::move(scheme);
  _host               = std::move(host);
}

sigv4_authorizer_core::~sigv4_authorizer_core() noexcept = default;

AuthorizedRequest sigv4_authorizer_core::authorize_presigned(ObjectRef const& object,
                                                             HttpMethod method,
                                                             std::chrono::seconds timeout,
                                                             std::chrono::seconds default_ttl) const
{
  auto const canonical_uri = make_canonical_uri(object);
  auto const method_str    = method_to_str(method);
  auto const effective_ttl = timeout.count() > 0 ? timeout : default_ttl;

  try {
    return AuthorizedRequest{presign_url(method_str,
                                         _scheme,
                                         _host,
                                         canonical_uri,
                                         _signer.config,
                                         std::time(nullptr),
                                         effective_ttl),
                             {}};
  } catch (CredentialError const&) {
    throw;
  } catch (std::exception const& e) {
    throw CredentialError(std::string{"kvikio: SigV4PresignedAuthorizer: "} + e.what());
  }
}

AuthorizedRequest sigv4_authorizer_core::authorize_list_presigned(
  std::string_view bucket,
  std::string_view canonical_query,
  std::chrono::seconds timeout,
  std::chrono::seconds default_ttl) const
{
  if (bucket.empty()) { throw CredentialError("kvikio: SigV4 authorizer empty bucket"); }
  validate_list_canonical_query(canonical_query);
  std::string const canonical_uri = "/" + uri_encode(bucket, /*encode_slash=*/true);
  auto const effective_ttl        = timeout.count() > 0 ? timeout : default_ttl;

  try {
    return AuthorizedRequest{presign_url(/*method=*/"GET",
                                         _scheme,
                                         _host,
                                         canonical_uri,
                                         _signer.config,
                                         std::time(nullptr),
                                         effective_ttl,
                                         canonical_query),
                             {}};
  } catch (CredentialError const&) {
    throw;
  } catch (std::exception const& e) {
    throw CredentialError(std::string{"kvikio: SigV4PresignedAuthorizer: "} + e.what());
  }
}

AuthorizedRequest sigv4_authorizer_core::authorize_header(ObjectRef const& object,
                                                          HttpMethod method) const
{
  auto const canonical_uri = make_canonical_uri(object);
  auto const method_str    = method_to_str(method);

  try {
    auto signed_req = sign_request(method_str,
                                   _host,
                                   canonical_uri,
                                   /*canonical_query=*/"",
                                   k_empty_sha256,
                                   /*extra_headers=*/{},
                                   _signer.config,
                                   std::time(nullptr));
    std::string url = _scheme + "://" + _host + canonical_uri;
    return AuthorizedRequest{std::move(url), std::move(signed_req.headers)};
  } catch (CredentialError const&) {
    throw;
  } catch (std::exception const& e) {
    throw CredentialError(std::string{"kvikio: SigV4HeaderAuthorizer: "} + e.what());
  }
}

AuthorizedRequest sigv4_authorizer_core::authorize_list_header(
  std::string_view bucket, std::string_view canonical_query) const
{
  if (bucket.empty()) { throw CredentialError("kvikio: SigV4 authorizer empty bucket"); }
  validate_list_canonical_query(canonical_query);
  std::string const canonical_uri = "/" + uri_encode(bucket, /*encode_slash=*/true);

  try {
    auto signed_req = sign_request(/*method=*/"GET",
                                   _host,
                                   canonical_uri,
                                   canonical_query,
                                   k_empty_sha256,
                                   /*extra_headers=*/{},
                                   _signer.config,
                                   std::time(nullptr));
    std::string url = _scheme + "://" + _host + canonical_uri;
    if (!canonical_query.empty()) {
      url += '?';
      url += canonical_query;
    }
    return AuthorizedRequest{std::move(url), std::move(signed_req.headers)};
  } catch (CredentialError const&) {
    throw;
  } catch (std::exception const& e) {
    throw CredentialError(std::string{"kvikio: SigV4HeaderAuthorizer: "} + e.what());
  }
}

}  // namespace kvikio::experimental::detail::http::s3
