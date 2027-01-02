/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/s3/sigv4.hpp"

#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <ctime>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "experimental/http/header_validation.hpp"

namespace kvikio::experimental::detail::http::s3 {

namespace {

constexpr char k_hex_lower[] = "0123456789abcdef";

[[nodiscard]] std::string hex_encode(unsigned char const* data, std::size_t len)
{
  std::string out;
  out.resize(len * 2U);
  for (std::size_t i = 0; i < len; ++i) {
    out[2U * i]      = k_hex_lower[(data[i] >> 4U) & 0x0FU];
    out[2U * i + 1U] = k_hex_lower[data[i] & 0x0FU];
  }
  return out;
}

template <typename Container>
struct secret_cleanse_guard {
  Container& target;
  ~secret_cleanse_guard() noexcept
  {
    if (!target.empty()) { ::OPENSSL_cleanse(target.data(), target.size()); }
  }
};

[[nodiscard]] std::array<unsigned char, 32> hmac_sha256(std::string_view key, std::string_view msg)
{
  if (key.size() > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("kvikio: sigv4 HMAC key exceeds maximum length");
  }
  std::array<unsigned char, 32> out{};
  unsigned int len          = 0;
  char const* const key_ptr = key.empty() ? "" : key.data();
  auto const* const msg_ptr = reinterpret_cast<unsigned char const*>(msg.empty() ? "" : msg.data());
  if (::HMAC(::EVP_sha256(),
             key_ptr,
             static_cast<int>(key.size()),
             msg_ptr,
             msg.size(),
             out.data(),
             &len) == nullptr ||
      len != out.size()) {
    ::ERR_clear_error();
    throw std::runtime_error("kvikio: sigv4 HMAC-SHA256 failed");
  }
  return out;
}

[[nodiscard]] std::string trim_ows(std::string_view v)
{
  std::size_t b = 0;
  std::size_t e = v.size();
  while (b < e && (v[b] == ' ' || v[b] == '\t')) {
    ++b;
  }
  while (e > b && (v[e - 1U] == ' ' || v[e - 1U] == '\t')) {
    --e;
  }
  return std::string{v.substr(b, e - b)};
}

[[nodiscard]] std::string trim_header_value(std::string_view v)
{
  std::size_t b = 0;
  std::size_t e = v.size();
  while (b < e && (v[b] == ' ' || v[b] == '\t')) {
    ++b;
  }
  while (e > b && (v[e - 1U] == ' ' || v[e - 1U] == '\t')) {
    --e;
  }
  std::string out;
  out.reserve(e - b);
  bool in_ws = false;
  for (std::size_t i = b; i < e; ++i) {
    if (v[i] == ' ' || v[i] == '\t') {
      if (!in_ws) {
        out.push_back(' ');
        in_ws = true;
      }
    } else {
      out.push_back(v[i]);
      in_ws = false;
    }
  }
  return out;
}

struct formatted_utc {
  char amz_date[17]{};   // YYYYMMDDTHHMMSSZ + NUL
  char date_stamp[9]{};  // YYYYMMDD + NUL
};

[[nodiscard]] formatted_utc format_utc_timestamp(std::time_t timestamp_utc)
{
  std::tm tm_utc{};
  if (::gmtime_r(&timestamp_utc, &tm_utc) == nullptr) {
    throw std::runtime_error("kvikio: sigv4 failed to convert timestamp to UTC");
  }
  formatted_utc out{};
  if (std::strftime(out.amz_date, sizeof(out.amz_date), "%Y%m%dT%H%M%SZ", &tm_utc) == 0 ||
      std::strftime(out.date_stamp, sizeof(out.date_stamp), "%Y%m%d", &tm_utc) == 0) {
    throw std::runtime_error("kvikio: sigv4 failed to format UTC timestamp");
  }
  return out;
}

[[nodiscard]] std::string compute_signature_hex(sigv4_signer_config const& creds,
                                                std::string_view date_stamp,
                                                std::string_view string_to_sign)
{
  auto const as_sv = [](std::array<unsigned char, 32> const& a) {
    return std::string_view{reinterpret_cast<char const*>(a.data()), a.size()};
  };
  std::string k_secret;
  k_secret.reserve(4U + creds.secret_key.size());
  k_secret += "AWS4";
  k_secret += creds.secret_key;
  secret_cleanse_guard const clean_secret{k_secret};

  auto k_date = hmac_sha256(k_secret, date_stamp);
  secret_cleanse_guard const clean_date{k_date};

  auto k_region = hmac_sha256(as_sv(k_date), creds.region);
  secret_cleanse_guard const clean_region{k_region};

  auto k_service = hmac_sha256(as_sv(k_region), creds.service);
  secret_cleanse_guard const clean_service{k_service};

  auto k_signing = hmac_sha256(as_sv(k_service), "aws4_request");
  secret_cleanse_guard const clean_signing{k_signing};

  auto const sig = hmac_sha256(as_sv(k_signing), string_to_sign);
  return hex_encode(sig.data(), sig.size());
}

}  // namespace

std::string sha256_hex(std::string_view data)
{
  std::array<unsigned char, 32> md{};
  unsigned int md_len   = 0;
  char const* const ptr = data.empty() ? "" : data.data();
  if (::EVP_Digest(ptr, data.size(), md.data(), &md_len, ::EVP_sha256(), nullptr) != 1 ||
      md_len != md.size()) {
    ::ERR_clear_error();
    throw std::runtime_error("kvikio: sigv4 SHA-256 digest failed");
  }
  return hex_encode(md.data(), md.size());
}

std::string uri_encode(std::string_view text, bool encode_slash)
{
  static constexpr char k_hex_upper[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(text.size());
  for (char const raw : text) {
    auto const c          = static_cast<unsigned char>(raw);
    bool const unreserved = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~';
    if (unreserved || (c == '/' && !encode_slash)) {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(k_hex_upper[(c >> 4U) & 0x0FU]);
      out.push_back(k_hex_upper[c & 0x0FU]);
    }
  }
  return out;
}

sigv4_signed_request sign_request(std::string_view method,
                                  std::string_view host,
                                  std::string_view canonical_uri,
                                  std::string_view canonical_query,
                                  std::string_view payload_sha256_hex,
                                  std::span<HttpHeader const> extra_headers,
                                  sigv4_signer_config const& creds,
                                  std::time_t timestamp_utc)
{
  if (creds.access_key.empty() || creds.secret_key.empty() || creds.region.empty() ||
      creds.service.empty()) {
    throw std::invalid_argument("kvikio: sigv4 empty credentials, region, or service");
  }
  if (method.empty() || host.empty()) {
    throw std::invalid_argument("kvikio: sigv4 empty method or host");
  }

  auto const utc          = format_utc_timestamp(timestamp_utc);
  auto const payload_hash = trim_header_value(payload_sha256_hex);

  struct header_entry {
    std::string lower_name;
    std::string wire_name;
    std::string wire_value;
    std::string canonical_value;
  };
  std::vector<header_entry> headers;
  headers.reserve(3U + (creds.session_token.empty() ? 0U : 1U) + extra_headers.size());
  auto const host_wire = trim_ows(host);
  headers.push_back(header_entry{"host", "Host", host_wire, trim_header_value(host_wire)});
  headers.push_back(
    header_entry{"x-amz-content-sha256", "x-amz-content-sha256", payload_hash, payload_hash});
  headers.push_back(header_entry{"x-amz-date", "x-amz-date", utc.amz_date, utc.amz_date});
  if (!creds.session_token.empty()) {
    auto const token_wire = trim_ows(creds.session_token);
    headers.push_back(header_entry{
      "x-amz-security-token", "x-amz-security-token", token_wire, trim_header_value(token_wire)});
  }
  for (auto const& h : extra_headers) {
    if (h.name.empty()) {
      throw std::invalid_argument("kvikio: sigv4 extra header name must not be empty");
    }
    auto lower_name = ascii_to_lower(h.name);
    if (lower_name == "authorization" || lower_name == "host" || lower_name == "x-amz-date" ||
        lower_name == "x-amz-content-sha256" || lower_name == "x-amz-security-token") {
      throw std::invalid_argument(
        "kvikio: sigv4 extra_headers must not override signer-owned "
        "header: " +
        h.name);
    }
    headers.push_back(
      header_entry{std::move(lower_name), h.name, trim_ows(h.value), trim_header_value(h.value)});
  }
  std::stable_sort(headers.begin(), headers.end(), [](auto const& a, auto const& b) {
    return a.lower_name < b.lower_name;
  });

  // Merge duplicate lowercase header names with ',' per AWS SigV4 / RFC 9110 §5.3 so
  // CanonicalHeaders, SignedHeaders, and emitted wire headers never duplicate a header name,
  // while keeping wire values faithful (internal whitespace preserved) and applying SigV4
  // Trimall strictly to CanonicalHeaders.
  std::vector<header_entry> merged_headers;
  merged_headers.reserve(headers.size());
  for (auto& entry : headers) {
    if (!merged_headers.empty() && merged_headers.back().lower_name == entry.lower_name) {
      merged_headers.back().wire_value.push_back(',');
      merged_headers.back().wire_value += entry.wire_value;
      merged_headers.back().canonical_value.push_back(',');
      merged_headers.back().canonical_value += entry.canonical_value;
    } else {
      merged_headers.push_back(std::move(entry));
    }
  }

  std::string canonical_headers;
  std::string signed_headers;
  for (std::size_t i = 0; i < merged_headers.size(); ++i) {
    canonical_headers += merged_headers[i].lower_name;
    canonical_headers += ':';
    canonical_headers += merged_headers[i].canonical_value;
    canonical_headers += '\n';
    if (i != 0U) { signed_headers += ';'; }
    signed_headers += merged_headers[i].lower_name;
  }

  std::string canonical_request;
  canonical_request += method;
  canonical_request += '\n';
  canonical_request += canonical_uri;
  canonical_request += '\n';
  canonical_request += canonical_query;
  canonical_request += '\n';
  canonical_request += canonical_headers;
  canonical_request += '\n';
  canonical_request += signed_headers;
  canonical_request += '\n';
  canonical_request += payload_hash;

  std::string credential_scope;
  credential_scope += utc.date_stamp;
  credential_scope += '/';
  credential_scope += creds.region;
  credential_scope += '/';
  credential_scope += creds.service;
  credential_scope += "/aws4_request";

  std::string string_to_sign;
  string_to_sign += "AWS4-HMAC-SHA256\n";
  string_to_sign += utc.amz_date;
  string_to_sign += '\n';
  string_to_sign += credential_scope;
  string_to_sign += '\n';
  string_to_sign += sha256_hex(canonical_request);

  auto const signature_hex = compute_signature_hex(creds, utc.date_stamp, string_to_sign);

  std::string authorization;
  authorization += "AWS4-HMAC-SHA256 Credential=";
  authorization += creds.access_key;
  authorization += '/';
  authorization += credential_scope;
  authorization += ", SignedHeaders=";
  authorization += signed_headers;
  authorization += ", Signature=";
  authorization += signature_hex;

  sigv4_signed_request out{};
  out.headers.reserve(merged_headers.size() + 1U);
  for (auto& entry : merged_headers) {
    out.headers.push_back(HttpHeader{std::move(entry.wire_name), std::move(entry.wire_value)});
  }
  out.headers.push_back(HttpHeader{"Authorization", std::move(authorization)});
  return out;
}

std::string presign_url(std::string_view method,
                        std::string_view scheme,
                        std::string_view host,
                        std::string_view canonical_uri,
                        sigv4_signer_config const& creds,
                        std::time_t timestamp_utc,
                        std::chrono::seconds ttl,
                        std::string_view extra_canonical_query)
{
  if (creds.access_key.empty() || creds.secret_key.empty() || creds.region.empty() ||
      creds.service.empty()) {
    throw std::invalid_argument("kvikio: sigv4 empty credentials, region, or service");
  }
  if (method.empty() || scheme.empty() || host.empty()) {
    throw std::invalid_argument("kvikio: sigv4 empty method, scheme, or host");
  }
  if (ttl.count() <= 0) { throw std::invalid_argument("kvikio: sigv4 ttl must be positive"); }

  auto const utc = format_utc_timestamp(timestamp_utc);

  std::string credential_scope;
  credential_scope += utc.date_stamp;
  credential_scope += '/';
  credential_scope += creds.region;
  credential_scope += '/';
  credential_scope += creds.service;
  credential_scope += "/aws4_request";

  std::string credential_qparam = creds.access_key;
  credential_qparam += '/';
  credential_qparam += credential_scope;

  std::vector<std::pair<std::string, std::string>> qparams;
  auto add_amz = [&qparams](std::string_view k, std::string_view v) {
    qparams.emplace_back(uri_encode(k, /*encode_slash=*/true),
                         uri_encode(v, /*encode_slash=*/true));
  };
  add_amz("X-Amz-Algorithm", "AWS4-HMAC-SHA256");
  add_amz("X-Amz-Credential", credential_qparam);
  add_amz("X-Amz-Date", utc.amz_date);
  add_amz("X-Amz-Expires", std::to_string(ttl.count()));
  if (!creds.session_token.empty()) { add_amz("X-Amz-Security-Token", creds.session_token); }
  add_amz("X-Amz-SignedHeaders", "host");

  for (std::size_t b = 0; b < extra_canonical_query.size();) {
    auto const amp  = extra_canonical_query.find('&', b);
    auto const pair = extra_canonical_query.substr(
      b, amp == std::string_view::npos ? std::string_view::npos : amp - b);
    if (!pair.empty()) {
      auto const eq = pair.find('=');
      if (eq == std::string_view::npos) {
        qparams.emplace_back(std::string{pair}, std::string{});
      } else {
        qparams.emplace_back(std::string{pair.substr(0, eq)}, std::string{pair.substr(eq + 1)});
      }
    }
    if (amp == std::string_view::npos) { break; }
    b = amp + 1U;
  }

  std::sort(qparams.begin(), qparams.end());

  std::string canonical_query;
  for (std::size_t i = 0; i < qparams.size(); ++i) {
    if (i != 0U) { canonical_query += '&'; }
    canonical_query += qparams[i].first;
    canonical_query += '=';
    canonical_query += qparams[i].second;
  }

  std::string canonical_headers = "host:";
  canonical_headers += host;
  canonical_headers += '\n';

  std::string canonical_request;
  canonical_request += method;
  canonical_request += '\n';
  canonical_request += canonical_uri;
  canonical_request += '\n';
  canonical_request += canonical_query;
  canonical_request += '\n';
  canonical_request += canonical_headers;
  canonical_request += '\n';
  canonical_request += "host\n";
  canonical_request += "UNSIGNED-PAYLOAD";

  std::string string_to_sign;
  string_to_sign += "AWS4-HMAC-SHA256\n";
  string_to_sign += utc.amz_date;
  string_to_sign += '\n';
  string_to_sign += credential_scope;
  string_to_sign += '\n';
  string_to_sign += sha256_hex(canonical_request);

  auto signature_hex = compute_signature_hex(creds, utc.date_stamp, string_to_sign);

  std::string final_query;
  if (extra_canonical_query.empty()) {
    final_query = canonical_query;
    final_query += "&X-Amz-Signature=";
    final_query += signature_hex;
  } else {
    qparams.emplace_back("X-Amz-Signature", std::move(signature_hex));
    std::sort(qparams.begin(), qparams.end());
    for (std::size_t i = 0; i < qparams.size(); ++i) {
      if (i != 0U) { final_query += '&'; }
      final_query += qparams[i].first;
      final_query += '=';
      final_query += qparams[i].second;
    }
  }

  std::string out;
  out.reserve(scheme.size() + 3U + host.size() + canonical_uri.size() + 1U + final_query.size());
  out.append(scheme.data(), scheme.size());
  out += "://";
  out.append(host.data(), host.size());
  out.append(canonical_uri.data(), canonical_uri.size());
  out += '?';
  out += final_query;
  return out;
}

}  // namespace kvikio::experimental::detail::http::s3
