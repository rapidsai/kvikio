/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <cstddef>
#include <format>
#include <optional>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <kvikio/azure.hpp>
#include <kvikio/defaults.hpp>
#include <kvikio/detail/azure_shared_key.hpp>
#include <kvikio/detail/crypto.hpp>
#include <kvikio/detail/curl_header_list.hpp>
#include <kvikio/detail/env.hpp>
#include <kvikio/detail/nvtx.hpp>
#include <kvikio/detail/remote_handle.hpp>
#include <kvikio/detail/url.hpp>
#include <kvikio/error.hpp>
#include <kvikio/remote_handle.hpp>
#include <kvikio/shim/libcurl.hpp>
#include <kvikio/statistics/counters.hpp>

namespace kvikio {

namespace {

/**
 * @brief Convert an Azure Blob URL of any form listed in
 * `AzureBlobSharedKeyEndpoint::is_url_valid()` into the form
 * `https://<account>.blob.core.windows.net/<container>/<blob>`.
 *
 * Upper case in the scheme and in `blob.core.windows.net` or `dfs.core.windows.net` becomes lower
 * case. The account, the container and the blob are kept as given.
 *
 * Both `abfs` and `abfss` become HTTPS. The Hadoop ABFS driver, where these schemes come from, also
 * uses HTTPS for `abfs` by default.
 *
 * @param url A URL. A URL that has none of these forms is returned unchanged.
 * @param account_name The storage account name. If nullopt, the value of the
 * `AZURE_STORAGE_ACCOUNT_NAME` or `AZURE_STORAGE_ACCOUNT` environment variable is used.
 * @return The https URL.
 * @exception std::invalid_argument if `url` is a short form without an account and no account name
 * is given or set in these environment variables, or if these environment variables have different
 * values.
 */
std::string azure_url_to_https_url(std::string url, std::optional<std::string> account_name)
{
  // https://<account>.blob.core.windows.net/<container>/<blob>
  std::regex static const https_url_pattern{
    R"(^https://([^./]+)\.(?:blob|dfs)\.core\.windows\.net(/.*)$)", std::regex_constants::icase};

  // abfss://<container>@<account>.dfs.core.windows.net/<blob>
  std::regex static const short_form_with_account_pattern{
    R"(^(?:az|abfss?)://([^/@]+)@([^./]+)\.(?:blob|dfs)\.core\.windows\.net(/.*)$)",
    std::regex_constants::icase};

  // abfss://<container>/<blob>
  std::regex static const short_form_without_account_pattern{
    R"(^(?:az|adl|azure|abfss?)://([^/@]+)(/.*)$)", std::regex_constants::icase};

  std::smatch match;
  if (std::regex_match(url, match, https_url_pattern)) {
    return std::format("https://{}.blob.core.windows.net{}", match[1].str(), match[2].str());
  }
  if (std::regex_match(url, match, short_form_with_account_pattern)) {
    return std::format(
      "https://{}.blob.core.windows.net/{}{}", match[2].str(), match[1].str(), match[3].str());
  }
  if (std::regex_match(url, match, short_form_without_account_pattern)) {
    if (!account_name.has_value()) {
      auto [env_var_name, env_account_name, is_set] =
        getenv_or({"AZURE_STORAGE_ACCOUNT_NAME", "AZURE_STORAGE_ACCOUNT"}, std::string{});
      KVIKIO_EXPECT(is_set,
                    "Azure Blob: must provide `account_name` for a URL without an account if "
                    "neither AZURE_STORAGE_ACCOUNT_NAME nor AZURE_STORAGE_ACCOUNT is set.",
                    std::invalid_argument);
      account_name = std::move(env_account_name);
    }
    return std::format("https://{}.blob.core.windows.net/{}{}",
                       account_name.value(),
                       match[1].str(),
                       match[2].str());
  }
  return url;
}

/// The parts of an Azure Blob URL that the Azure Blob endpoints need.
struct BlobUrl {
  std::string encoded_url;
  std::string account;
  std::string encoded_path;
};

/**
 * @brief Parse an Azure Blob URL.
 *
 * @param url A URL.
 * @return The parts of `url`, or std::nullopt if `url` does not have the form
 * `https://<account>.blob.core.windows.net/<container>/<blob>` or if it has a query or a port.
 */
std::optional<BlobUrl> parse_blob_url(std::string const& url)
{
  detail::UrlParser::UrlComponents components;
  try {
    components = detail::UrlParser::parse(url);
  } catch (std::runtime_error const&) {
    // libcurl cannot parse `url` at all.
    return std::nullopt;
  }
  // A URL with a query is rejected. `detail::azure_shared_key_headers()` can't sign a query.
  // `AzureBlobOAuthEndpoint` could send one, but rejects it to keep the URL rules of the two
  // endpoints identical.
  // A URL with a port is rejected too. Azure Blob Storage serves `https` on the default port.
  if (components.scheme != "https" || !components.host.has_value() ||
      !components.path.has_value() || components.query.has_value() || components.port.has_value()) {
    return std::nullopt;
  }

  // An account name has 3 to 24 lowercase letters and digits.
  std::regex static const host_pattern{R"(^([a-z0-9]{3,24})\.blob\.core\.windows\.net$)"};
  std::smatch host_match;
  if (!std::regex_match(components.host.value(), host_match, host_pattern)) { return std::nullopt; }

  // The path must name both a container and a blob. A container name has no dot.
  std::regex static const path_pattern{R"(^/[^/.]+/.+$)"};
  if (!std::regex_match(components.path.value(), path_pattern)) { return std::nullopt; }

  // The signature must use the path exactly as it is sent. Therefore the path is encoded once
  // here, and both the URL and the signature use this encoded path.
  auto encoded_path = detail::UrlEncoder::encode_path(components.path.value());
  components.path   = encoded_path;
  return BlobUrl{.encoded_url  = detail::UrlBuilder::build_manually(components),
                 .account      = host_match[1].str(),
                 .encoded_path = std::move(encoded_path)};
}

/**
 * @brief Whether a URL is valid for the Azure Blob endpoints.
 *
 * @param url A URL.
 * @return Boolean answer.
 */
bool is_blob_url_valid(std::string const& url)
{
  // Pass in a stand-in account name in case the URL takes the short form which lacks the account
  // field.
  return parse_blob_url(azure_url_to_https_url(url, "account")).has_value();
}

constexpr char const* invalid_blob_url_message =
  "Invalid Azure Blob URL. It must have no query, no port, and one of these forms: "
  "https://<account>.blob.core.windows.net/<container>/<blob>, "
  "https://<account>.dfs.core.windows.net/<container>/<blob>, "
  "abfss://<container>/<blob> (or with the scheme abfs, az, adl or azure), "
  "abfss://<container>@<account>.dfs.core.windows.net/<blob> (or with the scheme abfs or az, or "
  "with blob in place of dfs). An account name has 3 to 24 lowercase letters and digits. A "
  "container name has no dot.";

}  // namespace

AzureBlobSharedKeyEndpoint::AzureBlobSharedKeyEndpoint(std::string url,
                                                       std::optional<std::string> account_key,
                                                       std::optional<std::string> account_name)
  : RemoteEndpoint{RemoteEndpointType::AZURE_BLOB_SHARED_KEY},
    _url{azure_url_to_https_url(std::move(url), std::move(account_name))}
{
  KVIKIO_NVTX_FUNC_RANGE();
  auto blob_url = parse_blob_url(_url);
  KVIKIO_EXPECT(blob_url.has_value(), invalid_blob_url_message, std::invalid_argument);
  _encoded_url  = std::move(blob_url->encoded_url);
  _account      = std::move(blob_url->account);
  _encoded_path = std::move(blob_url->encoded_path);

  if (!account_key.has_value()) {
    auto [env_var_name, env_account_key, is_set] =
      getenv_or({"AZURE_STORAGE_ACCOUNT_KEY", "AZURE_STORAGE_ACCESS_KEY", "AZURE_STORAGE_KEY"},
                std::string{},
                true /* hide_values */);
    KVIKIO_EXPECT(is_set,
                  "Azure Blob Shared Key: must provide `account_key` if none of "
                  "AZURE_STORAGE_ACCOUNT_KEY, AZURE_STORAGE_ACCESS_KEY and AZURE_STORAGE_KEY is "
                  "set.",
                  std::invalid_argument);
    account_key = std::move(env_account_key);
  }
  _account_key = detail::base64_decode(account_key.value());
  KVIKIO_EXPECT(!_account_key.empty(),
                "Azure Blob Shared Key: the account key is empty.",
                std::invalid_argument);
}

std::vector<std::string> AzureBlobSharedKeyEndpoint::request_headers(
  std::string_view verb, std::optional<std::string_view> range) const
{
  auto const date = detail::format_x_ms_date(std::chrono::system_clock::now());
  return detail::azure_shared_key_headers(verb, _account, _account_key, _encoded_path, range, date);
}

void AzureBlobSharedKeyEndpoint::setopt(CurlHandle& curl)
{
  KVIKIO_NVTX_FUNC_RANGE();
  curl.setopt(CURLOPT_URL, _encoded_url.c_str());
}

std::string AzureBlobSharedKeyEndpoint::str() const { return _url; }

std::size_t AzureBlobSharedKeyEndpoint::get_file_size()
{
  KVIKIO_NVTX_FUNC_RANGE();
  CurlHandle curl(LibCurl::instance().get_handle());
  setopt(curl);
  curl.setopt(CURLOPT_NOBODY, 1L);
  curl.set_per_attempt_header_builder([this] { return request_headers("HEAD", std::nullopt); });
  {
    detail::ScopedTimer const probe{detail::count_remote_size_probe};
    curl.perform();
  }
  long http_code{0};
  curl.getinfo(CURLINFO_RESPONSE_CODE, &http_code);
  KVIKIO_EXPECT(http_code >= 200 && http_code < 300,
                "cannot get size of " + str() + ", the server returned HTTP status " +
                  std::to_string(http_code),
                std::runtime_error);
  curl_off_t content_length{};
  curl.getinfo(CURLINFO_CONTENT_LENGTH_DOWNLOAD_T, &content_length);
  KVIKIO_EXPECT(content_length >= 0,
                "cannot get size of " + str() + ", content-length not provided by the server",
                std::runtime_error);
  return static_cast<std::size_t>(content_length);
}

void AzureBlobSharedKeyEndpoint::setup_range_request(CurlHandle& curl,
                                                     std::size_t file_offset,
                                                     std::size_t size)
{
  KVIKIO_NVTX_FUNC_RANGE();
  KVIKIO_EXPECT(size > 0, "cannot create a zero-size range request", std::invalid_argument);
  // `request_headers()` puts the range in a signed x-ms-range header. Setting CURLOPT_RANGE as
  // well would add a standard Range header that the signature does not cover, and Azure would
  // reject the request.
  auto range = std::format("bytes={}-{}", file_offset, file_offset + size - 1);
  curl.set_per_attempt_header_builder(
    [this, range = std::move(range)] { return request_headers("GET", range); });
}

bool AzureBlobSharedKeyEndpoint::is_url_valid(std::string const& url) noexcept
{
  try {
    return is_blob_url_valid(url);
  } catch (...) {
    // `parse_blob_url()` returns std::nullopt for a URL that libcurl cannot parse. In theory
    // `is_blob_url_valid()` may throw `std::regex_error` or `std::bad_alloc`.
    return false;
  }
}

AzureBlobOAuthEndpoint::AzureBlobOAuthEndpoint(std::string url,
                                               std::optional<std::string> token,
                                               std::optional<std::string> account_name)
  : RemoteEndpoint{RemoteEndpointType::AZURE_BLOB_OAUTH},
    _url{azure_url_to_https_url(std::move(url), std::move(account_name))}
{
  KVIKIO_NVTX_FUNC_RANGE();
  auto blob_url = parse_blob_url(_url);
  KVIKIO_EXPECT(blob_url.has_value(), invalid_blob_url_message, std::invalid_argument);
  _encoded_url = std::move(blob_url->encoded_url);

  auto const access_token = detail::unwrap_or_env(
    std::move(token),
    "AZURE_STORAGE_TOKEN",
    "Azure Blob OAuth: must provide `token` if AZURE_STORAGE_TOKEN isn't set.");
  KVIKIO_EXPECT(
    !access_token->empty(), "Azure Blob OAuth: the token is empty.", std::invalid_argument);
  detail::expect_no_control_characters(access_token.value(), "Azure Blob OAuth: the token");

  // Azure requires an `x-ms-version` header of 2017-11-09 or later on a request with a bearer
  // token. See
  // <https://learn.microsoft.com/en-us/rest/api/storageservices/authorize-with-azure-active-directory>.
  _headers = detail::make_curl_header_list(
    {std::format("Authorization: Bearer {}", access_token.value()),
     std::format("x-ms-version: {}", detail::azure_storage_api_version)});
}

void AzureBlobOAuthEndpoint::setopt(CurlHandle& curl)
{
  KVIKIO_NVTX_FUNC_RANGE();
  curl.setopt(CURLOPT_URL, _encoded_url.c_str());
  curl.setopt(CURLOPT_HTTPHEADER, _headers.get());
}

std::string AzureBlobOAuthEndpoint::str() const { return _url; }

std::size_t AzureBlobOAuthEndpoint::get_file_size()
{
  KVIKIO_NVTX_FUNC_RANGE();
  return detail::get_file_size_using_head_impl(*this);
}

void AzureBlobOAuthEndpoint::setup_range_request(CurlHandle& curl,
                                                 std::size_t file_offset,
                                                 std::size_t size)
{
  KVIKIO_NVTX_FUNC_RANGE();
  detail::setup_range_request_impl(curl, file_offset, size);
}

bool AzureBlobOAuthEndpoint::is_url_valid(std::string const& url) noexcept
{
  try {
    return is_blob_url_valid(url);
  } catch (...) {
    // `parse_blob_url()` returns std::nullopt for a URL that libcurl cannot parse. In theory
    // `is_blob_url_valid()` may throw `std::regex_error` or `std::bad_alloc`.
    return false;
  }
}

}  // namespace kvikio
