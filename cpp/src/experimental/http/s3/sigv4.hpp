/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <ctime>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::detail::http::s3 {

/// Credentials and signing scope for AWS Signature Version 4.
struct sigv4_signer_config {
  std::string access_key{};
  std::string secret_key{};
  std::string region{};
  std::string service{"s3"};
  std::string session_token{};
};

/// Signed HTTP headers emitted by `sign_request()`.
struct sigv4_signed_request {
  std::vector<HttpHeader> headers{};
};

/// Lowercase hex SHA-256 digest of @p data (64 characters).
[[nodiscard]] std::string sha256_hex(std::string_view data);

/// AWS SigV4 RFC 3986 percent-encoding (uppercase hex; unreserved `A-Z a-z 0-9 - _ . ~`).
/// When @p encode_slash is false, `/` passes through unencoded (for S3 object keys).
[[nodiscard]] std::string uri_encode(std::string_view text, bool encode_slash);

/**
 * @brief Compute AWS SigV4 Authorization headers for one HTTP request.
 *
 * Signs `host`, `x-amz-content-sha256`, `x-amz-date`, optional `x-amz-security-token`, and any
 * @p extra_headers. `canonical_uri` and `canonical_query` must already be URI-encoded and sorted.
 */
[[nodiscard]] sigv4_signed_request sign_request(std::string_view method,
                                                std::string_view host,
                                                std::string_view canonical_uri,
                                                std::string_view canonical_query,
                                                std::string_view payload_sha256_hex,
                                                std::span<HttpHeader const> extra_headers,
                                                sigv4_signer_config const& creds,
                                                std::time_t timestamp_utc);

/**
 * @brief Compute an AWS SigV4 presigned URL (`UNSIGNED-PAYLOAD`, signing `host` only).
 *
 * @p extra_canonical_query (if non-empty) must be pre-encoded `k=v&...` pairs; it is merged with
 * the `X-Amz-*` query parameters and sorted by encoded key before signing.
 */
[[nodiscard]] std::string presign_url(std::string_view method,
                                      std::string_view scheme,
                                      std::string_view host,
                                      std::string_view canonical_uri,
                                      sigv4_signer_config const& creds,
                                      std::time_t timestamp_utc,
                                      std::chrono::seconds ttl,
                                      std::string_view extra_canonical_query = {});

}  // namespace kvikio::experimental::detail::http::s3
