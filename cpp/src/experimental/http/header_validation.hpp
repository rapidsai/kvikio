/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "experimental/http/uri_parser.hpp"

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::detail::http {

/// Convert ASCII uppercase letters to lowercase.
[[nodiscard]] std::string ascii_to_lower(std::string_view text);

/// ASCII case-insensitive string equality.
[[nodiscard]] bool ascii_iequals(std::string_view lhs, std::string_view rhs) noexcept;

/// ASCII case-insensitive prefix test.
[[nodiscard]] bool ascii_istarts_with(std::string_view text, std::string_view prefix) noexcept;

/// RFC 9110 §5.6.2 field-name token validation (non-empty, every byte is `tchar`).
[[nodiscard]] bool is_valid_header_name(std::string_view name) noexcept;

/// RFC 9110 §5.5 field-value validation (rejects CR, LF, NUL, DEL, and all CTLs except HTAB).
[[nodiscard]] bool is_valid_header_value(std::string_view value) noexcept;

/**
 * @brief Zero-exception transport-controlled header ban (ASCII case-insensitive).
 *
 * Returns `true` for `Range`, `If-Match`, `If-None-Match`, `If-Range`, `Content-Length`,
 * `Transfer-Encoding`, `Connection`, `Expect`, `TE`, and `Upgrade`.
 */
[[nodiscard]] bool is_controlled_header(std::string_view name) noexcept;

/**
 * @brief S3 static header blacklist (ASCII case-insensitive).
 *
 * Returns `true` for `Host`, `Authorization`, `Cookie`, `Proxy-Authorization`, or any `X-Amz-*`
 * header. Custom gateway headers such as `X-Tenant-Id` and `X-Api-Key` are permitted.
 */
[[nodiscard]] bool is_s3_forbidden_static_header(std::string_view name) noexcept;

/// Syntax, `Host` authority, and controlled-header check (nullopt on success).
[[nodiscard]] std::optional<std::string> check_headers_syntax_and_controlled(
  std::span<HttpHeader const> headers);

/// S3 static header check (syntax + controlled + S3 blacklist; nullopt on success).
[[nodiscard]] std::optional<std::string> check_s3_static_headers(
  std::span<HttpHeader const> headers);

/// Validate static headers (`HttpOptions::default_headers`, `OpenOptions::headers`).
/// Throws `std::invalid_argument` on syntax violation, malformed `Host`, or controlled header.
void validate_static_headers(std::span<HttpHeader const> headers);

/// Validate static headers for an `s3://` open, listing, or warmup request.
/// Throws `std::invalid_argument` on violation.
void validate_s3_static_headers(std::span<HttpHeader const> headers);

/// Validate dynamic headers returned by a `RequestAuthorizer`.
/// Throws `CredentialError` on syntax violation, malformed `Host`, or controlled header.
void validate_dynamic_headers(std::span<HttpHeader const> headers);

/// Merge two header lists using ASCII case-insensitive last-writer-wins (deduplicating within each
/// layer and across layers).
[[nodiscard]] std::vector<HttpHeader> merge_headers(std::span<HttpHeader const> base,
                                                    std::span<HttpHeader const> overlay);

/// Three-level merge: `default_headers` -> `object_headers` -> `dynamic_headers` (ASCII
/// case-insensitive last-writer-wins).
[[nodiscard]] std::vector<HttpHeader> merge_three_level_headers(
  std::span<HttpHeader const> default_headers,
  std::span<HttpHeader const> object_headers,
  std::span<HttpHeader const> dynamic_headers);

/**
 * @brief Produce the canonical effective static header set for `IoObject::identity()`.
 *
 * Validates both inputs, merges with ASCII case-insensitive last-writer-wins, lowercases all
 * header names while preserving exact value bytes, and sorts lexicographically by lowercase name.
 * Throws `std::invalid_argument` on invalid or controlled headers.
 */
[[nodiscard]] std::vector<HttpHeader> canonicalize_static_headers(
  std::span<HttpHeader const> default_headers, std::span<HttpHeader const> object_headers);

/**
 * @brief Immutable origin, path, and effective-`Host` binding captured when opening a direct
 * `http(s)://` object.
 */
struct direct_http_binding {
  bool tls{false};
  std::string scheme{};                 ///< normalized lowercase `"http"` or `"https"`
  std::string host{};                   ///< canonical lowercase host (no IPv6 brackets)
  bool is_ipv6{false};                  ///< true when URL authority used `[ipv6]`
  std::uint16_t port{80};               ///< effective port
  std::string raw_path{};               ///< verbatim raw path (no fragment, no query)
  std::string effective_host_header{};  ///< normalized effective `Host` bound at `open()`
};

/**
 * @brief Capture a `direct_http_binding` at `open()` time.
 *
 * Validates @p open_url, both static header layers, and any explicit static `Host` header.
 * Throws `std::invalid_argument` on any violation.
 */
[[nodiscard]] direct_http_binding make_direct_http_binding(
  std::string_view open_url,
  std::span<HttpHeader const> default_headers,
  std::span<HttpHeader const> object_headers);

/**
 * @brief Validated and merged physical HTTP request ready for wire serialization.
 */
struct validated_http_request {
  parsed_http_url url{};
  std::vector<HttpHeader> headers{};
};

/**
 * @brief Validate a dynamic `AuthorizedRequest` returned by `authorize_url()` against @p binding
 * and merge with already-validated @p static_headers.
 *
 * Rejects cross-origin redirect, scheme switch (`https->http` downgrade or `http->https`), path
 * drift, invalid/controlled dynamic headers, or tampered effective `Host` with `CredentialError`
 * before any bytes are sent. Allows query rotation and same-origin `Host` deduplicated to one
 * wire `Host` header.
 */
[[nodiscard]] validated_http_request validate_authorized_direct_request(
  direct_http_binding const& binding,
  std::span<HttpHeader const> static_headers,
  AuthorizedRequest const& authorized);

/**
 * @brief Validate a dynamic `AuthorizedRequest` returned by `authorize()` or `authorize_list()`
 * for an S3 request and merge with already-validated S3 @p static_headers.
 *
 * Throws `CredentialError` on invalid URL, invalid/controlled dynamic headers, or malformed `Host`.
 */
[[nodiscard]] validated_http_request validate_authorized_s3_request(
  std::span<HttpHeader const> static_headers, AuthorizedRequest const& authorized);

/**
 * @brief Best-effort variant of `validate_authorized_s3_request` for control-plane
 * paths (`warmup`, `upkeep_http1`). Validation errors return nullopt. Allocation failures
 * propagate.
 */
[[nodiscard]] std::optional<validated_http_request> try_validate_authorized_s3_request(
  std::span<HttpHeader const> static_headers,
  AuthorizedRequest const& authorized,
  std::string* error_out = nullptr);

}  // namespace kvikio::experimental::detail::http
