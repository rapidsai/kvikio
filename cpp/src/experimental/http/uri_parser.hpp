/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::detail::http {

/**
 * @brief Coarse URI scheme classification for `IoContext::supports()` / `open()` routing.
 */
enum class uri_scheme_kind : std::uint8_t {
  local,        ///< bare path or `file:` URI
  s3,           ///< `s3://...` (case-insensitive)
  http,         ///< `http://...` (case-insensitive)
  https,        ///< `https://...` (case-insensitive)
  unsupported,  ///< other valid `scheme://` (e.g., `gs://`, `az://`, `hdfs://`, `rdma_s3://`)
};

/// Classify @p path by scheme (case-insensitive).
[[nodiscard]] uri_scheme_kind classify_uri(std::string_view path) noexcept;

/**
 * @brief Parsed and validated RFC 3986 `host[:port]` authority (userinfo forbidden).
 */
struct parsed_authority {
  std::string host{};             ///< canonical lowercase host (no IPv6 brackets)
  bool is_ipv6{false};            ///< true when the input used a bracketed IPv6 literal
  std::uint16_t port{0};          ///< effective port (`default_port` when omitted)
  bool has_explicit_port{false};  ///< true when `:port` was explicitly present

  /// Canonical RFC 9110 `Host` header value (IPv6 bracketed, @p default_port omitted).
  [[nodiscard]] std::string canonical_host_header(std::uint16_t default_port) const;
};

/**
 * @brief Parse and strictly validate an RFC 3986 `host[:port]` authority.
 *
 * Rejects userinfo (`@`), empty host, empty/zero/>65535/non-decimal port, unclosed or invalid
 * IPv6 literals, whitespace, backslashes, and ASCII control characters (`0x00-0x1F`, `0x7F`).
 * Throws `std::invalid_argument` on any violation.
 */
[[nodiscard]] parsed_authority parse_authority(std::string_view authority,
                                               std::uint16_t default_port);

/**
 * @brief Parse an `s3://bucket/key` URI (case-insensitive scheme).
 *
 * Preserves raw literal key bytes without percent-decoding or `?`/`#` stripping, and strips at
 * most one `/` separator between bucket and key. Throws `std::invalid_argument` if the scheme is
 * not `s3://`, the bucket or key is empty, or the bucket contains ASCII control characters.
 */
[[nodiscard]] ObjectRef parse_s3_uri(std::string_view uri);

/**
 * @brief Extract the bucket name from `s3://bucket`, `s3://bucket/`, or `s3://bucket/key`.
 *
 * Throws `std::invalid_argument` on invalid scheme, empty bucket, or ASCII control characters in
 * the bucket name.
 */
[[nodiscard]] std::string parse_s3_bucket(std::string_view uri);

/**
 * @brief Parsed absolute `http://` or `https://` URL with raw path/query bytes preserved.
 */
struct parsed_http_url {
  bool tls{false};                ///< true for `https://`, false for `http://`
  std::string scheme{};           ///< normalized lowercase `"http"` or `"https"`
  std::string host{};             ///< canonical lowercase host (no IPv6 brackets)
  bool is_ipv6{false};            ///< true when the input authority used `[ipv6]`
  std::uint16_t port{80};         ///< effective port (80 or 443 when omitted)
  bool has_explicit_port{false};  ///< whether `:port` was present in the input
  std::string authority{};        ///< raw authority substring verbatim from input
  std::string raw_path{};         ///< raw path bytes verbatim (default `"/"`), no `#fragment`
  std::string raw_query{};        ///< raw query bytes verbatim after `'?'`, no `#fragment`
  bool has_query{false};          ///< whether `'?'` appeared before `'#'`

  /// Connection pool key preserving IPv6 brackets: `"https://[::1]:443"` or `"http://host:80"`.
  [[nodiscard]] std::string origin() const;

  /// Wire HTTP/1.1 request-target (`raw_path` + optional `?raw_query`), raw bytes preserved.
  [[nodiscard]] std::string target() const;

  /// Canonical RFC 9110 `Host` header value (IPv6 bracketed, default port omitted).
  [[nodiscard]] std::string canonical_host_header() const;
};

/**
 * @brief Parse and strictly validate an absolute `http://` or `https://` URL.
 *
 * Strips `#fragment`, preserves raw path and query bytes verbatim (no percent-decoding), and
 * rejects userinfo (`@`), empty host, empty/out-of-range/non-decimal port, unclosed/invalid IPv6
 * literals, spaces, ASCII control characters (`0x00-0x1F`, `0x7F`), and non-ASCII bytes
 * (`0x80-0xFF`) in the request-target with `std::invalid_argument`.
 */
[[nodiscard]] parsed_http_url parse_http_url(std::string_view url);

/**
 * @brief Redact `?query` and `#fragment` from `http(s)://` URLs for logs and exceptions.
 *
 * Leaves `s3://` URIs (where `?` is literal object-key data) and all other strings unchanged.
 */
[[nodiscard]] std::string redact_url_for_log(std::string_view url);

/**
 * @brief Redact `?query` and `#fragment` from any embedded `http(s)://` URLs in @p text.
 *
 * Leaves `s3://` URIs and non-URL text unchanged.
 */
[[nodiscard]] std::string redact_urls_in_text(std::string_view text);

}  // namespace kvikio::experimental::detail::http
