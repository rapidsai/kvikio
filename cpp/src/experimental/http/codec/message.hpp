/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file message.hpp
/// @brief HTTP/1.1 codec vocabulary: methods, framing, parse status, and `response_meta`.
/// Uses fixed inline storage for decoded metadata so the codec performs zero heap allocations.

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace kvikio::experimental::detail::http {

enum class method : std::uint8_t { get, head, put, post, delete_ };

/// How the body of a parsed response is delimited (RFC 9112 §6.3).
enum class framing : std::uint8_t {
  none,      ///< no body: HEAD, 1xx, 204, 304 (Content-Length may still be reported)
  length,    ///< Content-Length bytes follow the header
  chunked,   ///< Transfer-Encoding with `chunked` as the final coding: use `chunked_decoder`
  until_eof  ///< no length information: the body runs to connection close (never keep-alive)
};

enum class parse_status : std::uint8_t { ok, need_more, error };

/// Detail of the last codec error (diagnostics and conformance tests). The `std::error_code`
/// returned to callers carries the coarse `errc` (`http_bad_message`, `http_header_too_large`,
/// `http_length_mismatch`); this enum identifies the specific rule that failed.
enum class parse_error : std::uint8_t {
  none,
  bad_version,
  bad_status,
  bad_reason,
  bad_line_ending,
  bad_field,
  bad_value,
  bad_content_length,
  multiple_content_length,
  bad_content_range,
  bad_etag,
  bad_transfer_encoding,
  bad_chunk,
  bad_chunk_extension,
  header_limit,
  body_limit,
  sink_failed,  ///< a caller callback threw (the error_code carries the reason)
};

/// Result of zero-allocation in-place ETag comparison when `parse_options::expected_etag` is set.
enum class etag_match_state : std::uint8_t {
  unchecked,   ///< no expected ETag was configured
  missing,     ///< expected ETag was configured, but the final response had no ETag header
  matched,     ///< final response ETag matched expected ETag verbatim (untruncated)
  mismatched,  ///< final response ETag differed from expected ETag
};

/// Sentinel for "length not known" (`Content-Range: bytes a-b/*`, chunked/EOF-delimited bodies).
inline constexpr std::uint64_t unknown_length = std::numeric_limits<std::uint64_t>::max();

/// Parsed `Content-Range` (`bytes first-last/complete` or `bytes */complete`).
/// `complete == unknown_length` for the `/*` form; `unsatisfied` for the `*/complete` (416) form.
struct content_range {
  std::uint64_t first{0};
  std::uint64_t last{0};
  std::uint64_t complete{0};
  bool unsatisfied{false};

  [[nodiscard]] bool operator==(content_range const&) const noexcept = default;
};

/// Fixed-capacity string for captured header values; truncation sets `truncated`.
template <std::size_t N>
struct inline_string {
  static_assert(N > 0 && N <= std::numeric_limits<std::uint16_t>::max());

  std::array<char, N> data{};
  std::uint16_t len{0};
  bool truncated{false};

  [[nodiscard]] static constexpr std::size_t capacity() noexcept { return N; }
  [[nodiscard]] std::string_view view() const noexcept { return {data.data(), len}; }
  [[nodiscard]] bool empty() const noexcept { return len == 0; }

  void clear() noexcept
  {
    len       = 0;
    truncated = false;
  }

  /// Copy `s`, keeping at most `N` bytes.
  /// @return false when `s` was truncated.
  bool assign(std::string_view s) noexcept
  {
    std::size_t const count = s.size() < N ? s.size() : N;
    if (count != 0) { s.copy(data.data(), count); }
    len       = static_cast<std::uint16_t>(count);
    truncated = count < s.size();
    return !truncated;
  }
};

/// Metadata decoded from a response head (and, for `amz_error_code`, from a drained XML error body
/// via `extract_error_code`). Keep-alive and framing derive from parser flags, not field lookups.
struct response_meta {
  /// Inline capacity for ETag capture. Values longer than this are delivered untruncated through
  /// `on_etag` or compared in-place against `parse_options::expected_etag`; when neither is set,
  /// values exceeding this limit fail parsing explicitly with `parse_error::header_limit`.
  static constexpr std::size_t inline_etag_capacity = 1024;

  std::uint16_t status{0};
  std::uint8_t version{11};
  bool keep_alive{true};
  framing body{framing::none};
  std::optional<std::uint64_t> content_length{};
  std::optional<content_range> range{};
  inline_string<inline_etag_capacity> etag;  ///< quotes kept (sent back verbatim as If-Match)
  inline_string<40> request_id;
  inline_string<128> amz_id_2;
  inline_string<32> date;
  inline_string<48> amz_error_code;  ///< from a drained XML error body
  std::uint32_t retry_after_ms{0};   ///< x-amz-retry-after (ms) or Retry-After (s); capped 30 s
  /// A numeric Retry-After / x-amz-retry-after was present (`retry_after_ms == 0` then means
  /// "retry immediately", distinct from absent).
  bool retry_after_present{false};
  bool etag_present{false};
  etag_match_state etag_match{etag_match_state::unchecked};
  bool truncated_fields{false};  ///< a captured value did not fit its inline_string
};

/// A `(name, value)` pair viewing caller storage.
struct header_ref {
  std::string_view name;
  std::string_view value;
};

/// Response parser options.
struct parse_options {
  /// Bytes allowed for the status line(s) plus fields of one exchange, including skipped 1xx
  /// heads. 16 KiB accommodates typical object-store metadata and per-connection header buffers.
  std::uint32_t header_limit{16 * 1024};
  bool head_request{false};  ///< response to HEAD: never a body, Content-Length is the object size
  /// Optional expected ETag for zero-allocation in-place comparison during header parsing.
  /// Must remain valid until header parsing completes.
  std::string_view expected_etag{};
};

}  // namespace kvikio::experimental::detail::http
