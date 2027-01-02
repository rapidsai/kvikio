/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SPDX-FileCopyrightText: Copyright (c) 2016-2019 Vinnie Falco (vinnie dot falco at gmail dot com)
 * SPDX-License-Identifier: BSL-1.0
 */

/*
 * Portions of this file are derived from Boost.Beast (https://github.com/boostorg/beast):
 *
 * Copyright (c) 2016-2019 Vinnie Falco (vinnie dot falco at gmail dot com)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#pragma once

/// @file response_parser.hpp
/// @brief Header-only HTTP/1.1 response parser: Beast `basic_parser<false>` rules with
/// `eager(false)`, concrete, allocation-free, stopping exactly at the body start.
/// Algorithm and framing rules ported from Boost.Beast `boost/beast/http/impl/basic_parser.ipp`
/// and `detail/basic_parser.ipp` (see the notice above). Use in the remote read: header RECV into
/// the 16 KiB buffer, `parse_header`, leftover memcpy into the destination, then
/// `consume_direct` per body RECV.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <system_error>
#include <type_traits>

#include "experimental/http/codec/fields.hpp"
#include "experimental/http/codec/message.hpp"

namespace kvikio::experimental::detail::http {

/// Header-only parser (Beast basic_parser rules, concrete, no allocation). `parse_header` consumes
/// complete lines; on `ok`, `consumed` == body offset; 1xx (except 101) are skipped internally.
///
/// Incremental protocol: `consumed` counts the bytes of *this call's* `in` that the parser took
/// (complete status lines and fields; a partial line is never consumed). On `need_more` the caller
/// keeps `in[consumed, size)`, appends newly received bytes and calls again with that span. On
/// `ok`, `in[consumed, size)` is body (or the next message for bodiless responses).
///
/// An overflow ETag field may stay in the unconsumed prefix until the final head is complete
/// so that duplicate values can be compared exactly without owning a copy.
///
/// Framing (Beast `do_field` / `finish_header`, RFC 9112 §6): Content-Length lists must agree;
/// Content-Length together with Transfer-Encoding is rejected in either order; `chunked` counts
/// only as the final coding and only once; HEAD, 1xx, 204 and 304 have no body; otherwise the body
/// runs to EOF and the connection is not reusable.
///
/// Duplicate `Content-Range` (RFC 9110 §5.3): identical duplicates are allowed (matching
/// `Content-Length`), while any conflicting or malformed duplicate in the same final response is
/// rejected with `parse_error::bad_content_range` (`errc::http_bad_message`).
///
/// Non-truncating `ETag` (RFC 9110 §8.8.3 / §5.3): identical duplicate `ETag` headers are allowed,
/// while any conflicting duplicate in the same final response is rejected with
/// `parse_error::bad_etag` (`errc::http_bad_message`). Values up to
/// `response_meta::inline_etag_capacity` (1024 B) are stored verbatim in `meta.etag`. Values
/// exceeding inline capacity are delivered untruncated via `on_etag` and/or compared in-place
/// against `parse_options::expected_etag` (zero allocation); when neither is supplied, an `ETag`
/// exceeding `inline_etag_capacity` fails explicitly with `parse_error::header_limit`
/// (`errc::http_header_too_large`) rather than truncating silently.
class response_parser {
  /// Default `on_unknown_field` (a no-op); recognised so the parser skips the call entirely.
  using ignore_fields = decltype([](std::string_view, std::string_view) noexcept {});
  /// Default `on_etag` (a no-op); recognised so the parser skips the call entirely.
  using ignore_etag = decltype([](std::string_view) noexcept {});

 public:
  explicit response_parser(parse_options opts = {}) noexcept : _opts(opts) {}

  /// Parse response head bytes.
  /// @param in contiguous received bytes, starting where the previous call stopped consuming.
  /// @param consumed [out] bytes of `in` consumed by this call (== body offset on `ok`).
  /// @param meta [out] decoded fields; reset when each status line is parsed.
  /// @param ec [out] `errc::http_bad_message` or `errc::http_header_too_large` on `error` (or the
  ///        exception's error code when `on_etag` threw).
  /// @param on_unknown_field called as `(name, value)` for every field not decoded into `meta`
  ///        (including `Last-Modified` and `Content-Type`); must be `noexcept`; the views are valid
  ///        during the call only. Obs-folded values arrive joined with single spaces.
  /// @param on_etag called as `(value)` with the full untruncated `ETag` header value on final
  ///        (non-1xx) responses; the view is valid during the callback invocation only. May throw
  ///        (e.g. `std::bad_alloc`), in which case parsing fails with `parse_error::sink_failed`.
  /// @return `ok` once the final (non-1xx) head is complete, `need_more`, or `error` (sticky).
  template <class OnField = ignore_fields, class OnEtag = ignore_etag>
  [[nodiscard]] parse_status parse_header(std::span<char const> in,
                                          std::size_t& consumed,
                                          response_meta& meta,
                                          std::error_code& ec,
                                          OnField&& on_unknown_field = {},
                                          OnEtag&& on_etag           = {}) noexcept
  {
    using on_field_t = std::remove_reference_t<OnField>;
    using on_etag_t  = std::remove_reference_t<OnEtag>;

    field_sink fsink{nullptr, nullptr};
    if constexpr (!std::is_same_v<std::remove_cv_t<on_field_t>, ignore_fields>) {
      static_assert(std::is_nothrow_invocable_v<on_field_t&, std::string_view, std::string_view>,
                    "on_unknown_field must be noexcept");
      fsink =
        field_sink{const_cast<void*>(static_cast<void const*>(std::addressof(on_unknown_field))),
                   [](void* ctx, std::string_view name, std::string_view value) noexcept {
                     (*static_cast<on_field_t*>(ctx))(name, value);
                   }};
    }

    etag_sink esink{nullptr, nullptr};
    if constexpr (!std::is_same_v<std::remove_cv_t<on_etag_t>, ignore_etag>) {
      esink = etag_sink{
        const_cast<void*>(static_cast<void const*>(std::addressof(on_etag))),
        [](void* ctx, std::string_view value) { (*static_cast<on_etag_t*>(ctx))(value); }};
    }

    return parse_header_impl(in, consumed, meta, ec, fsink, esink);
  }

  /// @return body bytes still expected with `framing::length`; 0 when there is no body or before
  /// the head is complete; `unknown_length` for chunked and EOF-delimited bodies.
  [[nodiscard]] std::uint64_t body_remaining() const noexcept;
  /// Account `n` body bytes that bypassed the parser (leftover copy and direct receives).
  void consume_direct(std::uint64_t n) noexcept;
  /// @return true when the head is complete and the body is absent or fully consumed
  /// (`framing::length`). Chunked and EOF-delimited bodies are finished by their consumer.
  [[nodiscard]] bool done() const noexcept { return _state == state::done; }
  /// Prepare for the next exchange on the connection (the parser is reusable, unlike Beast's).
  /// Suffix probes treat conflicting 206 ranges like a missing range, but still require
  /// a complete, well-framed head with consistent validators before falling back to HEAD.
  void reset(parse_options opts = {}, bool suffix_probe = false) noexcept
  {
    *this         = response_parser(opts);
    _suffix_probe = suffix_probe;
  }

  /// @return true once the final head has been parsed.
  [[nodiscard]] bool header_done() const noexcept
  {
    return _state == state::body || _state == state::done;
  }
  /// @return number of interim (1xx other than 101) heads skipped so far.
  [[nodiscard]] std::uint16_t interim_responses() const noexcept { return _interim; }
  /// Only a complete 100 Continue authorizes sending a held request body.
  [[nodiscard]] bool continue_received() const noexcept { return _continue_received; }
  /// @return the rule that failed when `parse_header` returned `error`.
  [[nodiscard]] parse_error last_error() const noexcept { return _error; }

 private:
  struct field_sink {
    void* ctx;
    void (*fn)(void*, std::string_view, std::string_view) noexcept;
  };
  struct etag_sink {
    void* ctx;
    void (*fn)(void*, std::string_view);  ///< may throw: parse_header_impl catches
  };
  enum class state : std::uint8_t { start_line, fields, body, done, failed };

  parse_status parse_header_impl(std::span<char const> in,
                                 std::size_t& consumed,
                                 response_meta& meta,
                                 std::error_code& ec,
                                 field_sink fsink,
                                 etag_sink esink) noexcept;
  bool apply_field(known_field id,
                   std::string_view value,
                   response_meta& meta,
                   etag_sink esink,
                   char const* first_overflow,
                   char const* last) noexcept;
  bool finish_header(response_meta& meta) noexcept;

  parse_options _opts{};
  std::uint64_t _content_length{0};
  std::uint64_t _remaining{0};
  std::uint32_t _retained{0};  // already parsed bytes at the start of the next input span
  bool _suffix_probe{false};
  std::uint32_t _header_bytes{0};
  std::uint16_t _flags{0};
  std::uint16_t _interim{0};
  bool _continue_received{false};
  state _state{state::start_line};
  framing _framing{framing::none};
  parse_error _error{parse_error::none};
  std::error_code _sink_ec{};  // why on_etag failed (parse_error::sink_failed)
};

}  // namespace kvikio::experimental::detail::http
