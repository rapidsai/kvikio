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

/// @file chunked_decoder.hpp
/// @brief `Transfer-Encoding: chunked` body decoder (cold path: error bodies, listings).
/// Port of Beast `parse_chunk_header` / `parse_chunk_body` / trailer handling (see the notice
/// above): resume offset for partial chunk lines, 8 KiB chunk-line cap (on the size and
/// extensions before the CRLF, whether the line arrives whole or in pieces), full chunk-extension
/// grammar, trailers parsed and ignored (RFC 9112 §7.1.2: framing fields in a trailer must not
/// affect the message).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <system_error>
#include <type_traits>

#include "experimental/http/codec/message.hpp"

namespace kvikio::experimental::detail::http {

class chunked_decoder {
 public:
  chunked_decoder() noexcept = default;
  /// @param body_limit maximum decoded body bytes; a chunk that would exceed it fails with
  /// `errc::http_length_mismatch` (`parse_error::body_limit`) before any of its bytes are emitted.
  explicit chunked_decoder(std::uint64_t body_limit) noexcept : _limit(body_limit) {}

  /// Decode chunked body bytes.
  /// @param in contiguous bytes starting where the previous call stopped consuming.
  /// @param consumed [out] bytes of `in` consumed by this call; on `need_more` keep
  ///        `in[consumed, size)` and present it again followed by new bytes.
  /// @param sink called as `sink(std::span<char const>)` with decoded data, in order. It may
  ///        throw (e.g. std::bad_alloc growing a buffer): decoding then stops with `error`
  ///        (`parse_error::sink_failed`).
  /// @param ec [out] `errc::http_bad_message`, `errc::http_header_too_large` (trailers > 16 KiB)
  ///        or `errc::http_length_mismatch` (body limit) on `error`; when the sink threw,
  ///        `std::errc::not_enough_memory` (std::bad_alloc), the code of a std::system_error, or
  ///        `errc::unhandled_exception` (anything else).
  /// @return `ok` after the last chunk and the trailer section (`in[consumed, size)` is the next
  /// message), `need_more`, or `error` (sticky).
  template <class Sink>  // void(std::span<char const>)
  [[nodiscard]] parse_status feed(std::span<char const> in,
                                  std::size_t& consumed,
                                  Sink&& sink,
                                  std::error_code& ec) noexcept
  {
    using sink_t = std::remove_reference_t<Sink>;
    data_sink const s{
      const_cast<void*>(static_cast<void const*>(std::addressof(sink))),
      [](void* ctx, std::span<char const> data) { (*static_cast<sink_t*>(ctx))(data); }};
    return feed_impl(in, consumed, s, ec);
  }
  [[nodiscard]] bool done() const noexcept { return _state == state::done; }
  /// Prepare for the next body (keeps the body limit).
  void reset() noexcept { *this = chunked_decoder(_limit); }

  /// @return decoded body bytes emitted so far.
  [[nodiscard]] std::uint64_t body_bytes() const noexcept { return _total; }
  /// @return the rule that failed when `feed` returned `error`.
  [[nodiscard]] parse_error last_error() const noexcept { return _error; }

 private:
  struct data_sink {
    void* ctx;
    void (*fn)(void*, std::span<char const>);  ///< may throw: feed_impl catches
  };
  enum class state : std::uint8_t { size_line, data, trailers, done, failed };

  parse_status feed_impl(std::span<char const> in,
                         std::size_t& consumed,
                         data_sink sink,
                         std::error_code& ec) noexcept;

  std::uint64_t _limit{unknown_length};
  std::uint64_t _total{0};
  std::uint64_t _remaining{0};      // bytes left in the current chunk
  std::size_t _skip{0};             // resume offset into a partial chunk line
  std::uint32_t _trailer_bytes{0};  // trailer section size so far
  bool _expect_crlf{false};         // the previous chunk's data CRLF is still unread
  state _state{state::size_line};
  parse_error _error{parse_error::none};
  std::error_code _sink_ec{};  // why the sink failed (parse_error::sink_failed)
};

}  // namespace kvikio::experimental::detail::http
