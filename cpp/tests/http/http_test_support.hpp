/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Test drivers for the HTTP codec: incremental feeding at arbitrary split points (the way the
// reactor feeds receive completions), whole-message parsing (head + body by framing), and
// "grind" helpers `grind` / `failgrind`: every message is parsed in
// one piece, split at every byte boundary, and byte by byte, and all results must be identical.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "experimental/http/codec/codec.hpp"
#include "experimental/http/errc.hpp"

namespace http_test {

using namespace std::string_view_literals;

namespace http = kvikio::experimental::detail::http;

struct head_result {
  http::parse_status status{http::parse_status::need_more};
  std::error_code ec;
  http::parse_error detail{http::parse_error::none};
  std::size_t body_offset{0};  ///< message offset of the first body byte (on ok)
  http::response_meta meta;
  std::vector<std::pair<std::string, std::string>> fields;  ///< on_unknown_field calls, in order
  std::string callback_etag;                                ///< captured via on_etag when enabled
  std::uint64_t body_remaining{0};
  bool done{false};
  std::uint16_t interim{0};
};

struct chunked_result {
  http::parse_status status{http::parse_status::need_more};
  std::error_code ec;
  http::parse_error detail{http::parse_error::none};
  std::size_t consumed{0};  ///< total bytes consumed
  std::string body;
  std::size_t sink_calls{0};
};

struct message_result {
  head_result head;
  chunked_result chunked;  ///< only for framing::chunked
  std::string body;
  bool body_complete{false};  ///< length framing: all Content-Length bytes present
};

/// Feed `msg` to a response_parser in pieces ending at `cuts` (ascending offsets), re-presenting
/// unconsumed bytes each time like a receive loop.
head_result parse_head(std::string_view msg,
                       std::vector<std::size_t> const& cuts,
                       http::parse_options opts = {},
                       bool capture_etag_cb     = false);

/// Feed a chunked body to a chunked_decoder in pieces ending at `cuts`.
chunked_result decode_chunked(std::string_view body,
                              std::vector<std::size_t> const& cuts,
                              std::uint64_t limit = http::unknown_length);

/// Head, then body according to the parsed framing (chunked bodies through the decoder, fed with
/// the same cut points shifted to the body).
message_result parse_message(std::string_view msg,
                             std::vector<std::size_t> const& cuts,
                             http::parse_options opts = {},
                             bool capture_etag_cb     = false);

/// Every cut list worth trying: none, each single split point, and byte-by-byte.
std::vector<std::vector<std::size_t>> split_plans(std::size_t size);

/// Parse `msg` under every split plan; EXPECT all results equal the one-piece result; return it.
message_result grind(std::string_view msg,
                     http::parse_options opts = {},
                     bool capture_etag_cb     = false);

/// Like grind, and ASSERT the final result to be an error with `expected` detail.
void failgrind(std::string_view msg,
               http::parse_error expected,
               http::parse_options opts = {},
               bool capture_etag_cb     = false);

/// The error that ended a message parse (head or chunked body), or none.
http::parse_error final_error(message_result const& r);

/// Grind a chunked body alone (every split + drip); EXPECT identical results; return the whole one.
chunked_result grind_chunked(std::string_view body, std::uint64_t limit = http::unknown_length);

}  // namespace http_test
