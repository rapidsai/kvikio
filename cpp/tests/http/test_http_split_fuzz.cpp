/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Split-point fuzzing: every message is fed to the response parser and its chunked body to the
// decoder at every byte boundary, byte by byte, and under random multi-cut plans; results must be
// identical to a one-piece parse.

#include <algorithm>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "http_s3_fixtures.hpp"
#include "http_test_support.hpp"

using namespace kvikio::experimental::detail::http;
using namespace http_test;

namespace {

std::vector<std::string> corpus()
{
  std::vector<std::string> c = {
    std::string{s3_fixtures::head_206} + std::string(64, 'b'),
    std::string{s3_fixtures::head_200},
    std::string{s3_fixtures::resp_403},
    std::string{s3_fixtures::resp_403_skewed},
    std::string{s3_fixtures::resp_503_slowdown},
    std::string{s3_fixtures::resp_412},
    std::string{s3_fixtures::resp_416},
    std::string{s3_fixtures::resp_404},
    "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc",
    // One chunked response, concatenated over three lines on purpose.
    // NOLINTNEXTLINE(bugprone-suspicious-missing-comma): deliberate concatenation
    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
    "1a;name=\"quoted \\\" value\"\r\nabcdefghijklmnopqrstuvwxyz\r\n"
    "3\r\nXYZ\r\n0;last\r\nx-amz-checksum-crc32: AAAAAA==\r\n\r\n",
    "HTTP/1.1 200 OK\r\nX-Fold: a\r\n  b\r\n\tc\r\nContent-Length: 0\r\n\r\n",
  };
  return c;
}

}  // namespace

TEST(HttpSplitFuzzTest, EveryBoundary)
{
  for (auto const& msg : corpus()) {
    auto const r = grind(msg);
    EXPECT_EQ(r.head.status, parse_status::ok);
    // head-only fixtures (206/200) carry a Content-Length larger than the bytes present
    EXPECT_TRUE(r.body_complete || r.head.meta.body == framing::length);
  }
}

TEST(HttpSplitFuzzTest, ChunkedBodiesEveryBoundary)
{
  for (std::string_view body :
       {"0\r\n\r\n"sv,
        "5\r\nhello\r\n0\r\n\r\n"sv,
        "5;a=b;c\r\nhello\r\n6 ; x = \"y\"\r\n world\r\n0\r\nT: v\r\n\r\n"sv,
        "000a\r\n0123456789\r\n0\r\n\r\nNEXT-MESSAGE"sv}) {
    auto const r = grind_chunked(body);
    EXPECT_EQ(r.status, parse_status::ok);
  }
  auto const r = grind_chunked("000a\r\n0123456789\r\n0\r\n\r\nNEXT-MESSAGE");
  EXPECT_EQ(r.consumed, 23U);  // stops exactly at the end of the chunked body
  EXPECT_EQ(r.body, "0123456789");
}

TEST(HttpSplitFuzzTest, RandomMultiCut)
{
  std::mt19937_64 rng{0x5eed};
  for (auto const& msg : corpus()) {
    auto const whole = parse_message(msg, {});
    for (int round = 0; round < 200; ++round) {
      std::vector<std::size_t> cuts;
      std::uniform_int_distribution<std::size_t> pos{1, msg.size() - 1};
      std::uniform_int_distribution<int> count{1, 12};
      for (int k = count(rng); k > 0; --k) {
        cuts.push_back(pos(rng));
      }
      std::sort(cuts.begin(), cuts.end());
      auto const r = parse_message(msg, cuts);
      EXPECT_EQ(r.head.status, whole.head.status);
      EXPECT_EQ(r.head.body_offset, whole.head.body_offset);
      EXPECT_EQ(r.head.fields, whole.head.fields);
      EXPECT_EQ(r.body, whole.body);
      EXPECT_EQ(r.chunked.consumed, whole.chunked.consumed);
    }
  }
}

TEST(HttpSplitFuzzTest, MutationsNeverCrash)
{
  // Byte mutations of valid messages: parse must terminate with a defined status, consume no
  // more than offered, and stay within the header limit.
  std::mt19937_64 rng{42};
  for (auto const& base : corpus()) {
    for (int round = 0; round < 300; ++round) {
      std::string msg = base;
      std::uniform_int_distribution<std::size_t> pos{0, msg.size() - 1};
      std::uniform_int_distribution<int> byte{0, 255};
      for (int k = 0; k < 4; ++k) {
        msg[pos(rng)] = static_cast<char>(byte(rng));
      }
      auto const r = parse_message(msg, {});
      EXPECT_LE(r.head.body_offset, msg.size());
      if (r.head.status == parse_status::error) { EXPECT_TRUE(static_cast<bool>(r.head.ec)); }
    }
  }
}
