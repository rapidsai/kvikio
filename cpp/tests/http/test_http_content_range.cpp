/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "experimental/http/codec/content_range.hpp"
#include "experimental/http/errc.hpp"

using namespace kvikio::experimental::detail::http;

TEST(HttpContentRangeTest, ValidForms)
{
  content_range r;
  ASSERT_FALSE(parse_content_range("bytes 0-1048575/11441354", r));  // S3 206
  EXPECT_EQ(r.first, 0U);
  EXPECT_EQ(r.last, 1048575U);
  EXPECT_EQ(r.complete, 11441354U);
  EXPECT_FALSE(r.unsatisfied);

  ASSERT_FALSE(parse_content_range("bytes */11441354", r));  // S3 416
  EXPECT_TRUE(r.unsatisfied);
  EXPECT_EQ(r.complete, 11441354U);
  EXPECT_EQ(r.first, 0U);
  EXPECT_EQ(r.last, 0U);

  ASSERT_FALSE(parse_content_range("bytes 5-9/*", r));  // unknown total
  EXPECT_EQ(r.first, 5U);
  EXPECT_EQ(r.last, 9U);
  EXPECT_EQ(r.complete, unknown_length);
  EXPECT_FALSE(r.unsatisfied);

  ASSERT_FALSE(parse_content_range("  BYTES   7-7/8 \t", r));
  EXPECT_EQ(r.first, 7U);
  EXPECT_EQ(r.complete, 8U);
  ASSERT_FALSE(parse_content_range("bytes */0", r));  // empty object
  EXPECT_EQ(r.complete, 0U);
  ASSERT_FALSE(parse_content_range("bytes */18446744073709551614", r));  // max numeric complete
  EXPECT_TRUE(r.unsatisfied);
  EXPECT_EQ(r.complete, 18446744073709551614ULL);
  ASSERT_FALSE(parse_content_range("bytes 0-18446744073709551613/18446744073709551614", r));
  EXPECT_EQ(r.first, 0U);
  EXPECT_EQ(r.last, 18446744073709551613ULL);
  EXPECT_EQ(r.complete, 18446744073709551614ULL);
  ASSERT_FALSE(parse_content_range("bytes 1-18446744073709551615/*", r));  // span == UINT64_MAX
  EXPECT_EQ(r.first, 1U);
  EXPECT_EQ(r.last, 18446744073709551615ULL);
  EXPECT_EQ(r.complete, unknown_length);
}

TEST(HttpContentRangeTest, InvalidForms)
{
  for (char const* v : {"",
                        "bytes",
                        "bytes ",
                        "bytes=0-1/2",
                        "items 0-1/2",
                        "bytes 0-1",
                        "bytes 0-1/",
                        "bytes -1/2",
                        "bytes 0-/2",
                        "bytes 1-0/2",  // first > last
                        "bytes 0-2/2",  // last >= complete
                        "bytes */*",
                        "bytes */",
                        "bytes 0-1/2x",  // trailing garbage
                        "bytes 0-1/2, 3-4/5",
                        "bytes +0-1/2",
                        "bytes 0-18446744073709551616/2",                     // overflow
                        "bytes 0-9/18446744073709551615",                     // collides with '*'
                        "bytes 0-18446744073709551614/18446744073709551615",  // collides with '*'
                        "bytes */18446744073709551615",                       // collides with '*'
                        "bytes 0-18446744073709551615/*",                     // 2^64 span wrap
                        "bytes\t0-1/2"}) {
    content_range r{1, 2, 3, false};
    SCOPED_TRACE(v);
    EXPECT_EQ(parse_content_range(v, r), errc::http_bad_message);
    EXPECT_EQ(r.first, 1U);  // untouched on failure
  }
}
