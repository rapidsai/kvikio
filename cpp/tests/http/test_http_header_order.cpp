/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Verifies that `<kvikio/experimental/http_options.hpp>` and `<kvikio/experimental/io_context.hpp>`
// can be included in either order with identical type layouts and zero conditional ABI drift.

// clang-format off
#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
// clang-format on

#include <gtest/gtest.h>

#include "http_header_order_common.hpp"

TEST(HttpHeaderOrderTest, forward_and_reverse_include_orders_match_abi_layout)
{
  namespace kx = kvikio::experimental;

  auto const reverse = kvikio::test::measure_layout_io_context_first();
  EXPECT_EQ(sizeof(kx::IoObject), reverse.io_object_size);
  EXPECT_EQ(alignof(kx::IoObject), reverse.io_object_align);
  EXPECT_EQ(sizeof(kx::FooterResolveResult), reverse.footer_result_size);
  EXPECT_EQ(alignof(kx::FooterResolveResult), reverse.footer_result_align);
  EXPECT_EQ(sizeof(kx::IoContextOptions), reverse.io_context_options_size);
  EXPECT_EQ(sizeof(kx::HttpOptions), reverse.http_options_size);
  EXPECT_EQ(sizeof(kx::HttpTransportStats), reverse.http_stats_size);
  EXPECT_EQ(sizeof(kx::ListEntry), reverse.list_entry_size);
  EXPECT_EQ(sizeof(kx::ListObjectsV2Page), reverse.list_page_size);

  kx::FooterResolveResult empty{};
  EXPECT_EQ(empty.index, 0U);
  EXPECT_TRUE(empty.path.empty());
  EXPECT_EQ(empty.object.size(), 0U);
  EXPECT_EQ(empty.owner, nullptr);
  EXPECT_TRUE(empty.footer.empty());
  EXPECT_EQ(empty.window_lo, 0U);
  EXPECT_EQ(empty.error, nullptr);
}
