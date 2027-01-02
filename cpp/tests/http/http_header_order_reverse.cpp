/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Verifies that including `<kvikio/experimental/io_context.hpp>` BEFORE
// `<kvikio/experimental/http_options.hpp>` compiles cleanly and agrees on public ABI layout.

// clang-format off
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/http_options.hpp>
// clang-format on

#include "http_header_order_common.hpp"

namespace kvikio::test {

HeaderOrderLayout measure_layout_io_context_first() noexcept
{
  namespace kx = kvikio::experimental;
  return HeaderOrderLayout{
    .io_object_size          = sizeof(kx::IoObject),
    .io_object_align         = alignof(kx::IoObject),
    .footer_result_size      = sizeof(kx::FooterResolveResult),
    .footer_result_align     = alignof(kx::FooterResolveResult),
    .io_context_options_size = sizeof(kx::IoContextOptions),
    .http_options_size       = sizeof(kx::HttpOptions),
    .http_stats_size         = sizeof(kx::HttpTransportStats),
    .list_entry_size         = sizeof(kx::ListEntry),
    .list_page_size          = sizeof(kx::ListObjectsV2Page),
  };
}

}  // namespace kvikio::test
