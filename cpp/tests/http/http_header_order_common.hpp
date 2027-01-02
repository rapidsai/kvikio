/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>

namespace kvikio::test {

struct HeaderOrderLayout {
  std::size_t io_object_size{0};
  std::size_t io_object_align{0};
  std::size_t footer_result_size{0};
  std::size_t footer_result_align{0};
  std::size_t io_context_options_size{0};
  std::size_t http_options_size{0};
  std::size_t http_stats_size{0};
  std::size_t list_entry_size{0};
  std::size_t list_page_size{0};
};

HeaderOrderLayout measure_layout_io_context_first() noexcept;

}  // namespace kvikio::test
