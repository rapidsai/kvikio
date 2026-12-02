/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <stdexcept>
#include <string>
#include <string_view>

#include <kvikio/detail/env.hpp>
#include <kvikio/detail/nvtx.hpp>
#include <kvikio/error.hpp>

namespace kvikio::detail {
std::optional<std::string> unwrap_or_env(std::optional<std::string> value,
                                         std::string const& env_var,
                                         std::optional<std::string> const& err_msg)
{
  KVIKIO_NVTX_FUNC_RANGE();
  if (value.has_value()) { return value; }
  char const* env = std::getenv(env_var.c_str());
  if (env != nullptr) { return std::string(env); }
  if (!err_msg.has_value()) { return std::nullopt; }
  KVIKIO_FAIL(*err_msg, std::invalid_argument);
}

void expect_no_control_characters(std::string_view value, std::string_view description)
{
  auto const is_control_character = [](char c) {
    auto const byte = static_cast<unsigned char>(c);
    return byte <= 0x1F || byte == 0x7F;
  };
  KVIKIO_EXPECT(std::none_of(value.begin(), value.end(), is_control_character),
                std::string{description} + " contains a control character, such as a newline.",
                std::invalid_argument);
}
}  // namespace kvikio::detail
