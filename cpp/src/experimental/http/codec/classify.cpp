/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/codec/classify.hpp"

#include <algorithm>
#include <cstddef>
#include <string_view>

#include "experimental/http/codec/rules.hpp"

namespace kvikio::experimental::detail::http {

bool extract_error_code(std::string_view body, response_meta& meta) noexcept
{
  body                                 = body.substr(0, std::min(body.size(), max_error_body));
  constexpr std::string_view open_tag  = "<Code>";
  constexpr std::string_view close_tag = "</Code>";
  std::size_t const open_pos           = body.find(open_tag);
  if (open_pos == std::string_view::npos) return false;
  std::size_t const from      = open_pos + open_tag.size();
  std::size_t const close_pos = body.find(close_tag, from);
  if (close_pos == std::string_view::npos) return false;
  std::string_view code = body.substr(from, close_pos - from);
  while (!code.empty() &&
         (codec_detail::is_ws(code.front()) || code.front() == '\r' || code.front() == '\n')) {
    code.remove_prefix(1);
  }
  while (!code.empty() &&
         (codec_detail::is_ws(code.back()) || code.back() == '\r' || code.back() == '\n')) {
    code.remove_suffix(1);
  }
  if (code.empty()) return false;
  if (!meta.amz_error_code.assign(code)) { meta.truncated_fields = true; }
  return true;
}

}  // namespace kvikio::experimental::detail::http
