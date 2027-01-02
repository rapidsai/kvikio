/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/codec/content_range.hpp"

#include <cstdint>
#include <cstring>
#include <limits>

#include "experimental/http/codec/rules.hpp"
#include "experimental/http/errc.hpp"

namespace kvikio::experimental::detail::http {
namespace {

/// 1*DIGIT at `it` (overflow-checked); advances `it`.
bool take_number(char const*& it, char const* last, std::uint64_t& value) noexcept
{
  if (char const* const end = codec_detail::parse_dec_short(it, last, value)) {
    it = end;
    return true;
  }
  char const* end = it;
  while (end != last && codec_detail::is_digit(*end)) {
    ++end;
  }
  if (!codec_detail::parse_dec(codec_detail::make_view(it, end), value)) return false;
  it = end;
  return true;
}

bool take_char(char const*& it, char const* last, char ch) noexcept
{
  if (it == last || *it != ch) return false;
  ++it;
  return true;
}

}  // namespace

// Content-Range = range-unit SP ( range-resp / unsatisfied-range )
//   range-resp        = incl-range "/" ( complete-length / "*" )
//   incl-range        = first-pos "-" last-pos
//   unsatisfied-range = "*/" complete-length
std::error_code parse_content_range(std::string_view value, content_range& out) noexcept
{
  auto const bad                 = [] { return make_error_code(errc::http_bad_message); };
  std::string_view const trimmed = codec_detail::trim_ows(value);
  char const* it                 = trimmed.data();
  char const* const last         = trimmed.data() + trimmed.size();
  if (trimmed.size() < 6 || it[5] != ' ' ||
      (std::memcmp(it, "bytes", 5) != 0 &&
       !codec_detail::iequals_lower(trimmed.substr(0, 5), "bytes"))) {
    return bad();
  }
  it += 6;
  while (it != last && *it == ' ') {
    ++it;
  }

  content_range parsed;
  if (take_char(it, last, '*')) {
    if (!take_char(it, last, '/') || !take_number(it, last, parsed.complete) ||
        parsed.complete == unknown_length || it != last) {
      return bad();
    }
    parsed.unsatisfied = true;
    out                = parsed;
    return {};
  }
  if (!take_number(it, last, parsed.first) || !take_char(it, last, '-') ||
      !take_number(it, last, parsed.last) || !take_char(it, last, '/')) {
    return bad();
  }
  if (take_char(it, last, '*')) {
    parsed.complete = unknown_length;
  } else if (!take_number(it, last, parsed.complete) || parsed.complete == unknown_length ||
             parsed.last >= parsed.complete) {
    return bad();
  }
  if (it != last || parsed.first > parsed.last ||
      (parsed.first == 0 && parsed.last == std::numeric_limits<std::uint64_t>::max())) {
    return bad();
  }
  out = parsed;
  return {};
}

}  // namespace kvikio::experimental::detail::http
