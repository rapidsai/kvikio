/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/s3/list_parser.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace kvikio::experimental::detail::http::s3 {

namespace {

[[nodiscard]] constexpr bool is_valid_xml_char(std::uint32_t cp) noexcept
{
  return cp == 0x09U || cp == 0x0AU || cp == 0x0DU || (cp >= 0x20U && cp <= 0xD7FFU) ||
         (cp >= 0xE000U && cp <= 0xFFFDU) || (cp >= 0x10000U && cp <= 0x10FFFFU);
}

void append_utf8(std::string& out, std::uint32_t cp)
{
  if (cp <= 0x7FU) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7FFU) {
    out.push_back(static_cast<char>(0xC0U | (cp >> 6U)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else if (cp <= 0xFFFFU) {
    out.push_back(static_cast<char>(0xE0U | (cp >> 12U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  } else {
    out.push_back(static_cast<char>(0xF0U | (cp >> 18U)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 12U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)));
    out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
  }
}

[[nodiscard]] bool try_decode_char_ref(std::string_view s,
                                       std::size_t pos,
                                       std::uint32_t& codepoint,
                                       std::size_t& consumed) noexcept
{
  if (pos + 3U >= s.size() || s[pos] != '&' || s[pos + 1U] != '#') { return false; }
  std::size_t p  = pos + 2U;
  bool const hex = (s[p] == 'x' || s[p] == 'X');
  if (hex) { ++p; }
  std::size_t const digits_start = p;
  std::uint32_t value            = 0;
  bool overflow                  = false;
  while (p < s.size() && s[p] != ';') {
    char const c        = s[p];
    std::uint32_t digit = 0;
    if (c >= '0' && c <= '9') {
      digit = static_cast<std::uint32_t>(c - '0');
    } else if (hex && c >= 'a' && c <= 'f') {
      digit = static_cast<std::uint32_t>(10 + (c - 'a'));
    } else if (hex && c >= 'A' && c <= 'F') {
      digit = static_cast<std::uint32_t>(10 + (c - 'A'));
    } else {
      return false;
    }
    std::uint32_t const base = hex ? 16U : 10U;
    if (value > (0x10FFFFU - digit) / base) {
      overflow = true;
    } else {
      value = value * base + digit;
    }
    ++p;
  }
  if (p == digits_start || p >= s.size() || s[p] != ';' || overflow || !is_valid_xml_char(value)) {
    return false;
  }
  codepoint = value;
  consumed  = (p - pos) + 1U;
  return true;
}

[[nodiscard]] std::string xml_unescape(std::string_view s)
{
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (s[i] == '&') {
      if (s.compare(i, 5, "&amp;") == 0) {
        out.push_back('&');
        i += 5;
        continue;
      }
      if (s.compare(i, 4, "&lt;") == 0) {
        out.push_back('<');
        i += 4;
        continue;
      }
      if (s.compare(i, 4, "&gt;") == 0) {
        out.push_back('>');
        i += 4;
        continue;
      }
      if (s.compare(i, 6, "&quot;") == 0) {
        out.push_back('"');
        i += 6;
        continue;
      }
      if (s.compare(i, 6, "&apos;") == 0) {
        out.push_back('\'');
        i += 6;
        continue;
      }
      std::uint32_t cp     = 0;
      std::size_t consumed = 0;
      if (try_decode_char_ref(s, i, cp, consumed)) {
        append_utf8(out, cp);
        i += consumed;
        continue;
      }
    }
    out.push_back(s[i]);
    ++i;
  }
  return out;
}

[[nodiscard]] constexpr bool is_xml_space(char c) noexcept
{
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

[[nodiscard]] std::string_view trim(std::string_view s) noexcept
{
  std::size_t b = 0;
  std::size_t e = s.size();
  while (b < e && is_xml_space(s[b])) {
    ++b;
  }
  while (e > b && is_xml_space(s[e - 1U])) {
    --e;
  }
  return s.substr(b, e - b);
}

// Only the S3 fields below are interpreted. Track enclosing tags so an extension, comment or
// malformed subtree cannot supply a pagination field or part of a different object.
struct list_fields {
  std::optional<std::string_view> truncated, token, key_count;
  std::optional<std::string_view> key, size, etag;
};

void set_once(std::optional<std::string_view>& field, std::string_view text)
{
  if (field || text.find('<') != std::string_view::npos) {
    throw std::runtime_error("kvikio: parse_list_objects_v2 duplicate or nested scalar field");
  }
  field = text;
}

[[nodiscard]] std::size_t parse_unsigned_decimal(std::string_view raw, std::string_view field_name)
{
  auto const text = trim(raw);
  if (text.empty()) {
    throw std::runtime_error("kvikio: parse_list_objects_v2 empty <" + std::string{field_name} +
                             ">");
  }
  std::size_t value = 0;
  for (char const c : text) {
    if (c < '0' || c > '9') {
      throw std::runtime_error("kvikio: parse_list_objects_v2 non-numeric <" +
                               std::string{field_name} + "> '" + std::string{text} + "'");
    }
    auto const digit = static_cast<std::size_t>(c - '0');
    if (value > (std::numeric_limits<std::size_t>::max() - digit) / 10U) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 <" + std::string{field_name} + "> '" +
                               std::string{text} + "' overflows size_t");
    }
    value = value * 10U + digit;
  }
  return value;
}

}  // namespace

ListObjectsV2Page parse_list_objects_v2(std::string_view xml)
{
  constexpr std::string_view k_root_open  = "<ListBucketResult";
  constexpr std::string_view k_root_close = "</ListBucketResult>";

  std::size_t root_open = std::string_view::npos;
  for (auto cand = xml.find(k_root_open); cand != std::string_view::npos;
       cand      = xml.find(k_root_open, cand + 1U)) {
    auto const after = cand + k_root_open.size();
    if (after < xml.size() && (xml[after] == '>' || is_xml_space(xml[after]))) {
      root_open = cand;
      break;
    }
  }
  if (root_open == std::string_view::npos) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 not a ListObjectsV2 response (no <ListBucketResult>)");
  }

  auto const pre = trim(xml.substr(0, root_open));
  if (!pre.empty()) {
    bool prologue_only = false;
    if (pre.size() >= 5U && pre.substr(0, 5) == "<?xml") {
      auto const end = pre.find("?>");
      prologue_only  = end != std::string_view::npos && trim(pre.substr(end + 2U)).empty();
    }
    if (!prologue_only) {
      throw std::runtime_error(
        "kvikio: parse_list_objects_v2 unexpected content before <ListBucketResult>");
    }
  }

  auto const root_open_end = xml.find('>', root_open + k_root_open.size());
  if (root_open_end == std::string_view::npos || xml[root_open_end - 1U] == '/' ||
      xml.find('<', root_open + 1U) < root_open_end) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 truncated response (unterminated <ListBucketResult> open "
      "tag)");
  }
  auto const root_close = xml.find(k_root_close, root_open_end + 1U);
  if (root_close == std::string_view::npos) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 truncated response (missing </ListBucketResult>)");
  }

  auto const body = xml.substr(root_open_end + 1U, root_close - root_open_end - 1U);

  ListObjectsV2Page page{};
  list_fields fields{};
  struct element {
    std::string_view name;
    std::size_t begin;
  };
  // The deepest standard fields are Contents/Owner/ID and Contents/RestoreStatus/*.
  std::array<element, 8> stack{};
  std::size_t depth = 0;
  for (std::size_t pos = 0; pos < body.size();) {
    auto const open = body.find('<', pos);
    if (depth == 0 && !trim(body.substr(pos, open - pos)).empty()) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 unexpected text in page");
    }
    if (open == std::string_view::npos) { break; }
    auto const end = body.find('>', open + 1U);
    if (end == std::string_view::npos) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 unfinished tag");
    }
    auto tag           = body.substr(open + 1U, end - open - 1U);
    pos                = end + 1U;
    bool const closing = tag.starts_with('/');
    bool const empty   = tag.ends_with('/');
    if (closing) { tag.remove_prefix(1); }
    if (empty && !closing) { tag.remove_suffix(1); }
    auto const name = tag.substr(0, tag.find_first_of(" \t\r\n"));
    if (name.empty() || name.find('/') != std::string_view::npos || name == "ListBucketResult" ||
        tag.find_first_of("<!?") != std::string_view::npos ||
        (closing && (empty || trim(tag) != name))) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 unexpected markup");
    }
    if (!closing) {
      if (depth == stack.size()) {
        throw std::runtime_error("kvikio: parse_list_objects_v2 excessive nesting");
      }
      stack[depth++] = {name, pos};
      if (!empty) { continue; }
    }
    if (depth == 0 || stack[depth - 1].name != name) {
      throw std::runtime_error("kvikio: parse_list_objects_v2 mismatched tags");
    }
    auto const begin = stack[--depth].begin;
    auto const text  = empty ? std::string_view{} : body.substr(begin, open - begin);
    if (name == "Contents" || name == "IsTruncated" || name == "NextContinuationToken" ||
        name == "KeyCount") {
      if (depth != 0) {
        throw std::runtime_error("kvikio: parse_list_objects_v2 misplaced page field");
      }
      if (name == "Contents") {
        if (!fields.key || fields.key->empty() || !fields.size) {
          throw std::runtime_error("kvikio: parse_list_objects_v2 missing object key or size");
        }
        page.entries.push_back(
          ListEntry{xml_unescape(*fields.key),
                    parse_unsigned_decimal(*fields.size, "Size"),
                    fields.etag ? xml_unescape(trim(*fields.etag)) : std::string{}});
        fields.key.reset();
        fields.size.reset();
        fields.etag.reset();
      } else if (name == "KeyCount") {
        set_once(fields.key_count, text);
      } else if (name == "IsTruncated") {
        set_once(fields.truncated, text);
      } else {
        set_once(fields.token, text);
      }
    } else if (depth == 1 && stack[0].name == "Contents") {
      if (name == "Key") { set_once(fields.key, text); }
      if (name == "Size") { set_once(fields.size, text); }
      if (name == "ETag") { set_once(fields.etag, text); }
    }
  }
  if (depth != 0) { throw std::runtime_error("kvikio: parse_list_objects_v2 unclosed tag"); }
  auto const truncated = fields.truncated;
  if (!truncated.has_value()) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 malformed page (missing <IsTruncated>)");
  }
  auto const truncated_text = trim(*truncated);
  if (truncated_text == "true") {
    page.is_truncated = true;
  } else if (truncated_text == "false") {
    page.is_truncated = false;
  } else {
    throw std::runtime_error("kvikio: parse_list_objects_v2 invalid <IsTruncated> value '" +
                             std::string{truncated_text} + "'");
  }

  if (auto const token = fields.token; token.has_value()) {
    page.next_continuation_token = xml_unescape(trim(*token));
  }
  if (page.is_truncated && page.next_continuation_token.empty()) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 truncated page missing non-empty <NextContinuationToken>");
  }

  if (auto const key_count = fields.key_count; key_count.has_value()) {
    page.key_count = parse_unsigned_decimal(*key_count, "KeyCount");
  } else {
    page.key_count = page.entries.size();
  }

  if (!trim(xml.substr(root_close + k_root_close.size())).empty()) {
    throw std::runtime_error(
      "kvikio: parse_list_objects_v2 unexpected content after </ListBucketResult>");
  }

  return page;
}

}  // namespace kvikio::experimental::detail::http::s3
