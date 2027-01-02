/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SPDX-FileCopyrightText: Copyright (c) 2016-2019 Vinnie Falco (vinnie dot falco at gmail dot com)
 * SPDX-License-Identifier: BSL-1.0
 */

/*
 * Portions of this file are derived from Boost.Beast (https://github.com/boostorg/beast):
 *
 * Copyright (c) 2016-2019 Vinnie Falco (vinnie dot falco at gmail dot com)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */
#pragma once

/// @file rules.hpp
/// @brief RFC 9110/9112 grammar primitives shared by `response_parser` and `chunked_decoder`.

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>

#include "experimental/http/codec/message.hpp"

namespace kvikio::experimental::detail::http::codec_detail {

enum class rc : std::uint8_t { ok, need_more, error };

/// Longest obs-folded header value the parser joins; longer folded values fail with `header_limit`.
inline constexpr std::size_t max_obs_fold = 4096;

/// Chunk-size lines (including extensions) longer than this are rejected.
inline constexpr std::size_t max_chunk_line = 8192;

// ------------------------------------------------------------------------------------------------
// Character classes (RFC 9110 §5.6.2 / §5.6.4)

consteval std::array<std::uint8_t, 256> make_tchar_table() noexcept
{
  std::array<std::uint8_t, 256> table{};
  for (unsigned c = '0'; c <= '9'; ++c) {
    table[c] = 1;
  }
  for (unsigned c = 'a'; c <= 'z'; ++c) {
    table[c] = 1;
  }
  for (unsigned c = 'A'; c <= 'Z'; ++c) {
    table[c] = 1;
  }
  for (char c : std::string_view{"!#$%&'*+-.^_`|~"}) {
    table[static_cast<unsigned char>(c)] = 1;
  }
  return table;
}
inline constexpr auto tchar_table = make_tchar_table();

/// qdtext = HTAB / SP / "!" / %x23-5B / %x5D-7E / obs-text
consteval std::array<std::uint8_t, 256> make_qdtext_table() noexcept
{
  std::array<std::uint8_t, 256> table{};
  table['\t'] = 1;
  table[' ']  = 1;
  table['!']  = 1;
  for (unsigned c = 0x23; c <= 0x5b; ++c) {
    table[c] = 1;
  }
  for (unsigned c = 0x5d; c <= 0x7e; ++c) {
    table[c] = 1;
  }
  for (unsigned c = 0x80; c <= 0xff; ++c) {
    table[c] = 1;
  }
  return table;
}
inline constexpr auto qdtext_table = make_qdtext_table();

/// quoted-pair second octet: HTAB / SP / VCHAR / obs-text
consteval std::array<std::uint8_t, 256> make_qpchar_table() noexcept
{
  std::array<std::uint8_t, 256> table{};
  table['\t'] = 1;
  for (unsigned c = 0x20; c <= 0x7e; ++c) {
    table[c] = 1;
  }
  for (unsigned c = 0x80; c <= 0xff; ++c) {
    table[c] = 1;
  }
  return table;
}
inline constexpr auto qpchar_table = make_qpchar_table();

inline bool is_tchar(char c) noexcept { return tchar_table[static_cast<unsigned char>(c)] != 0; }
inline bool is_qdtext(char c) noexcept { return qdtext_table[static_cast<unsigned char>(c)] != 0; }
inline bool is_qpchar(char c) noexcept { return qpchar_table[static_cast<unsigned char>(c)] != 0; }
inline bool is_digit(char c) noexcept { return static_cast<unsigned char>(c - '0') < 10; }
inline bool is_ws(char c) noexcept { return c == ' ' || c == '\t'; }

inline bool is_ctl(char c) noexcept
{
  auto const byte = static_cast<unsigned char>(c);
  return byte < 0x20 || byte == 0x7f;
}

inline int unhex(char c) noexcept
{
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

inline std::string_view make_view(char const* first, char const* last) noexcept
{
  return {first, static_cast<std::size_t>(last - first)};
}

inline char const* trim_back(char const* it, char const* first) noexcept
{
  while (it != first && is_ws(it[-1])) {
    --it;
  }
  return it;
}

inline std::string_view trim_ows(std::string_view text) noexcept
{
  while (!text.empty() && is_ws(text.front())) {
    text.remove_prefix(1);
  }
  while (!text.empty() && is_ws(text.back())) {
    text.remove_suffix(1);
  }
  return text;
}

/// ASCII case-insensitive equality against a lowercase literal.
inline bool iequals_lower(std::string_view text, std::string_view lower) noexcept
{
  if (text.size() != lower.size()) return false;
  for (std::size_t i = 0; i < text.size(); ++i) {
    auto ch = static_cast<unsigned char>(text[i]);
    if (ch >= 'A' && ch <= 'Z') { ch = static_cast<unsigned char>(ch | 0x20U); }
    if (ch != static_cast<unsigned char>(lower[i])) return false;
  }
  return true;
}

// ------------------------------------------------------------------------------------------------
// Scanning

/// First byte in `[ptr, last)` that is a control character (< 0x20, including HTAB/CR/LF, or DEL),
/// or `last`. Uses 16-byte SSE2 or 8-byte SWAR steps without reading past `last`.
inline char const* find_ctl(char const* ptr, char const* last) noexcept
{
#if defined(__SSE2__)
  __m128i const c1f = _mm_set1_epi8(0x1f);
  __m128i const del = _mm_set1_epi8(0x7f);
  while (last - ptr >= 16) {
    __m128i const vec = _mm_loadu_si128(reinterpret_cast<__m128i const*>(ptr));
    __m128i const lt  = _mm_cmpeq_epi8(_mm_min_epu8(vec, c1f), vec);
    __m128i const d   = _mm_cmpeq_epi8(vec, del);
    auto const mask   = static_cast<unsigned>(_mm_movemask_epi8(_mm_or_si128(lt, d)));
    if (mask != 0) return ptr + std::countr_zero(mask);
    ptr += 16;
  }
#endif
  if constexpr (std::endian::native == std::endian::little) {
    constexpr std::uint64_t ones  = 0x0101010101010101ULL;
    constexpr std::uint64_t highs = 0x8080808080808080ULL;
    while (last - ptr >= 8) {
      std::uint64_t word = 0;
      std::memcpy(&word, ptr, sizeof word);
      std::uint64_t const below = (word - ones * 0x20U) & ~word & highs;
      std::uint64_t const xdel  = word ^ (ones * 0x7fU);
      std::uint64_t const del   = (xdel - ones) & ~xdel & highs;
      std::uint64_t const hit   = below | del;
      if (hit != 0) return ptr + (std::countr_zero(hit) >> 3);
      ptr += 8;
    }
  }
  while (ptr < last && !is_ctl(*ptr)) {
    ++ptr;
  }
  return ptr;
}

/// First byte in `[ptr, last)` outside `[A-Za-z0-9-]`, or `last`.
/// Callers finish rare tchars (`_`, `.`, ...) per byte and check for `':'`.
inline char const* skip_common_name_chars(char const* ptr, char const* last) noexcept
{
#if defined(__SSE2__)
  __m128i const bit5 = _mm_set1_epi8(0x20);
  __m128i const lo_a = _mm_set1_epi8('a');
  __m128i const n_az = _mm_set1_epi8('z' - 'a');
  __m128i const lo_0 = _mm_set1_epi8('0');
  __m128i const n_09 = _mm_set1_epi8('9' - '0');
  __m128i const dash = _mm_set1_epi8('-');
  while (last - ptr >= 16) {
    __m128i const vec   = _mm_loadu_si128(reinterpret_cast<__m128i const*>(ptr));
    __m128i const ya    = _mm_sub_epi8(_mm_or_si128(vec, bit5), lo_a);
    __m128i const alpha = _mm_cmpeq_epi8(_mm_min_epu8(ya, n_az), ya);
    __m128i const xd    = _mm_sub_epi8(vec, lo_0);
    __m128i const digit = _mm_cmpeq_epi8(_mm_min_epu8(xd, n_09), xd);
    __m128i const ok    = _mm_or_si128(_mm_or_si128(alpha, digit), _mm_cmpeq_epi8(vec, dash));
    auto const bad      = static_cast<unsigned>(~_mm_movemask_epi8(ok)) & 0xffffU;
    if (bad != 0) return ptr + std::countr_zero(bad);
    ptr += 16;
  }
#endif
  if constexpr (std::endian::native == std::endian::little) {
    constexpr std::uint64_t ones  = 0x0101010101010101ULL;
    constexpr std::uint64_t highs = 0x8080808080808080ULL;
    constexpr std::uint64_t low7  = 0x7f7f7f7f7f7f7f7fULL;
    while (last - ptr >= 8) {
      std::uint64_t word = 0;
      std::memcpy(&word, ptr, sizeof word);
      std::uint64_t const low = word & low7;
      auto const between      = [low](std::uint64_t lo, std::uint64_t hi) noexcept {
        return (ones * (127 + hi) - low) & (low + ones * (127 - lo));
      };
      std::uint64_t const dash    = word ^ (ones * 0x2dU);
      std::uint64_t const is_dash = ~(((dash & low7) + low7) | dash);
      std::uint64_t const ok =
        (between(0x60, 0x7b) | between(0x40, 0x5b) | between(0x2f, 0x3a) | is_dash) & ~word & highs;
      std::uint64_t const bad = ~ok & highs;
      if (bad != 0) return ptr + (std::countr_zero(bad) >> 3);
      ptr += 8;
    }
  }
  while (ptr < last) {
    char const ch = *ptr;
    if ((ch < 'a' || ch > 'z') && (ch < 'A' || ch > 'Z') && (ch < '0' || ch > '9') && ch != '-') {
      break;
    }
    ++ptr;
  }
  return ptr;
}

/// Scan a reason phrase or field value up to CRLF. HTAB and obs-text are allowed; any other
/// control byte fails with `bad_char`; CR must be followed by LF.
/// @param ptr [in,out] start; on `ok` one past the LF.
/// @param token_last [out] on `ok`, the position of the CR.
inline rc scan_to_eol(char const*& ptr,
                      char const* last,
                      char const*& token_last,
                      parse_error bad_char,
                      parse_error& err) noexcept
{
  char const* cur = ptr;
  for (;;) {
    cur = find_ctl(cur, last);
    if (cur == last) return rc::need_more;
    if (*cur == '\t') {
      ++cur;
      continue;
    }
    if (*cur == '\r') {
      if (cur + 1 >= last) return rc::need_more;
      if (cur[1] != '\n') {
        err = parse_error::bad_line_ending;
        return rc::error;
      }
      token_last = cur;
      ptr        = cur + 2;
      return rc::ok;
    }
    err = bad_char;
    return rc::error;
  }
}

/// One past the next CRLF in `[ptr, last)`, or nullptr (need more, or `bad_line_ending` in `err`
/// when CR is followed by a non-LF byte).
inline char const* find_eol(char const* ptr, char const* last, parse_error& err) noexcept
{
  if (last - ptr < 2) { return nullptr; }
  auto const* cr =
    static_cast<char const*>(std::memchr(ptr, '\r', static_cast<std::size_t>(last - ptr)));
  if (cr == nullptr || cr + 1 >= last) return nullptr;
  if (cr[1] != '\n') {
    err = parse_error::bad_line_ending;
    return nullptr;
  }
  return cr + 2;
}

// ------------------------------------------------------------------------------------------------
// Status line

/// status-line = HTTP-version SP 3DIGIT SP reason-phrase CRLF; only HTTP/1.0 and HTTP/1.1.
inline rc parse_status_line(char const*& ptr,
                            char const* last,
                            unsigned& version,
                            unsigned& status,
                            parse_error& err) noexcept
{
  char const* it = ptr;
  if (last - it < 8) return rc::need_more;
  if (it[0] != 'H' || it[1] != 'T' || it[2] != 'T' || it[3] != 'P' || it[4] != '/' ||
      !is_digit(it[5]) || it[6] != '.' || !is_digit(it[7])) {
    err = parse_error::bad_version;
    return rc::error;
  }
  version = static_cast<unsigned>(10 * (it[5] - '0') + (it[7] - '0'));
  if (version != 10 && version != 11) {
    err = parse_error::bad_version;
    return rc::error;
  }
  it += 8;
  if (it == last) return rc::need_more;
  if (*it++ != ' ') {
    err = parse_error::bad_version;
    return rc::error;
  }
  if (last - it < 4) return rc::need_more;
  if (!is_digit(it[0]) || !is_digit(it[1]) || !is_digit(it[2]) || it[3] != ' ') {
    err = parse_error::bad_status;
    return rc::error;
  }
  status = static_cast<unsigned>(100 * (it[0] - '0') + 10 * (it[1] - '0') + (it[2] - '0'));
  it += 4;
  char const* reason_last = nullptr;
  rc const res            = scan_to_eol(it, last, reason_last, parse_error::bad_reason, err);
  if (res != rc::ok) return res;
  ptr = it;
  return rc::ok;
}

// ------------------------------------------------------------------------------------------------
// Fields

/// One parsed `name: value` line. When `folded`, `[first, last)` spans multiple physical lines
/// (obs-fold) and must be joined with `join_folded`; otherwise it is the trimmed value.
struct raw_field {
  std::string_view name;
  char const* first{nullptr};
  char const* last{nullptr};
  bool folded{false};
};

/// header-field = field-name ":" OWS field-value OWS, with obs-fold (CRLF 1*(SP/HTAB)).
/// Needs one byte past the line's CRLF to rule out a continuation line.
/// @param ptr [in,out] line start; on `ok` the start of the next line.
inline rc parse_field_exact(char const*& ptr,
                            char const* last,
                            raw_field& out,
                            parse_error& err) noexcept
{
  char const* const first = ptr;
  char const* it          = skip_common_name_chars(ptr, last);
  for (;;) {
    if (it >= last) return rc::need_more;
    if (*it == ':') break;
    if (!is_tchar(*it)) {
      err = parse_error::bad_field;
      return rc::error;
    }
    ++it;
  }
  if (it == first) {
    err = parse_error::bad_field;
    return rc::error;
  }
  out.name   = make_view(first, it);
  out.first  = nullptr;
  out.last   = nullptr;
  out.folded = false;
  ++it;  // ':'
  for (;;) {
    while (true) {
      if (it >= last) return rc::need_more;
      if (!is_ws(*it)) break;
      ++it;
    }
    char const* const seg_first = it;
    char const* seg_last        = nullptr;
    rc const res                = scan_to_eol(it, last, seg_last, parse_error::bad_value, err);
    if (res != rc::ok) return res;
    if (it >= last) return rc::need_more;  // look one byte past CRLF for obs-fold
    seg_last = trim_back(seg_last, seg_first);
    if (seg_last != seg_first) {
      if (out.first == nullptr) {
        out.first = seg_first;
      } else {
        out.folded = true;
      }
      out.last = seg_last;
    }
    if (!is_ws(*it)) break;
    ++it;  // continuation line
  }
  if (out.first == nullptr) { out.first = out.last = it; }
  ptr = it;
  return rc::ok;
}

/// Fast path for single-line fields without HTAB or obs-fold; all other lines defer to
/// `parse_field_exact` so results are identical by construction.
inline rc parse_field(char const*& ptr, char const* last, raw_field& out, parse_error& err) noexcept
{
  char const* const eol = find_ctl(ptr, last);
  if (last - eol > 2 && eol[0] == '\r' && eol[1] == '\n' && !is_ws(eol[2])) {
    char const* name_end = skip_common_name_chars(ptr, eol);
    while (name_end != eol && *name_end != ':' && is_tchar(*name_end)) {
      ++name_end;
    }
    if (name_end != ptr && name_end != eol && *name_end == ':') {
      char const* val_begin = name_end + 1;
      while (val_begin != eol && is_ws(*val_begin)) {
        ++val_begin;
      }
      out.name   = make_view(ptr, name_end);
      out.first  = val_begin;
      out.last   = trim_back(eol, val_begin);
      out.folded = false;
      ptr        = eol + 2;
      return rc::ok;
    }
  }
  return parse_field_exact(ptr, last, out, err);
}

/// Join an obs-folded value: non-empty physical segments, each trimmed, separated by one SP.
/// @return false when the joined value exceeds `max_obs_fold`.
inline bool join_folded(char const* first,
                        char const* last,
                        std::array<char, max_obs_fold>& buf,
                        std::string_view& out) noexcept
{
  std::size_t out_len = 0;
  char const* seg     = first;
  while (seg < last) {
    auto const* cr =
      static_cast<char const*>(std::memchr(seg, '\r', static_cast<std::size_t>(last - seg)));
    char const* const seg_end = cr != nullptr ? cr : last;
    char const* trim_begin    = seg;
    while (trim_begin < seg_end && is_ws(*trim_begin)) {
      ++trim_begin;
    }
    char const* const trim_end = trim_back(seg_end, trim_begin);
    if (trim_begin != trim_end) {
      auto const len = static_cast<std::size_t>(trim_end - trim_begin);
      if (out_len != 0) {
        if (out_len == max_obs_fold) return false;
        buf[out_len++] = ' ';
      }
      if (len > max_obs_fold - out_len) return false;
      std::memcpy(buf.data() + out_len, trim_begin, len);
      out_len += len;
    }
    seg = cr != nullptr ? cr + 2 : last;
  }
  out = {buf.data(), out_len};
  return true;
}

// ------------------------------------------------------------------------------------------------
// Token lists and numbers

/// `#token` list iteration (empty elements allowed, tokens must be comma-separated).
/// @return 1 with `tok` set, 0 at the end, -1 on a malformed list.
inline int next_opt_token(char const*& it,
                          char const* end,
                          bool& need_comma,
                          std::string_view& tok) noexcept
{
  for (;;) {
    while (it != end && is_ws(*it)) {
      ++it;
    }
    if (it == end) return 0;
    if (is_tchar(*it)) {
      if (need_comma) return -1;
      char const* const tok_start = it;
      while (it != end && is_tchar(*it)) {
        ++it;
      }
      tok        = make_view(tok_start, it);
      need_comma = true;
      return 1;
    }
    if (*it != ',') return -1;
    need_comma = false;
    ++it;
  }
}

/// 1*DIGIT into a `uint64_t` with overflow detection.
inline bool parse_dec(std::string_view text, std::uint64_t& value) noexcept
{
  if (text.empty()) return false;
  std::uint64_t tmp = 0;
  for (char ch : text) {
    if (!is_digit(ch) || tmp > std::numeric_limits<std::uint64_t>::max() / 10) return false;
    tmp *= 10;
    auto const digit = static_cast<std::uint64_t>(ch - '0');
    if (std::numeric_limits<std::uint64_t>::max() - tmp < digit) return false;
    tmp += digit;
  }
  value = tmp;
  return true;
}

/// Fast path for 1..19 decimal digits (cannot overflow) at `[ptr, last)`.
/// @return pointer past the digits, or nullptr when there are none or more than 19.
inline char const* parse_dec_short(char const* ptr, char const* last, std::uint64_t& value) noexcept
{
  char const* it    = ptr;
  std::uint64_t acc = 0;
  while (it != last && is_digit(*it)) {
    acc = acc * 10 + static_cast<std::uint64_t>(*it - '0');
    ++it;
  }
  auto const digits = it - ptr;
  if (digits == 0 || digits > 19) return nullptr;
  value = acc;
  return it;
}

/// 1*HEXDIG with overflow detection; `it` must be followed by a non-hex byte inside the buffer
/// (the chunk line's CR guarantees one).
inline bool parse_hex(char const*& it, std::uint64_t& value) noexcept
{
  int digit = unhex(*it);
  if (digit < 0) return false;
  std::uint64_t tmp = 0;
  do {
    if (tmp > std::numeric_limits<std::uint64_t>::max() / 16) return false;
    tmp *= 16;
    tmp += static_cast<std::uint64_t>(digit);
    digit = unhex(*++it);
  } while (digit >= 0);
  value = tmp;
  return true;
}

/// chunk-ext = *( BWS ";" BWS chunk-ext-name [ BWS "=" BWS chunk-ext-val ] )
/// Stops at the first byte that cannot continue an extension (normally CR).
inline rc parse_chunk_extensions(char const*& it, char const* last, parse_error& err) noexcept
{
  auto bad = [&err] {
    err = parse_error::bad_chunk_extension;
    return rc::error;
  };
  for (;;) {
    if (it == last) return rc::need_more;
    if (*it != ' ' && *it != '\t' && *it != ';') return rc::ok;
    while (is_ws(*it)) {
      if (++it == last) return rc::need_more;
    }
    if (*it != ';') return bad();
    bool more_params = true;
    while (more_params) {
      more_params = false;
      ++it;  // ';'
      for (;;) {
        if (it == last) return rc::need_more;
        if (!is_ws(*it)) break;
        ++it;
      }
      if (!is_tchar(*it)) return bad();
      do {
        if (++it == last) return rc::need_more;
      } while (is_tchar(*it));
      bool bws = false;
      if (is_ws(*it)) {
        do {
          if (++it == last) return rc::need_more;
        } while (is_ws(*it));
        bws = true;
      }
      if (*it == ';') {
        more_params = true;
        continue;
      }
      if (*it != '=') {
        if (bws) return bad();
        return rc::ok;
      }
      ++it;  // '='
      for (;;) {
        if (it == last) return rc::need_more;
        if (!is_ws(*it)) break;
        ++it;
      }
      if (*it != '"') {
        if (!is_tchar(*it)) return bad();
        do {
          if (++it == last) return rc::need_more;
        } while (is_tchar(*it));
      } else {
        for (;;) {
          if (++it == last) return rc::need_more;
          if (*it == '"') break;
          if (*it == '\\') {
            if (++it == last) return rc::need_more;
            if (!is_qpchar(*it)) return bad();
          } else if (!is_qdtext(*it)) {
            return bad();
          }
        }
        ++it;
      }
    }
  }
}

}  // namespace kvikio::experimental::detail::http::codec_detail
