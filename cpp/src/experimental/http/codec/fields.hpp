/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file fields.hpp
/// @brief Known HTTP/S3 field lookup: `switch (len)` plus masked 4/8-byte word comparison.

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <type_traits>

namespace kvikio::experimental::detail::http {

/// Header fields the codec recognises without a linear string compare chain.
enum class known_field : std::uint8_t {
  unknown,
  connection,
  content_length,
  content_range,
  content_type,
  date,
  etag,
  last_modified,
  proxy_connection,
  retry_after,
  transfer_encoding,
  x_amz_id_2,
  x_amz_request_id,
  x_amz_retry_after,
};

namespace codec_detail {

/// String literal usable as a C++20 class-type non-type template parameter.
template <std::size_t N>
struct field_literal {
  char chars[N];

  // NOLINTNEXTLINE(google-explicit-constructor): implicit so a literal deduces the NTTP
  consteval field_literal(char const (&literal)[N]) noexcept
  {
    for (std::size_t i = 0; i < N; ++i) {
      chars[i] = literal[i];
    }
  }

  [[nodiscard]] static constexpr std::size_t size() noexcept { return N - 1; }
};

/// Byte offset of the i-th compared word for a name of length `name_len`: consecutive words,
/// overlapping the final word so every load stays inside the name.
constexpr std::size_t word_offset(std::size_t idx,
                                  std::size_t name_len,
                                  std::size_t word_len) noexcept
{
  return (idx + 1) * word_len <= name_len ? idx * word_len : name_len - word_len;
}

template <class Word, std::size_t N>
constexpr Word literal_word(field_literal<N> const& lit, std::size_t offset) noexcept
{
  Word word = 0;
  for (std::size_t i = 0; i < sizeof(Word); ++i) {
    auto const byte = static_cast<Word>(static_cast<unsigned char>(lit.chars[offset + i]));
    auto const shift =
      std::endian::native == std::endian::little ? 8 * i : 8 * (sizeof(Word) - 1 - i);
    word = static_cast<Word>(word | static_cast<Word>(byte << shift));
  }
  return word;
}

template <class Word>
constexpr Word lower_mask() noexcept
{
  Word mask = 0;
  for (std::size_t i = 0; i < sizeof(Word); ++i) {
    mask = static_cast<Word>((mask << 8) | 0x20U);
  }
  return mask;
}

/// Compile-time word table for `L` at `word_offset` positions.
template <field_literal L, class Word>
inline constexpr auto literal_words = [] {
  constexpr std::size_t name_len   = decltype(L)::size();
  constexpr std::size_t word_count = (name_len + sizeof(Word) - 1) / sizeof(Word);
  std::array<Word, word_count> words{};
  for (std::size_t i = 0; i < word_count; ++i) {
    words[i] = literal_word<Word>(L, word_offset(i, name_len, sizeof(Word)));
  }
  return words;
}();

template <class Word>
inline Word load_word(char const* ptr) noexcept
{
  Word word;
  std::memcpy(&word, ptr, sizeof(Word));
  return word;
}

template <std::size_t N>
consteval bool all_have_lower_bit(field_literal<N> const& lit) noexcept
{
  for (std::size_t i = 0; i < field_literal<N>::size(); ++i) {
    if ((static_cast<unsigned char>(lit.chars[i]) & 0x20U) == 0) { return false; }
  }
  return true;
}

/// Case-insensitive compare of `ptr[0, L.size())` against lowercase literal `L` using overlapping
/// word loads OR'ed with `0x20` per byte. Exact for all names in `known_field`: their characters
/// are lowercase letters, `'-'`, and `'2'`, each sharing its `0x20`-folded value only with its
/// uppercase letter or a control character already rejected by the field-name token scan.
template <field_literal L>
inline bool ieq(char const* ptr) noexcept
{
  constexpr std::size_t name_len = decltype(L)::size();
  static_assert(name_len >= 4);
  static_assert(all_have_lower_bit(L), "ieq<L> requires every character in L to have bit 0x20 set");
  using word             = std::conditional_t<(name_len >= 8), std::uint64_t, std::uint32_t>;
  constexpr auto& lwords = literal_words<L, word>;
  constexpr auto mask    = lower_mask<word>();
  word diff              = 0;
  for (std::size_t i = 0; i < lwords.size(); ++i) {
    auto const loaded = load_word<word>(ptr + word_offset(i, name_len, sizeof(word)));
    diff |= static_cast<word>((loaded | mask) ^ lwords[i]);
  }
  return diff == 0;
}

}  // namespace codec_detail

/// Map a validated RFC 9110 field-name token to its `known_field` id (case-insensitive).
/// @note Exactness relies on @p name being a token (no control characters).
#if defined(__GNUC__)
[[gnu::always_inline]]
#endif
[[nodiscard]] inline known_field
lookup_field(std::string_view name) noexcept
{
  using codec_detail::ieq;
  char const* const ptr = name.data();
  switch (name.size()) {
    case 4:
      if (ieq<"etag">(ptr)) return known_field::etag;
      if (ieq<"date">(ptr)) return known_field::date;
      break;
    case 10:
      if (ieq<"x-amz-id-2">(ptr)) return known_field::x_amz_id_2;
      if (ieq<"connection">(ptr)) return known_field::connection;
      break;
    case 11:
      if (ieq<"retry-after">(ptr)) return known_field::retry_after;
      break;
    case 12:
      if (ieq<"content-type">(ptr)) return known_field::content_type;
      break;
    case 13:
      if (ieq<"content-range">(ptr)) return known_field::content_range;
      if (ieq<"last-modified">(ptr)) return known_field::last_modified;
      break;
    case 14:
      if (ieq<"content-length">(ptr)) return known_field::content_length;
      break;
    case 16:
      if (ieq<"x-amz-request-id">(ptr)) return known_field::x_amz_request_id;
      if (ieq<"proxy-connection">(ptr)) return known_field::proxy_connection;
      break;
    case 17:
      if (ieq<"transfer-encoding">(ptr)) return known_field::transfer_encoding;
      if (ieq<"x-amz-retry-after">(ptr)) return known_field::x_amz_retry_after;
      break;
    default: break;
  }
  return known_field::unknown;
}

}  // namespace kvikio::experimental::detail::http
