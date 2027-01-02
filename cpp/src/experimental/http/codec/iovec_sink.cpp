/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/codec/iovec_sink.hpp"

#include <algorithm>
#include <cstring>

#include "experimental/http/errc.hpp"

namespace kvikio::experimental::detail::http {

iovec_sink::iovec_sink(std::span<iovec const> dst) noexcept : _dst(dst)
{
  for (auto const& vec : dst) {
    _capacity += vec.iov_len;
  }
  while (_idx < _dst.size() && _dst[_idx].iov_len == 0) {
    ++_idx;
  }
}

std::error_code iovec_sink::init(std::optional<std::uint64_t> content_length) const noexcept
{
  if (content_length && *content_length > remaining()) {
    return make_error_code(errc::http_length_mismatch);
  }
  return {};
}

void iovec_sink::advance(std::uint64_t bytes) noexcept
{
  _written += bytes;
  while (bytes != 0) {
    std::uint64_t const room = _dst[_idx].iov_len - _off;
    if (bytes < room) {
      _off += bytes;
      return;
    }
    bytes -= room;
    _off = 0;
    ++_idx;
  }
  while (_idx < _dst.size() && _dst[_idx].iov_len - _off == 0) {
    _off = 0;
    ++_idx;
  }
}

void iovec_sink::copy_in(std::span<char const> leftover) noexcept
{
  std::uint64_t bytes       = std::min<std::uint64_t>(leftover.size(), remaining());
  char const* src           = leftover.data();
  std::size_t idx           = _idx;
  std::uint64_t off         = _off;
  std::uint64_t const total = bytes;
  while (bytes != 0) {
    iovec const& vec         = _dst[idx];
    std::uint64_t const step = std::min<std::uint64_t>(vec.iov_len - off, bytes);
    if (step != 0) {
      std::memcpy(static_cast<char*>(vec.iov_base) + off, src, static_cast<std::size_t>(step));
    }
    src += step;
    bytes -= step;
    off = 0;
    ++idx;
  }
  advance(total);
}

std::span<iovec> iovec_sink::window(std::span<iovec> scratch,
                                    std::uint64_t max_bytes) const noexcept
{
  std::uint64_t budget = std::min(max_bytes, remaining());
  std::size_t count    = 0;
  std::size_t idx      = _idx;
  std::uint64_t off    = _off;
  while (budget != 0 && count < scratch.size() && idx < _dst.size()) {
    iovec const& vec         = _dst[idx];
    std::uint64_t const room = vec.iov_len - off;
    if (room != 0) {
      std::uint64_t const step = std::min(room, budget);
      scratch[count].iov_base  = static_cast<char*>(vec.iov_base) + off;
      scratch[count].iov_len   = static_cast<std::size_t>(step);
      ++count;
      budget -= step;
    }
    off = 0;
    ++idx;
  }
  return scratch.first(count);
}

bool iovec_sink::contiguous_window(std::byte*& ptr,
                                   std::uint64_t& len,
                                   std::uint64_t max_bytes) const noexcept
{
  std::uint64_t const want = std::min(max_bytes, remaining());
  if (want == 0) return false;
  iovec const& vec = _dst[_idx];
  if (vec.iov_len - _off < want) return false;
  ptr = static_cast<std::byte*>(vec.iov_base) + _off;
  len = want;
  return true;
}

void iovec_sink::commit(std::uint64_t bytes) noexcept { advance(std::min(bytes, remaining())); }

}  // namespace kvikio::experimental::detail::http
