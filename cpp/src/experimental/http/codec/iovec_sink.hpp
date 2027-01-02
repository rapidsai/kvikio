/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file iovec_sink.hpp
/// @brief Zero-allocation cursor over destination iovecs for direct response-body receives.

#include <sys/uio.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <system_error>

namespace kvikio::experimental::detail::http {

/// Cursor over destination iovecs: `window()` / `contiguous_window()` describe the next direct
/// receive target and `commit()` advances after the CQE. Zero-length iovecs are skipped.
class iovec_sink {
 public:
  /// Empty sink (capacity 0).
  iovec_sink() noexcept = default;
  explicit iovec_sink(std::span<iovec const> dst) noexcept;

  /// Validate response length against remaining destination capacity before any body byte arrives.
  /// @return `errc::http_length_mismatch` when `content_length > remaining()`, else success.
  [[nodiscard]] std::error_code init(std::optional<std::uint64_t> content_length) const noexcept;

  /// Copy body bytes that arrived alongside the response header.
  /// @note Bytes beyond `remaining()` are dropped.
  void copy_in(std::span<char const> leftover) noexcept;

  /// Fill a prefix of @p scratch describing the next receive window up to @p max_bytes without
  /// advancing the cursor.
  [[nodiscard]] std::span<iovec> window(std::span<iovec> scratch,
                                        std::uint64_t max_bytes) const noexcept;

  /// Single-iovec fast path: returns true when the next `min(max_bytes, remaining())` bytes lie
  /// within one destination iovec so a plain `RECV` suffices.
  [[nodiscard]] bool contiguous_window(std::byte*& ptr,
                                       std::uint64_t& len,
                                       std::uint64_t max_bytes) const noexcept;

  /// Advance the cursor by @p bytes received directly into the window (clamped to `remaining()`).
  void commit(std::uint64_t bytes) noexcept;

  [[nodiscard]] std::uint64_t written() const noexcept { return _written; }
  [[nodiscard]] std::uint64_t remaining() const noexcept { return _capacity - _written; }
  [[nodiscard]] std::uint64_t capacity() const noexcept { return _capacity; }

 private:
  void advance(std::uint64_t bytes) noexcept;

  std::span<iovec const> _dst{};
  std::size_t _idx{0};
  std::uint64_t _off{0};
  std::uint64_t _written{0};
  std::uint64_t _capacity{0};
};

}  // namespace kvikio::experimental::detail::http
