/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sys/uio.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "experimental/local_file.hpp"
#include "experimental/request.hpp"

namespace kvikio::experimental::detail {

inline constexpr std::size_t io_block_size = 4096;
inline constexpr std::size_t max_file_range_end =
  static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
inline constexpr std::size_t min_dynamic_io_size   = 256UL << 10;
inline constexpr std::size_t max_dynamic_io_size   = 16UL << 20;
inline constexpr std::size_t max_read_sqe_bytes    = max_contiguous_read_op_bytes;
inline constexpr std::size_t inline_iovec_capacity = 16;
inline constexpr std::size_t wide_iovec_capacity   = static_cast<std::size_t>(IOV_MAX);

/// Small-buffer vector for trivially copyable elements (`iovec`, chunk indices) that avoids heap
/// allocation up to `InlineCap`, honors exact `reserve(count)` capacities above `InlineCap`, grows
/// once to at least `SpillCap` on overflow beyond its current capacity, and retains heap capacity
/// across `clear()` calls.
template <class T, std::size_t InlineCap, std::size_t SpillCap = InlineCap * 2>
class SmallVec {
  static_assert(std::is_trivially_copyable_v<T>);
  static_assert(SpillCap >= InlineCap);

 public:
  static constexpr std::size_t inline_capacity = InlineCap;
  static constexpr std::size_t spill_capacity  = SpillCap;

  SmallVec()                           = default;
  SmallVec(SmallVec const&)            = delete;
  SmallVec& operator=(SmallVec const&) = delete;

  SmallVec(SmallVec&& other) noexcept
    : _inline(other._inline), _heap(std::move(other._heap)), _size(std::exchange(other._size, 0))
  {
  }

  SmallVec& operator=(SmallVec&& other) noexcept
  {
    if (this != &other) {
      _inline = other._inline;
      _heap   = std::move(other._heap);
      _size   = std::exchange(other._size, 0);
    }
    return *this;
  }

  void clear() noexcept
  {
    _size = 0;
    _heap.clear();
  }

  void reserve(std::size_t count)
  {
    if (count > InlineCap) { _heap.reserve(count); }
  }

  [[nodiscard]] std::size_t capacity() const noexcept
  {
    return std::max(InlineCap, _heap.capacity());
  }

  void push_back(T const& value)
  {
    if (_heap.empty()) {
      if (_size < InlineCap) {
        _inline[_size++] = value;
        return;
      }
      if (_heap.capacity() <= InlineCap) { _heap.reserve(SpillCap); }
      _heap.assign(_inline.begin(), _inline.end());
    } else if (_heap.size() == _heap.capacity() && _heap.capacity() < SpillCap) {
      _heap.reserve(SpillCap);
    }
    _heap.push_back(value);
    _size = _heap.size();
  }

  void truncate(std::size_t new_size) noexcept
  {
    assert(new_size <= _size);
    _size = new_size;
    if (!_heap.empty()) { _heap.resize(new_size); }
  }

  [[nodiscard]] T* data() noexcept { return _heap.empty() ? _inline.data() : _heap.data(); }
  [[nodiscard]] T const* data() const noexcept
  {
    return _heap.empty() ? _inline.data() : _heap.data();
  }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }
  [[nodiscard]] bool empty() const noexcept { return _size == 0; }
  [[nodiscard]] T& front() noexcept { return data()[0]; }
  [[nodiscard]] T const& front() const noexcept { return data()[0]; }
  [[nodiscard]] T& back() noexcept { return data()[_size - 1]; }
  [[nodiscard]] T const& back() const noexcept { return data()[_size - 1]; }
  [[nodiscard]] T& operator[](std::size_t index) noexcept { return data()[index]; }
  [[nodiscard]] T const& operator[](std::size_t index) const noexcept { return data()[index]; }
  [[nodiscard]] std::span<T> span() noexcept { return {data(), _size}; }
  [[nodiscard]] std::span<T const> span() const noexcept { return {data(), _size}; }

 private:
  std::array<T, InlineCap> _inline {};
  std::vector<T> _heap;
  std::size_t _size{0};
};

using IovecVec = SmallVec<iovec, inline_iovec_capacity, wide_iovec_capacity>;

/// Build a contiguous `ChunkRange` covering half-open `[first, last)` without 32-bit narrowing.
[[nodiscard]] constexpr ChunkRange make_chunk_range(std::size_t first, std::size_t last) noexcept
{
  assert(last >= first);
  return ChunkRange{first, last - first};
}

/// One physical io_uring operation embedded directly inside an `IoSlot` and reused across requests.
/// Owned exclusively by one reactor worker thread; invokes the observer before settling its credit.
struct IoUringOp {
  RequestCore* coordinator{nullptr};
  LocalFile const* file{nullptr};
  SliceObserver* observer{nullptr};
  ReadSlice const* slice{nullptr};
  std::size_t slice_index{0};
  ByteRange io_range{};
  /// Exact logical bytes required for completion (`<= io_range.size`; smaller only when an
  /// EOF-ending chunk is block-padded for `O_DIRECT` within caller-declared `HostChunk::capacity`).
  std::size_t expected_bytes{0};
  IovecVec iovecs;
  /// Contiguous range `[begin, begin + count)` into `slice->host_chunks` filled by this op.
  ChunkRange chunks{};
  /// Leading entries of `chunks` already published via `on_slice_progress` on earlier partial CQEs.
  std::size_t published_chunks{0};
  std::size_t published_bytes{0};
  int fd{-1};
  bool use_direct_io{false};

  IoUringOp()                            = default;
  IoUringOp(IoUringOp const&)            = delete;
  IoUringOp& operator=(IoUringOp const&) = delete;
  IoUringOp(IoUringOp&&)                 = default;
  IoUringOp& operator=(IoUringOp&&)      = default;

  void clear() noexcept
  {
    coordinator    = nullptr;
    file           = nullptr;
    observer       = nullptr;
    slice          = nullptr;
    slice_index    = 0;
    io_range       = {};
    expected_bytes = 0;
    iovecs.clear();
    chunks           = {};
    published_chunks = 0;
    published_bytes  = 0;
    fd               = -1;
    use_direct_io    = false;
    _terminal        = false;
  }

  /// Publish any leading scatter chunks completely filled within @p bytes_read.
  void publish_filled_chunks(std::size_t bytes_read) noexcept
  {
    if (observer == nullptr || slice == nullptr || chunks.empty()) return;
    auto const first = published_chunks;
    auto const limit =
      std::min<std::size_t>(chunks.count, slice->host_chunks.size() - chunks.begin);
    while (published_chunks < limit) {
      auto const chunk_bytes = slice->host_chunks[chunks.begin + published_chunks].range.size;
      if (published_bytes + chunk_bytes > bytes_read) break;
      published_bytes += chunk_bytes;
      ++published_chunks;
    }
    if (published_chunks > first) {
      auto const ready = make_chunk_range(chunks.begin + first, chunks.begin + published_chunks);
      observer->on_slice_progress(slice_index, *slice, {}, ready, true);
    }
  }

  void finish_success() noexcept
  {
    if (_terminal) return;
    _terminal = true;
    if (observer != nullptr && slice != nullptr) {
      ByteRange const logical_range{io_range.offset, expected_bytes};
      if (chunks.empty()) {
        observer->on_slice_progress(slice_index, *slice, logical_range, {}, true);
      } else if (published_chunks < chunks.count) {
        auto const remaining =
          make_chunk_range(chunks.begin + published_chunks, chunks.begin + chunks.count);
        published_chunks = chunks.count;
        observer->on_slice_progress(slice_index, *slice, logical_range, remaining, true);
      }
    }
    auto* const coord = coordinator;
    coordinator       = nullptr;
    // Touch nothing on `coord`, `slice`, `observer`, or `file` after settling the credit.
    coord->on_complete();
  }

  /// Settle this operation's credit after the caller has already emitted any ready notifications.
  void settle_success_no_notify() noexcept
  {
    if (_terminal) return;
    _terminal         = true;
    auto* const coord = coordinator;
    coordinator       = nullptr;
    // Touch nothing on `coord`, `slice`, `observer`, or `file` after settling the credit.
    coord->on_complete();
  }

  void finish_error(ErrorType const& error, bool fatal = false) noexcept
  {
    if (_terminal) return;
    coordinator->record_error(error, fatal);
    finish_recorded_error();
  }

  void finish_recorded_error() noexcept
  {
    if (_terminal) return;
    _terminal = true;
    if (observer != nullptr && slice != nullptr) {
      observer->on_slice_progress(slice_index, *slice, io_range, chunks, false);
    }
    auto* const coord = coordinator;
    coordinator       = nullptr;
    coord->on_complete();
  }

 private:
  bool _terminal{false};
};

/// Result of planning the next physical operation from a `RequestNode`'s cursor.
struct PlanStep {
  std::size_t bytes{0};
  bool finished_slice{false};
};

[[nodiscard]] constexpr bool direct_io_available(bool enabled, int fd) noexcept
{
  return enabled && fd >= 0;
}

[[nodiscard]] constexpr bool is_direct_io_runtime_error(int errc) noexcept
{
  return errc == EINVAL || errc == EOPNOTSUPP;
}

[[nodiscard]] inline bool is_direct_io_compatible(ByteRange io_range,
                                                  std::span<iovec const> iovecs,
                                                  DirectIoAlignment const& alignment) noexcept
{
  if (!alignment.supported || alignment.offset_align == 0 || alignment.mem_align == 0) {
    return false;
  }
  auto const offset_align = std::size_t{alignment.offset_align};
  auto const mem_align    = std::size_t{alignment.mem_align};
  if (io_range.offset % offset_align != 0 || io_range.size % offset_align != 0) return false;
  if (iovecs.empty()) return false;
  std::size_t total = 0;
  for (auto const& iov : iovecs) {
    if (iov.iov_base == nullptr || iov.iov_len == 0 || iov.iov_len % offset_align != 0 ||
        reinterpret_cast<std::uintptr_t>(iov.iov_base) % mem_align != 0) {
      return false;
    }
    total += iov.iov_len;
  }
  return total == io_range.size;
}

/// Rebuild @p output skipping the first @p skip bytes of @p source.
template <class Output>
void fill_remaining_iovecs(std::span<iovec const> source, std::size_t skip, Output& output)
{
  output.clear();
  std::size_t first = 0;
  while (first < source.size() && skip >= source[first].iov_len) {
    skip -= source[first].iov_len;
    ++first;
  }
  auto const needed = source.size() - first;
  if constexpr (requires { Output::spill_capacity; }) {
    if (needed > output.capacity()) { output.reserve(std::max(needed, Output::spill_capacity)); }
  } else {
    output.reserve(needed);
  }
  for (std::size_t i = first; i < source.size(); ++i) {
    auto const& iov = source[i];
    output.push_back(iovec{static_cast<std::uint8_t*>(iov.iov_base) + skip, iov.iov_len - skip});
    skip = 0;
  }
}

/// Cap single-buffer read SQE length to 1 GiB (SQE len is 32-bit); remainder resumes on short read.
[[nodiscard]] constexpr unsigned read_sqe_length(std::size_t bytes) noexcept
{
  return static_cast<unsigned>(std::min(bytes, max_read_sqe_bytes));
}

/// Return `lhs + rhs`, saturating at `SIZE_MAX` on overflow.
[[nodiscard]] constexpr std::size_t saturating_add(std::size_t lhs, std::size_t rhs) noexcept
{
  return rhs > std::numeric_limits<std::size_t>::max() - lhs
           ? std::numeric_limits<std::size_t>::max()
           : lhs + rhs;
}

/// Round @p value down to a multiple of @p alignment (`alignment <= 1` leaves it unchanged).
[[nodiscard]] constexpr std::size_t align_down(std::size_t value, std::size_t alignment) noexcept
{
  return alignment <= 1 ? value : value - value % alignment;
}

/// Round @p value up to a multiple of @p alignment (`alignment <= 1` unchanged), saturating at
/// `SIZE_MAX`.
[[nodiscard]] constexpr std::size_t align_up(std::size_t value, std::size_t alignment) noexcept
{
  if (alignment <= 1) { return value; }
  auto const remainder = value % alignment;
  return remainder == 0 ? value : saturating_add(value, alignment - remainder);
}

/// Pick the staged operation size from queued backlog bytes and currently free staging slots.
[[nodiscard]] inline std::size_t dynamic_io_target(std::size_t backlog_bytes,
                                                   std::size_t free_slots,
                                                   std::size_t block_bytes) noexcept
{
  if (block_bytes == 0 || free_slots == 0) { return 0; }

  auto const desired = std::clamp(backlog_bytes, min_dynamic_io_size, max_dynamic_io_size);
  auto const desired_blocks =
    std::max<std::size_t>(1, desired / block_bytes + (desired % block_bytes != 0 ? 1U : 0U));
  auto const max_blocks = std::max<std::size_t>(1, max_dynamic_io_size / block_bytes);
  auto const blocks     = std::min({desired_blocks, free_slots, max_blocks});
  return std::min(blocks * block_bytes, max_dynamic_io_size);
}

/// Expand @p logical outward to @p alignment boundaries, capped at `align_up(file_size, alignment)`
/// and `INT64_MAX`. Invalid ranges (empty or `offset >= INT64_MAX`) return `{0, 0}`.
[[nodiscard]] ByteRange align_to_physical(ByteRange logical,
                                          std::size_t file_size,
                                          std::size_t alignment = io_block_size) noexcept;

/// Plan the next physical read from @p node's cursor directly into @p out and advance @p node.
[[nodiscard]] PlanStep plan_next_op_into(RequestNode& node,
                                         IoUringOp& out,
                                         bool use_direct_io,
                                         std::size_t backlog_bytes);

}  // namespace kvikio::experimental::detail
