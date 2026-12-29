/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

namespace kvikio::experimental::detail {

/// Non-atomic per-`(request, slice_index)` `DEVICE` H2D completion entry on a single worker.
struct SliceDeviceState {
  std::size_t slice_index{0};
  std::size_t settled_bytes{0};
  bool suppressed{false};
};

struct SliceDevicePoolNode {
  SliceDeviceState state{};
  SliceDevicePoolNode* next{nullptr};
};

/// Single-threaded, pre-allocated free-list pool of overflow `SliceDevicePoolNode`s per worker.
class SliceDeviceStatePool {
 public:
  explicit SliceDeviceStatePool(std::size_t capacity) : _storage(capacity)
  {
    for (std::size_t i = capacity; i > 0; --i) {
      auto& node = _storage[i - 1];
      node.next  = _free_head;
      _free_head = &node;
    }
    _free_count = capacity;
  }

  SliceDeviceStatePool(SliceDeviceStatePool const&)            = delete;
  SliceDeviceStatePool& operator=(SliceDeviceStatePool const&) = delete;

  [[nodiscard]] SliceDevicePoolNode* acquire() noexcept
  {
    if (_free_head == nullptr) { return nullptr; }
    auto* const node = _free_head;
    _free_head       = node->next;
    node->next       = nullptr;
    node->state      = SliceDeviceState{};
    --_free_count;
    return node;
  }

  void release(SliceDevicePoolNode* node) noexcept
  {
    assert(node != nullptr);
    node->state = SliceDeviceState{};
    node->next  = _free_head;
    _free_head  = node;
    ++_free_count;
  }

  [[nodiscard]] std::size_t capacity() const noexcept { return _storage.size(); }
  [[nodiscard]] std::size_t free_count() const noexcept { return _free_count; }

 private:
  std::vector<SliceDevicePoolNode> _storage;
  SliceDevicePoolNode* _free_head{nullptr};
  std::size_t _free_count{0};
};

/// Non-atomic per-`RequestNode` tracker isolating `DEVICE` completion across concurrently
/// in-flight slices of the same node. Holds 1 inline slice slot (32 B total) so a parked node
/// consumes zero overflow pool entries and performs zero hot-path heap allocations.
class SliceDeviceTracker {
 public:
  SliceDeviceTracker() noexcept = default;
  ~SliceDeviceTracker() noexcept
  {
    assert(_overflow_head == nullptr &&
           "overflow SliceDeviceState nodes must be returned to their worker pool before teardown");
  }

  SliceDeviceTracker(SliceDeviceTracker const&)            = delete;
  SliceDeviceTracker& operator=(SliceDeviceTracker const&) = delete;

  void reset() noexcept
  {
    assert(_overflow_head == nullptr);
    clear_inline();
  }

  [[nodiscard]] bool record_device_bytes_copied(std::size_t slice_index,
                                                std::size_t expected_bytes,
                                                std::size_t copied_bytes,
                                                SliceDeviceStatePool* pool = nullptr) noexcept
  {
    if (expected_bytes == 0 || copied_bytes == 0) { return false; }

    if (_inline_in_use && _inline_slice_index == slice_index) {
      advance_settled(_inline_settled_bytes, expected_bytes, copied_bytes);
      bool const done   = _inline_settled_bytes >= expected_bytes;
      bool const notify = done && !_inline_suppressed;
      if (done) { release_inline(pool); }
      return notify;
    }

    if (auto* const entry = find_overflow(slice_index)) {
      advance_settled(entry->settled_bytes, expected_bytes, copied_bytes);
      bool const done   = entry->settled_bytes >= expected_bytes;
      bool const notify = done && !entry->suppressed;
      if (done) { release_overflow(slice_index, pool); }
      return notify;
    }

    if (copied_bytes >= expected_bytes) {
      assert(copied_bytes == expected_bytes);
      return true;
    }

    if (!_inline_in_use) {
      bind_inline(slice_index, copied_bytes, /*suppressed=*/false);
      return false;
    }

    auto* const entry = allocate_overflow(slice_index, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return false;
    }
    entry->settled_bytes = copied_bytes;
    return false;
  }

  void suppress_device_slice(std::size_t slice_index,
                             std::size_t expected_bytes = 0,
                             std::size_t failed_bytes   = 0,
                             SliceDeviceStatePool* pool = nullptr) noexcept
  {
    if (_inline_in_use && _inline_slice_index == slice_index) {
      _inline_suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        advance_settled(_inline_settled_bytes, expected_bytes, failed_bytes);
        if (_inline_settled_bytes >= expected_bytes) { release_inline(pool); }
      }
      return;
    }

    if (auto* const entry = find_overflow(slice_index)) {
      entry->suppressed = true;
      if (expected_bytes != 0 && failed_bytes != 0) {
        advance_settled(entry->settled_bytes, expected_bytes, failed_bytes);
        if (entry->settled_bytes >= expected_bytes) { release_overflow(slice_index, pool); }
      }
      return;
    }

    if (expected_bytes != 0 && failed_bytes >= expected_bytes) { return; }

    auto const initial_settled =
      (expected_bytes != 0) ? std::min(failed_bytes, expected_bytes) : 0U;
    if (!_inline_in_use) {
      bind_inline(slice_index, initial_settled, /*suppressed=*/true);
      return;
    }

    auto* const entry = allocate_overflow(slice_index, pool);
    if (entry == nullptr) {
      assert(false && "SliceDeviceStatePool exhausted");
      return;
    }
    entry->suppressed    = true;
    entry->settled_bytes = initial_settled;
  }

  void release_all(SliceDeviceStatePool* pool = nullptr) noexcept
  {
    clear_inline();
    while (_overflow_head != nullptr) {
      auto* const node = _overflow_head;
      _overflow_head   = node->next;
      node->next       = nullptr;
      assert(pool != nullptr);
      if (pool != nullptr) { pool->release(node); }
    }
  }

  [[nodiscard]] std::size_t active_count() const noexcept
  {
    std::size_t count = _inline_in_use ? 1U : 0U;
    for (auto const* curr = _overflow_head; curr != nullptr; curr = curr->next) {
      ++count;
    }
    return count;
  }

 private:
  static void advance_settled(std::size_t& settled,
                              std::size_t expected_bytes,
                              std::size_t delta) noexcept
  {
    auto const rem = expected_bytes - std::min(expected_bytes, settled);
    settled += std::min(delta, rem);
  }

  void clear_inline() noexcept
  {
    _inline_slice_index   = 0;
    _inline_settled_bytes = 0;
    _inline_in_use        = false;
    _inline_suppressed    = false;
  }

  void bind_inline(std::size_t slice_index, std::size_t settled_bytes, bool suppressed) noexcept
  {
    _inline_slice_index   = slice_index;
    _inline_settled_bytes = settled_bytes;
    _inline_in_use        = true;
    _inline_suppressed    = suppressed;
  }

  void release_inline(SliceDeviceStatePool* pool) noexcept
  {
    if (_overflow_head == nullptr) {
      clear_inline();
      return;
    }
    auto* const node = _overflow_head;
    _overflow_head   = node->next;
    node->next       = nullptr;
    bind_inline(node->state.slice_index, node->state.settled_bytes, node->state.suppressed);
    assert(pool != nullptr);
    if (pool != nullptr) { pool->release(node); }
  }

  [[nodiscard]] SliceDeviceState* find_overflow(std::size_t slice_index) noexcept
  {
    for (auto* curr = _overflow_head; curr != nullptr; curr = curr->next) {
      if (curr->state.slice_index == slice_index) { return &curr->state; }
    }
    return nullptr;
  }

  [[nodiscard]] SliceDeviceState* allocate_overflow(std::size_t slice_index,
                                                    SliceDeviceStatePool* pool) noexcept
  {
    if (pool == nullptr) { return nullptr; }
    auto* const node = pool->acquire();
    if (node == nullptr) { return nullptr; }
    node->state.slice_index = slice_index;
    node->next              = _overflow_head;
    _overflow_head          = node;
    return &node->state;
  }

  void release_overflow(std::size_t slice_index, SliceDeviceStatePool* pool) noexcept
  {
    SliceDevicePoolNode* prev = nullptr;
    for (auto* curr = _overflow_head; curr != nullptr; prev = curr, curr = curr->next) {
      if (curr->state.slice_index == slice_index) {
        if (prev != nullptr) {
          prev->next = curr->next;
        } else {
          _overflow_head = curr->next;
        }
        curr->next = nullptr;
        assert(pool != nullptr);
        if (pool != nullptr) { pool->release(curr); }
        return;
      }
    }
  }

  std::size_t _inline_slice_index{0};
  std::size_t _inline_settled_bytes{0};
  SliceDevicePoolNode* _overflow_head{nullptr};
  bool _inline_in_use{false};
  bool _inline_suppressed{false};
};

static_assert(sizeof(SliceDeviceTracker) <= 32,
              "SliceDeviceTracker must stay compact to preserve ReadOp 480 B SBO budget");

}  // namespace kvikio::experimental::detail
