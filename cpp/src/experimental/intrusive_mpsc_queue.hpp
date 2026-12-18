/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace kvikio::experimental::detail {

/**
 * @brief Lock-free intrusive MPSC queue with an atomic closed tag.
 *
 * `Node` must expose a `Node* next` field and satisfy `alignof(Node) >= 2` so bit 0 of every valid
 * pointer is clear and `closed_tag` (`1`) never collides with a real pointer or triggers cross-DSO
 * static-address splitting.
 *
 * Wakeup policy (futex, eventfd, etc.) is external. Successful `try_push()` and `close()` use
 * `std::memory_order_seq_cst` on `_head` so callers can pair them with a `seq_cst` sleeping flag
 * (Dekker handshake) without lost wakeups.
 */
template <class Node>
class IntrusiveMpscQueue {
  static_assert(alignof(Node) >= 2, "Node alignment must leave bit 0 clear for closed_tag");

 public:
  enum class State : std::uint8_t { EMPTY, NON_EMPTY, CLOSED };

  static constexpr std::uintptr_t empty_tag  = 0;
  static constexpr std::uintptr_t closed_tag = 1;

  /// Transition from closed to open; caller serializes lifecycle transitions.
  void open() noexcept { _head.store(empty_tag, std::memory_order_release); }

  [[nodiscard]] bool is_open() const noexcept
  {
    return _head.load(std::memory_order_acquire) != closed_tag;
  }

  /// Seq-cst state probe for pairing with an external sleeping flag.
  [[nodiscard]] State peek_state_seq_cst() const noexcept
  {
    auto const raw = _head.load(std::memory_order_seq_cst);
    if (raw == empty_tag) return State::EMPTY;
    if (raw == closed_tag) return State::CLOSED;
    return State::NON_EMPTY;
  }

  /// Lock-free MPSC push (`seq_cst` on success). Requires @p node->next to be initialized; returns
  /// false when closed, leaving @p node untouched.
  [[nodiscard]] bool try_push(Node* node) noexcept
  {
    assert(node != nullptr);
    auto head = _head.load(std::memory_order_relaxed);
    if (head == closed_tag) return false;
    Node* const saved_next = node->next;
    _count.fetch_add(1, std::memory_order_relaxed);
    auto const node_raw = reinterpret_cast<std::uintptr_t>(node);
    assert((node_raw & std::uintptr_t{1}) == 0);
    for (;;) {
      if (head == closed_tag) {
        node->next = saved_next;
        _count.fetch_sub(1, std::memory_order_relaxed);
        return false;
      }
      node->next = head == empty_tag ? nullptr : reinterpret_cast<Node*>(head);
      if (_head.compare_exchange_weak(
            head, node_raw, std::memory_order_seq_cst, std::memory_order_relaxed)) {
        return true;
      }
    }
  }

  /// Single-consumer O(1) batch steal, reversed into FIFO order. Never overwrites `closed_tag`.
  [[nodiscard]] Node* drain_fifo() noexcept
  {
    auto head = _head.load(std::memory_order_relaxed);
    if (head == empty_tag || head == closed_tag) return nullptr;
    // CAS rather than unconditional exchange so a concurrent `close()` cannot be overwritten.
    while (head != empty_tag && head != closed_tag &&
           !_head.compare_exchange_weak(
             head, empty_tag, std::memory_order_acquire, std::memory_order_relaxed)) {}
    if (head == empty_tag || head == closed_tag) return nullptr;
    return reverse_and_account(reinterpret_cast<Node*>(head));
  }

  /// Atomically close (`seq_cst`) and return any stranded nodes in FIFO order. Idempotent.
  [[nodiscard]] Node* close() noexcept
  {
    auto const prev = _head.exchange(closed_tag, std::memory_order_seq_cst);
    if (prev == empty_tag || prev == closed_tag) return nullptr;
    return reverse_and_account(reinterpret_cast<Node*>(prev));
  }

  [[nodiscard]] std::size_t size_approx() const noexcept
  {
    return _count.load(std::memory_order_relaxed);
  }

 private:
  [[nodiscard]] Node* reverse_and_account(Node* head) noexcept
  {
    Node* fifo        = nullptr;
    std::size_t count = 0;
    while (head != nullptr) {
      Node* const next = head->next;
      head->next       = fifo;
      fifo             = head;
      head             = next;
      ++count;
    }
    _count.fetch_sub(count, std::memory_order_relaxed);
    return fifo;
  }

  std::atomic<std::uintptr_t> _head{closed_tag};
  std::atomic<std::size_t> _count{0};
};

}  // namespace kvikio::experimental::detail
