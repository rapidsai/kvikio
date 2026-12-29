/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

#include <kvikio/experimental/io_types.hpp>

#include "experimental/request.hpp"

namespace kvikio::experimental::detail {

class ObjectImpl;

/// Notified once by each transport worker thread right before exit.
class WorkerExitListener {
 public:
  virtual void worker_exited() noexcept = 0;

 protected:
  WorkerExitListener()  = default;
  ~WorkerExitListener() = default;
};

/// Lock-free admission gate shared between a context's close state and lazy requests.
/// Prevents `close()` and `~IoContext()` from completing or destroying the transport while any
/// thread is between checking admission and finishing `Transport::submit()`.
class SubmitGate {
 public:
  static constexpr std::uint64_t closed_bit = std::uint64_t{1} << 63;

  [[nodiscard]] bool is_closed() const noexcept
  {
    return (_state.load(std::memory_order_acquire) & closed_bit) != 0;
  }

  /// Atomically enter submission if open; returns false once closed.
  [[nodiscard]] bool try_enter_submit() noexcept
  {
    auto current = _state.load(std::memory_order_acquire);
    while ((current & closed_bit) == 0) {
      if (_state.compare_exchange_weak(
            current, current + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        return true;
      }
    }
    return false;
  }

  /// Leave submission; invokes `on_submitters_drained()` when the last submitter exits a closed
  /// gate.
  void leave_submit() noexcept
  {
    auto const prev = _state.fetch_sub(1, std::memory_order_acq_rel);
    if (prev == (closed_bit | std::uint64_t{1})) { on_submitters_drained(); }
  }

  /// Close admission for future `try_enter_submit()` calls; returns true if no submitters were
  /// active at the instant the gate closed.
  [[nodiscard]] bool close_gate() noexcept
  {
    return (_state.fetch_or(closed_bit, std::memory_order_acq_rel) & ~closed_bit) == 0;
  }

#ifndef NDEBUG
  /// Debug-only tracker detecting `~IoContext()` called inside an inline submitting-thread
  /// callback.
  [[nodiscard]] static SubmitGate const*& current_thread_gate() noexcept
  {
    thread_local SubmitGate const* active{nullptr};
    return active;
  }
#endif

 protected:
  SubmitGate()  = default;
  ~SubmitGate() = default;
  virtual void on_submitters_drained() noexcept {}

 private:
  std::atomic<std::uint64_t> _state{0};
};

/// Transport owned by a context (threads, rings, queues).
class Transport {
 public:
  virtual ~Transport() = default;

  [[nodiscard]] virtual bool accepts(ObjectImpl const& object) const noexcept = 0;

  /// Maximum contiguous bytes a single physical read op may cover before splitting across multiple
  /// `SliceObserver::on_slice_progress()` calls.
  [[nodiscard]] virtual std::size_t max_contiguous_read_op_bytes() const noexcept
  {
    return detail::max_contiguous_read_op_bytes;
  }

  [[nodiscard]] virtual std::shared_ptr<ObjectImpl const> open(std::string_view path,
                                                               OpenOptions const& options) = 0;

  /// Enqueue validated host slices (`non_empty_slices >= 1`) using @p inline_nodes. Must set
  /// `owner.set_initial_tasks(n)` before enqueueing `n` nodes and never allocate on io_uring.
  virtual void submit(RequestCore& owner,
                      ObjectImpl const& object,
                      SliceObserver* observer,
                      std::span<ReadSlice const> slices,
                      std::size_t total_bytes,
                      std::size_t non_empty_slices,
                      IoPriority priority,
                      std::span<RequestNode> inline_nodes) = 0;

  /// Wake sleeping worker threads (e.g. so a cancelled queued request is swept promptly).
  virtual void wake() noexcept {}

  /// Stop accepting work, cancel unstarted slices, and let in-flight I/O drain without blocking.
  virtual void request_stop() noexcept = 0;

  /// Wait for all worker threads to exit (must not be called from a worker thread).
  virtual void join() noexcept = 0;

  [[nodiscard]] virtual bool on_worker_thread() const noexcept = 0;

 protected:
  Transport() = default;
};

[[nodiscard]] std::unique_ptr<Transport> make_io_uring_transport(IoUringOptions const& options,
                                                                 WorkerExitListener* on_exit);

}  // namespace kvikio::experimental::detail
