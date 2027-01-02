/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "experimental/request.hpp"

namespace kvikio::experimental::detail {

class ObjectImpl;

/// Thread-local flag set on every local and HTTP reactor worker thread so blocking control-plane
/// calls (such as network `open()`, `list_objects*()`, or `resolve_footer_objects()`) can reject
/// re-entry synchronously with `std::logic_error` across any `IoContext`.
[[nodiscard]] bool& current_thread_in_reactor_worker() noexcept;

/// RAII guard marking the active thread as a KvikIO reactor worker for its lifetime.
struct ScopedReactorWorkerMarker {
  bool previous{false};

  ScopedReactorWorkerMarker() noexcept
    : previous{std::exchange(current_thread_in_reactor_worker(), true)}
  {
  }

  ~ScopedReactorWorkerMarker() noexcept { current_thread_in_reactor_worker() = previous; }

  ScopedReactorWorkerMarker(ScopedReactorWorkerMarker const&)            = delete;
  ScopedReactorWorkerMarker& operator=(ScopedReactorWorkerMarker const&) = delete;
};

/// Thread-local flag set while executing `IoContext::resolve_footer_objects()`'s `on_result`
/// callback so any nested or cross-context `resolve_footer_objects()` call on the same thread is
/// rejected synchronously with `std::logic_error` before acquiring any FIFO mutex or ticket.
[[nodiscard]] bool& current_thread_in_footer_resolve_callback() noexcept;

/// RAII guard marking the active thread as executing a `resolve_footer_objects()` callback.
struct ScopedFooterResolveCallbackGuard {
  bool previous{false};

  ScopedFooterResolveCallbackGuard() noexcept
    : previous{std::exchange(current_thread_in_footer_resolve_callback(), true)}
  {
  }

  ~ScopedFooterResolveCallbackGuard() noexcept
  {
    current_thread_in_footer_resolve_callback() = previous;
  }

  ScopedFooterResolveCallbackGuard(ScopedFooterResolveCallbackGuard const&)            = delete;
  ScopedFooterResolveCallbackGuard& operator=(ScopedFooterResolveCallbackGuard const&) = delete;
};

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

  /// Total pinned host staging bytes currently held by this transport (0 for host-only).
  [[nodiscard]] virtual std::size_t host_staging_bytes() const noexcept { return 0; }

  /// Whether this transport has any read reactors configured to serve read requests.
  [[nodiscard]] virtual bool supports_reads() const noexcept { return true; }

  /// Whether this transport can serve device reads (overall when `device_id < 0`, or for
  /// `device_id` when known at call time).
  [[nodiscard]] virtual bool supports_device_reads(int device_id = -1) const noexcept
  {
    (void)device_id;
    return host_staging_bytes() != 0;
  }

  /// Maximum contiguous bytes a single physical read op may cover before splitting across multiple
  /// `SliceObserver::on_slice_progress()` calls.
  [[nodiscard]] virtual std::size_t max_contiguous_read_op_bytes() const noexcept
  {
    return detail::max_contiguous_read_op_bytes;
  }

  /// Validate `ReadOptions::direct_io` for this transport. Local transports reject non-`AUTO`
  /// overrides with `NotImplementedError`; HTTP transports ignore `AUTO`/`BUFFERED`/`PREFER` and
  /// reject `REQUIRE` with `std::system_error(ENOTSUP)`. Unknown enum values throw
  /// `std::invalid_argument`.
  virtual void validate_read_direct_io(DirectIoPolicy policy) const
  {
    switch (policy) {
      case DirectIoPolicy::AUTO: break;
      case DirectIoPolicy::BUFFERED:
      case DirectIoPolicy::PREFER:
      case DirectIoPolicy::REQUIRE:
        throw NotImplementedError(
          "kvikio: per-request DirectIoPolicy overrides on read() are not implemented yet");
      default: throw std::invalid_argument("kvikio: unknown DirectIoPolicy value");
    }
  }

  [[nodiscard]] virtual std::shared_ptr<ObjectImpl const> open(std::string_view path,
                                                               OpenOptions const& options) = 0;

  /// Enqueue validated slices (`non_empty_slices >= 1`) using @p inline_nodes. Must set
  /// `owner.set_initial_tasks(n)` before enqueueing `n` nodes and never allocate on io_uring.
  virtual void submit(RequestCore& owner,
                      ObjectImpl const& object,
                      SliceObserver* observer,
                      std::span<ReadSlice const> slices,
                      std::size_t total_bytes,
                      std::size_t non_empty_slices,
                      IoPriority priority,
                      std::span<RequestNode> inline_nodes,
                      int device_id          = -1,
                      CUstream stream        = nullptr,
                      bool has_device_target = false) = 0;

  /// Wake sleeping worker threads (e.g. so a cancelled queued request is swept promptly).
  virtual void wake() noexcept {}

  /// Best-effort non-blocking nudge asking idle dynamic staging partitions to reclaim immediately.
  virtual void reclaim_idle_staging() noexcept {}

  /// True while an explicit `reclaim_idle_staging()` request has not yet been processed by workers.
  [[nodiscard]] virtual bool has_pending_staging_reclaim() const noexcept { return false; }

  /// Stop accepting work, cancel unstarted slices, and let in-flight I/O drain without blocking.
  virtual void request_stop() noexcept = 0;

  /// Wait for all worker threads to exit (must not be called from a worker thread).
  virtual void join() noexcept = 0;

  [[nodiscard]] virtual bool on_worker_thread() const noexcept = 0;

 protected:
  Transport() = default;
};

[[nodiscard]] std::unique_ptr<Transport> make_io_uring_transport(IoContextOptions const& options,
                                                                 CudaFaultCallback on_cuda_fault,
                                                                 WorkerExitListener* on_exit);

}  // namespace kvikio::experimental::detail
