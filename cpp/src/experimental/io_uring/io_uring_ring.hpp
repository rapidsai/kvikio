/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <liburing.h>
#include <sys/uio.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>

namespace kvikio::experimental::detail {

/// Test seam: fail ring setup with @p errc (0 restores real setup). Process-wide.
void set_ring_setup_failure_for_testing(int errc) noexcept;

/// RAII wrapper around one single-issuer `io_uring` instance owned by a reactor worker.
class IoUringRing {
 public:
  /// Actionable message for an io_uring setup failure with errno @p errc.
  [[nodiscard]] static std::string init_error_hint(
    int errc, std::string_view context = "io_uring reactor: io_uring_queue_init failed");

  explicit IoUringRing(unsigned depth);
  ~IoUringRing() noexcept;

  IoUringRing(IoUringRing const&)            = delete;
  IoUringRing& operator=(IoUringRing const&) = delete;
  IoUringRing(IoUringRing&&)                 = delete;
  IoUringRing& operator=(IoUringRing&&)      = delete;

  [[nodiscard]] io_uring_sqe* get_sqe() noexcept { return io_uring_get_sqe(&_ring); }

  [[nodiscard]] unsigned peek(std::span<io_uring_cqe*> cqes) noexcept
  {
    return io_uring_peek_batch_cqe(&_ring, cqes.data(), static_cast<unsigned>(cqes.size()));
  }

  [[nodiscard]] unsigned cq_ready() const noexcept { return io_uring_cq_ready(&_ring); }

  [[nodiscard]] bool defers_taskwork() const noexcept
  {
#ifdef IORING_SETUP_DEFER_TASKRUN
    return (_ring.flags & IORING_SETUP_DEFER_TASKRUN) != 0U;
#else
    return false;
#endif
  }

  /// True when the kernel has pending deferred taskwork or CQ overflow awaiting `GETEVENTS`.
  [[nodiscard]] bool has_pending_taskwork() const noexcept
  {
#if defined(IORING_SQ_TASKRUN)
    return (std::atomic_ref<unsigned>{*_ring.sq.kflags}.load(std::memory_order_relaxed) &
            (IORING_SQ_CQ_OVERFLOW | IORING_SQ_TASKRUN)) != 0U;
#else
    return io_uring_cq_has_overflow(&_ring);
#endif
  }

  void seen(io_uring_cqe* cqe) noexcept { io_uring_cqe_seen(&_ring, cqe); }

  /// Count each accepted prefix, stopping before any further submit on shutdown. Returns errno.
  [[nodiscard]] int submit(std::size_t expected,
                           std::size_t& inflight,
                           std::stop_token const& stop_token) noexcept;

  /// Best-effort zero-timeout cancellation of in-flight requests. Returns a non-negative count of
  /// canceled requests (`>= 0`) or negative `-errno` directly from `io_uring_register_sync_cancel`.
  [[nodiscard]] int cancel_all_sync() noexcept;

  /// Ensure a `POLLIN` poll SQE on @p wake_fd is armed (with @p wake_udata) and wait until at
  /// least one CQE is available. Returns 0 on completion/EINTR or errno.
  [[nodiscard]] int wait_cqe(int wake_fd, std::uint64_t wake_udata, bool& wake_armed) noexcept;

  /// Disarm an armed `POLL_ADD` on `wake_fd` (when `_inflight == 0`) by reaping any already-ready
  /// wake CQE or canceling @p wake_udata with @p cancel_udata and reaping both CQEs. Must be
  /// called BEFORE publishing sleep state so no subsequent wakeup can be lost. Returns 0 or errno.
  [[nodiscard]] int disarm_wake_poll(std::uint64_t wake_udata,
                                     std::uint64_t cancel_udata,
                                     bool& wake_armed) noexcept;

  /// Register fixed buffers with this ring; returns false cleanly without throwing on failure.
  [[nodiscard]] bool register_buffers(std::span<::iovec const> iovs) noexcept;

  /// Unregister previously registered fixed buffers (no-op if none registered).
  void unregister_buffers() noexcept;

  [[nodiscard]] bool has_registered_buffers() const noexcept { return _has_registered_buffers; }

  /// Ensure a `POLLIN` poll SQE on @p wake_fd is armed (with @p wake_udata) and wait up to
  /// @p timeout until at least one CQE is available. Returns 0 on completion/timeout/EINTR or
  /// positive errno on failure.
  [[nodiscard]] int wait_cqe_timeout(int wake_fd,
                                     std::uint64_t wake_udata,
                                     bool& wake_armed,
                                     std::chrono::nanoseconds timeout) noexcept;

  /// Wait for an accepted operation without submitting pending SQEs. Returns 0 or errno.
  [[nodiscard]] int wait_without_submit() noexcept;

  /// Enter with to_submit=0 to run DEFER_TASKRUN taskwork and flush CQ overflow.
  [[nodiscard]] int run_deferred_taskwork() noexcept;

  /// Perform one non-blocking `io_uring_enter` probe (retrying `EINTR`) before publishing
  /// readiness so a worker blocked from entering its ring fails during startup. Returns 0 or errno.
  [[nodiscard]] int probe_enter() noexcept;

 private:
  io_uring _ring{};
  bool _has_registered_buffers{false};
};

}  // namespace kvikio::experimental::detail
