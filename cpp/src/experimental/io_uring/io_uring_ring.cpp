/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <poll.h>

#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>

#include <kvikio/logger.hpp>

#include "experimental/io_uring/io_uring_ring.hpp"

namespace kvikio::experimental::detail {

namespace {

std::atomic<int> ring_setup_failure{0};

}  // namespace

void set_ring_setup_failure_for_testing(int errc) noexcept
{
  ring_setup_failure.store(errc, std::memory_order_relaxed);
}

std::string IoUringRing::init_error_hint(int errc, std::string_view context)
{
  std::string hint{context};
  switch (errc) {
    case EPERM:
    case EACCES:
      hint +=
        ". io_uring is likely blocked: a seccomp profile denies it (Docker >= 25's default "
        "profile and containerd's RuntimeDefault profile, which Kubernetes uses with "
        "seccompProfile RuntimeDefault, do) or the kernel.io_uring_disabled sysctl forbids it. "
        "Allow the io_uring_setup, io_uring_enter and io_uring_register syscalls in the "
        "container's seccomp profile (e.g. docker run --security-opt seccomp=<profile.json>), "
        "or set kernel.io_uring_disabled=0 on the host.";
      break;
    case ENOSYS:
      hint +=
        ". The kernel does not provide io_uring (pre-5.1 kernel, CONFIG_IO_URING disabled, or a "
        "sandbox such as gVisor), or a seccomp profile rejects it with ENOSYS. Run on a kernel "
        "with io_uring, or allow the io_uring_setup, io_uring_enter and io_uring_register "
        "syscalls in the seccomp profile.";
      break;
    case ENOMEM:
      hint +=
        ". The kernel could not allocate the ring. On kernels before 5.12 rings count against "
        "RLIMIT_MEMLOCK, so a low locked-memory limit is a common cause; raise it, e.g. ulimit "
        "-l unlimited or docker run --ulimit memlock=-1.";
      break;
    default: hint += "."; break;
  }
  return hint;
}

IoUringRing::IoUringRing(unsigned depth)
{
  if (auto const injected = ring_setup_failure.load(std::memory_order_relaxed); injected != 0) {
    throw std::system_error(injected, std::generic_category(), init_error_hint(injected));
  }
#if defined(IORING_SETUP_SINGLE_ISSUER) && defined(IORING_SETUP_COOP_TASKRUN) && \
  defined(IORING_SETUP_DEFER_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG) &&   \
  defined(IORING_SQ_TASKRUN)
  io_uring_params params{};
  params.flags = IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_COOP_TASKRUN |
                 IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
  if (auto const rc = io_uring_queue_init_params(depth, &_ring, &params); rc == 0) {
    // Best-effort ring fd registration avoids per-enter fd table lookups on kernels >= 5.18.
    (void)io_uring_register_ring_fd(&_ring);
    return;
  }
  _ring = {};
#endif

  auto const rc = io_uring_queue_init(depth, &_ring, 0);
  if (rc < 0) { throw std::system_error(-rc, std::generic_category(), init_error_hint(-rc)); }
  (void)io_uring_register_ring_fd(&_ring);
}

IoUringRing::~IoUringRing() noexcept
{
  unregister_buffers();
  io_uring_queue_exit(&_ring);
}

bool IoUringRing::register_buffers(std::span<::iovec const> iovs) noexcept
{
  if (iovs.empty() || iovs.size() > std::numeric_limits<unsigned>::max()) { return false; }
  if (_has_registered_buffers) { unregister_buffers(); }
  auto const rc =
    io_uring_register_buffers(&_ring, iovs.data(), static_cast<unsigned>(iovs.size()));
  if (rc < 0) {
    try {
      KVIKIO_LOG_DEBUG("kvikio: io_uring_register_buffers failed (errno=%d); falling back", -rc);
    } catch (...) {
    }
    return false;
  }
  _has_registered_buffers = true;
  return true;
}

void IoUringRing::unregister_buffers() noexcept
{
  if (!_has_registered_buffers) { return; }
  (void)io_uring_unregister_buffers(&_ring);
  _has_registered_buffers = false;
}

int IoUringRing::wait_cqe_timeout(int wake_fd,
                                  std::uint64_t wake_udata,
                                  bool& wake_armed,
                                  std::chrono::nanoseconds timeout) noexcept
{
  if (!wake_armed) {
    auto* sqe = io_uring_get_sqe(&_ring);
    if (sqe == nullptr) {
      assert(false && "io_uring SQ unexpectedly full when arming wake poll");
      return EBUSY;
    }
    io_uring_prep_poll_add(sqe, wake_fd, POLLIN);
    io_uring_sqe_set_data64(sqe, wake_udata);
    wake_armed = true;
  }
  auto const clamped_ns = timeout.count() > 0 ? timeout.count() : 0LL;
  __kernel_timespec ts{};
  ts.tv_sec             = static_cast<decltype(ts.tv_sec)>(clamped_ns / 1'000'000'000LL);
  ts.tv_nsec            = static_cast<decltype(ts.tv_nsec)>(clamped_ns % 1'000'000'000LL);
  auto flush_pending_sq = [this]() noexcept -> int {
    while (io_uring_sq_ready(&_ring) != 0) {
      // Ensure a newly armed wake SQE is submitted before returning so it cannot leak into a
      // subsequent read submission and skew `_inflight`.
      auto const flush_rc = io_uring_submit(&_ring);
      if (flush_rc == -EINTR) continue;
      if (flush_rc < 0) return -flush_rc;
      if (io_uring_sq_ready(&_ring) != 0) return EIO;
    }
    return 0;
  };
  io_uring_cqe* cqe = nullptr;
  auto const rc     = io_uring_submit_and_wait_timeout(&_ring, &cqe, 1, &ts, nullptr);
  if (rc >= 0 || rc == -ETIME || rc == -EINTR) { return flush_pending_sq(); }
  return -rc;
}

int IoUringRing::submit(std::size_t expected,
                        std::size_t& inflight,
                        std::stop_token const& stop_token) noexcept
{
  std::size_t submitted = 0;
  while (submitted < expected && !stop_token.stop_requested()) {
    auto const rc = io_uring_submit(&_ring);
    if (rc == -EINTR) continue;
    if (rc <= 0) return rc < 0 ? -rc : EIO;
    assert(static_cast<std::size_t>(rc) <= expected - submitted);
    submitted += static_cast<std::size_t>(rc);
    inflight += static_cast<std::size_t>(rc);
  }
  return 0;
}

int IoUringRing::cancel_all_sync() noexcept
{
  io_uring_sync_cancel_reg cancel{};
  cancel.fd    = -1;
  cancel.flags = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
  // A zero timeout lets the worker resume reaping CQEs even if cancellation cannot finish.
  return io_uring_register_sync_cancel(&_ring, &cancel);
}

int IoUringRing::disarm_wake_poll(std::uint64_t wake_udata,
                                  std::uint64_t cancel_udata,
                                  bool& wake_armed) noexcept
{
  if (!wake_armed) { return 0; }
  if (has_pending_taskwork()) {
    if (auto const err = run_deferred_taskwork(); err != 0) { return err; }
  }
  io_uring_cqe* cqe = nullptr;
  for (;;) {
    auto const rc = io_uring_peek_cqe(&_ring, &cqe);
    if (rc == -EAGAIN) { break; }
    if (rc == -EINTR || rc == -ETIME) { continue; }
    if (rc < 0) { return -rc; }
    auto const udata = io_uring_cqe_get_data64(cqe);
    io_uring_cqe_seen(&_ring, cqe);
    if (udata == wake_udata) {
      wake_armed = false;
      return 0;
    }
    assert(udata == LIBURING_UDATA_TIMEOUT);
  }

  auto* sqe = io_uring_get_sqe(&_ring);
  if (sqe == nullptr) { return EBUSY; }
  io_uring_prep_cancel64(sqe, wake_udata, 0);
  io_uring_sqe_set_data64(sqe, cancel_udata);

  for (;;) {
    auto const rc = io_uring_submit_and_wait(&_ring, 1);
    if (rc >= 0) {
      if (rc == 0 && io_uring_sq_ready(&_ring) != 0) return EIO;
      break;
    }
    if (rc == -EINTR) {
      if (io_uring_sq_ready(&_ring) != 0) continue;
      break;
    }
    return -rc;
  }

  bool seen_cancel = false;
  bool seen_wake   = false;
  while (!seen_cancel || !seen_wake) {
    auto const rc = io_uring_wait_cqe(&_ring, &cqe);
    // Older liburing may consume an internal timeout CQE and return -ETIME here.
    if (rc == -EINTR || rc == -ETIME) continue;
    if (rc < 0) return -rc;
    auto const udata  = io_uring_cqe_get_data64(cqe);
    auto const result = cqe->res;
    io_uring_cqe_seen(&_ring, cqe);
    if (udata == wake_udata) {
      seen_wake = true;
    } else if (udata == cancel_udata) {
      // A rejected cancel can leave the poll armed indefinitely. Producers still see an
      // awake worker and need not write the eventfd. Only completion races are safe to drain.
      if (result < 0 && result != -ENOENT && result != -EALREADY) { return -result; }
      seen_cancel = true;
    } else {
      assert(udata == LIBURING_UDATA_TIMEOUT);
    }
  }
  wake_armed = false;
  return 0;
}

int IoUringRing::wait_cqe(int wake_fd, std::uint64_t wake_udata, bool& wake_armed) noexcept
{
  if (!wake_armed) {
    auto* sqe = io_uring_get_sqe(&_ring);
    if (sqe == nullptr) {
      // Defensive: ring depth (2 * default_num_slots) always leaves SQEs free after submit, but
      // never enter an unbounded wait with `wake_armed == false`.
      assert(false && "io_uring SQ unexpectedly full when arming wake poll");
      return EBUSY;
    }
    io_uring_prep_poll_add(sqe, wake_fd, POLLIN);
    io_uring_sqe_set_data64(sqe, wake_udata);
    wake_armed = true;
  }
  for (;;) {
    auto const rc = io_uring_submit_and_wait(&_ring, 1);
    if (rc >= 0) return rc == 0 && io_uring_sq_ready(&_ring) != 0 ? EIO : 0;
    if (rc == -EINTR) {
      // Ensure a newly armed wake SQE is submitted before returning so it cannot leak into a
      // subsequent read submission and skew `_inflight`.
      if (io_uring_sq_ready(&_ring) != 0) continue;
      return 0;
    }
    return -rc;
  }
}

int IoUringRing::wait_without_submit() noexcept
{
  // Unlike a timed wait on older kernels, this never prepares or flushes a timeout SQE.
  io_uring_cqe* cqe = nullptr;
  auto const rc     = io_uring_wait_cqe(&_ring, &cqe);
  return rc < 0 && rc != -EINTR ? -rc : 0;
}

int IoUringRing::run_deferred_taskwork() noexcept
{
  auto const rc = io_uring_get_events(&_ring);
  return rc < 0 && rc != -EINTR ? -rc : 0;
}

int IoUringRing::probe_enter() noexcept
{
  for (;;) {
    auto const rc = io_uring_get_events(&_ring);
    if (rc >= 0) return 0;
    if (rc == -EINTR) continue;
    return -rc;
  }
}

}  // namespace kvikio::experimental::detail
