/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <mutex>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "experimental/intrusive_mpsc_queue.hpp"
#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

class DynamicStagingPartition;

/// Matches the reactor's default in-flight slot cap (64).
inline constexpr std::size_t max_slices_per_pass = 64;

/// O(1), zero-allocation tracker for uncounted LOW-priority preemption marks.
/// Reuses `RequestNode::quantum_ops_used` (unused by FIFO LOW nodes) as a per-node epoch tag so
/// any number of concurrent non-grant LOW bypass nodes are tracked accurately with `uint32_t`
/// wrap-around protection.
class LowPreemptTracker {
 public:
  explicit LowPreemptTracker(std::uint32_t initial_epoch = 1) noexcept
    : _epoch{initial_epoch == 0 ? 1U : initial_epoch}
  {
  }

  [[nodiscard]] std::uint32_t epoch() const noexcept { return _epoch; }
  [[nodiscard]] std::size_t count() const noexcept { return _count; }

  [[nodiscard]] bool is_marked(RequestNode const& node) const noexcept
  {
    return node.quantum_ops_used == _epoch;
  }

  void mark(RequestNode& node) noexcept
  {
    if (node.quantum_ops_used != _epoch) {
      node.quantum_ops_used = _epoch;
      ++_count;
    }
  }

  void clear_mark(RequestNode& node) noexcept
  {
    if (node.quantum_ops_used == _epoch) {
      node.quantum_ops_used = 0;
      assert(_count > 0);
      --_count;
    }
  }

  void on_consumed_marked() noexcept
  {
    assert(_count > 0);
    --_count;
  }

  /// Consume all live preemption marks when a HIGH node makes progress. Returns true iff at least
  /// one LOW node had uncounted non-grant progress since the previous preemption.
  [[nodiscard]] bool on_high_progress(RequestNode* local_low_head,
                                      RequestNode* deferred_low_head) noexcept
  {
    if (_count == 0) { return false; }
    _count = 0;
    ++_epoch;
    if (_epoch == 0) {
      _epoch                = 1;
      auto const clear_list = [](RequestNode* curr) noexcept {
        for (; curr != nullptr; curr = curr->next) {
          curr->quantum_ops_used = 0;
        }
      };
      clear_list(local_low_head);
      clear_list(deferred_low_head);
    }
    return true;
  }

  void reset_empty() noexcept { _count = 0; }

 private:
  std::uint32_t _epoch{1};
  std::size_t _count{0};
};

struct ReactorConfig {
  bool use_direct_io{true};
  std::size_t slices_per_pass{4};
  std::size_t low_service_interval{4};
  /// Test-only byte cap per read syscall (0 = uncapped).
  std::size_t submission_cap{0};
  /// Test-only initial LOW preemption epoch (0 uses default 1).
  std::uint32_t initial_low_preempt_epoch{1};
  /// Target GPU ordinal (-1 for ungrouped or host-only reactors).
  int device_id{-1};
  /// Validated CPU IDs to pin the worker thread to on startup (empty = inherit).
  std::vector<int> cpus{};
  /// Disjoint pinned host staging blocks assigned to this reactor (empty = host-only or dynamic).
  std::span<void* const> staging_blocks{};
  /// Size of each staging block in bytes (0 when `staging_blocks` is empty).
  std::size_t staging_block_bytes{0};
  /// Optional dynamic staging partition (mutually exclusive with `staging_blocks`).
  DynamicStagingPartition* dynamic_staging{nullptr};
  CudaFaultCallback on_cuda_fault{};
};

/**
 * @brief Single-threaded local-file io_uring reactor.
 *
 * Owns one ring, one worker thread, and a lock-free intrusive MPSC intake queue drained into
 * worker-local priority lists. High-priority work preempts active low-priority requests at slice
 * boundaries. `low_service_interval` controls grants to the low-priority queue, with no bound
 * on an individual request waiting for staging. Uses `O_DIRECT` when alignment is satisfied.
 */
class IoUringReactor {
 public:
  explicit IoUringReactor(ReactorConfig config,
                          std::string_view name       = "io_uring_reactor",
                          WorkerExitListener* on_exit = nullptr);
  ~IoUringReactor();

  IoUringReactor(IoUringReactor const&)            = delete;
  IoUringReactor& operator=(IoUringReactor const&) = delete;

  [[nodiscard]] ReactorConfig const& config() const noexcept { return _config; }
  [[nodiscard]] std::string_view name() const noexcept { return _name; }

  /// Actionable message for an io_uring_queue_init failure with errno @p errc.
  [[nodiscard]] static std::string init_error_hint(int errc);

  /// Launch the worker and wait for ring setup; throws `std::system_error` on ring init failure.
  /// Idempotent while running; one-shot lifecycle (throws `std::logic_error` after `shutdown()`).
  void start();

  /// Stop accepting work and ask the worker to drain and exit (non-blocking).
  void request_stop() noexcept;

  /// `request_stop()` and join the worker (must not be called on the worker thread).
  /// Callers must ensure all concurrent `enqueue()` calls have returned before destroying this
  /// reactor.
  void shutdown() noexcept;

  /// Enqueue @p request (owning 1 credit on `request->owner`); lock-free on the hot path and never
  /// throws. Rejects with `_rejection_error` or cancellation if closed. Callers must ensure all
  /// concurrent `enqueue()` calls return before destroying this reactor (`IoContext` enforces this
  /// via `SubmitGate`).
  void enqueue(RequestNode* request) noexcept;

  /// Wake the worker if it is currently sleeping in the ring wait (e.g. after a request stop).
  void wake() noexcept;

  /// Request immediate reclaim of idle dynamic staging blocks on this reactor (non-blocking).
  void request_idle_staging_reclaim() noexcept;

  /// Approximate bytes not yet expanded into physical operations.
  [[nodiscard]] std::size_t queued_bytes() const noexcept
  {
    return _queued_bytes.load(std::memory_order_relaxed);
  }

  /// Whether this reactor is currently accepting new work.
  [[nodiscard]] bool is_accepting() const noexcept { return _incoming.is_open(); }

  [[nodiscard]] bool on_worker_thread() const noexcept
  {
    return _worker_id.load(std::memory_order_relaxed) == std::this_thread::get_id();
  }

  /// Diagnostic counters published once per worker loop pass.
  struct Gauges {
    std::uint32_t max_inflight_ops{0};  ///< peak since previous take_gauges()
    std::size_t queued_requests{0};
    std::uint64_t requests_started{0};
    std::uint64_t bytes_submitted{0};
    std::uint64_t direct_ops_submitted{0};  ///< ops initially submitted with O_DIRECT
    std::uint64_t direct_fallbacks{0};      ///< direct ops that fell back to buffered I/O
    std::uint64_t preemptions{0};           ///< low-priority requests parked for high work
    std::uint64_t low_service_grants{0};    ///< low-tier turns granted ahead of high work
    std::size_t slice_device_pool_in_use{0};
    bool sleeping{false};  ///< worker has published its intent to wait
  };

  /// Snapshot gauges and reset the `max_inflight_ops` peak.
  [[nodiscard]] Gauges take_gauges() noexcept;

 private:
  class Worker;

  void worker_loop(std::stop_token const& stop_token, std::promise<void>& ready);
  void signal_wake_fd() noexcept;
  void notify_worker_for_work() noexcept;
  void notify_worker_if_sleeping() noexcept;
  void close_admission_locked(std::exception_ptr fatal_error) noexcept;
  void reject_closed(RequestNode* request) noexcept;
  void cancel_node_chain(RequestNode* head, ErrorType const& error) noexcept;

  ReactorConfig _config;
  std::string _name;
  WorkerExitListener* _on_exit{nullptr};
  /// slices_per_pass with 0 (no cap) mapped to SIZE_MAX.
  std::size_t _slices_per_pass{1};
  /// Ops a low request granted service expands before it can be parked again.
  std::size_t _low_service_quantum{1};
  /// Ops a front high-priority request expands before rotating to the back when another waits.
  std::size_t _rotation_quantum{8};

  // Hot enqueue/routing cache line: updated together on enqueue, read together on routing.
  alignas(64) IntrusiveMpscQueue<RequestNode> _incoming;
  std::atomic<std::size_t> _queued_bytes{0};

  // Worker-written sleeping state (0 = awake, 1 = sleeping with free slots, 2 = sleeping
  // saturated), paired with `_wake_fd` (`eventfd`) armed via `IORING_OP_POLL_ADD` on the ring.
  // Producers only load `_wake` (`seq_cst`), taking a read-only fast path while busy (0) and
  // skipping `eventfd` when saturated (2), while stop/cancel bumps `_stop_epoch` (Dekker-paired
  // with worker sleep) and wakes from both sleeping states (1 and 2). `_saturated_wake_epoch`
  // shares this cache line for `enqueue()` race follow-up wakeups so concurrent producers never
  // cascade `_stop_epoch` bumps or trigger redundant full cancel scans.
  alignas(64) std::atomic<std::uint32_t> _wake{0};
  std::atomic<std::uint64_t> _stop_epoch{0};
  std::atomic<std::uint64_t> _saturated_wake_epoch{0};

  // Worker-written diagnostic gauges and cold-path lifecycle state.
  alignas(64) std::atomic<std::uint32_t> _gauge_inflight{0};
  std::atomic<std::uint32_t> _gauge_max_inflight{0};
  std::atomic<std::size_t> _gauge_local_queued{0};
  std::atomic<std::uint64_t> _gauge_requests_started{0};
  std::atomic<std::uint64_t> _gauge_bytes_submitted{0};
  std::atomic<std::uint64_t> _gauge_direct_ops_submitted{0};
  std::atomic<std::uint64_t> _gauge_direct_fallbacks{0};
  std::atomic<std::uint64_t> _gauge_preemptions{0};
  std::atomic<std::uint64_t> _gauge_low_service_grants{0};
  std::atomic<std::size_t> _gauge_slice_device_pool_in_use{0};

  FileDescriptor _wake_fd;
  std::stop_source _stop_source{std::nostopstate};
  std::jthread _worker;
  /// Published by `worker_loop` on entry and cleared after `_on_exit->worker_exited()` returns so
  /// `on_worker_thread()` never races `_worker` assignment or `join()`.
  std::atomic<std::thread::id> _worker_id{};
  std::shared_future<void> _ready_future;  ///< guarded by `_lifecycle_mutex`
  mutable std::mutex _lifecycle_mutex;
  std::mutex _join_mutex;        ///< serializes `_worker.join()` without holding `_lifecycle_mutex`
  bool _started{false};          ///< guarded by `_lifecycle_mutex`
  bool _shutdown_called{false};  ///< guarded by `_lifecycle_mutex`; prevents restart after shutdown
  /// FIFO chain of requests intercepted when closing `_incoming`, cancelled outside the lock.
  RequestNode* _closed_drain{nullptr};
  /// Why the reactor stopped accepting work after its worker failed; null after a clean stop,
  /// which rejects with a cancellation. Guarded by `_lifecycle_mutex`.
  std::exception_ptr _rejection_error;
};

}  // namespace kvikio::experimental::detail
