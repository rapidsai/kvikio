/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <kvikio/experimental/io_types.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"

namespace kvikio::experimental::detail {

class DynamicStagingDomain;

/// Intrusive free-list node stored ONLY inside an idle staging block (first `sizeof(void*)` bytes).
/// Blocks are at least 4 KiB and 4 KiB-aligned, and no kernel I/O, retry, or CUDA DMA may touch a
/// block once it enters the free list.
struct DynamicFreeNode {
  DynamicFreeNode* next{nullptr};
};
static_assert(sizeof(DynamicFreeNode) <= staging_block_alignment);

/// Outcome of attempting to acquire `out_blocks.size()` dynamic staging blocks on a worker thread.
enum class DynamicAllocOutcome : std::uint8_t {
  OK,         ///< `out_blocks` fully populated; caller owns the lease until `release_blocks()`
  PARK,       ///< local leases can cover the entire shortfall
  EXHAUSTED,  ///< insufficient local leases to cover upstream exhaustion
  FAILED,     ///< non-capacity failure (e.g. bad_alloc, validation error); `err_out` populated
};

/// White-box test hooks for deterministic interleaving tests (T3-8 / CE-3).
struct DynamicStagingTestHooks {
  void (*after_steal_detach)(std::size_t donor_index,
                             std::size_t stealer_index,
                             bool has_remainder) noexcept {nullptr};
  void (*on_reclaim_pause)(std::size_t partition_index,
                           std::uint64_t steal_state) noexcept {nullptr};
  void (*on_reclaim_complete)(std::size_t partition_index,
                              std::size_t blocks_returned) noexcept {nullptr};
};

/// Install or clear process-wide white-box test hooks for dynamic staging.
void set_dynamic_staging_test_hooks_for_testing(DynamicStagingTestHooks hooks) noexcept;

/// Retain the normal CUDA error priority when a dynamic refill fails before I/O.
[[nodiscard]] bool fatal_staging_error(std::exception_ptr const& error) noexcept;

/// Validate a `HostStagingDomainPlan` for @p spec and return its initial planned byte count.
[[nodiscard]] std::size_t validate_dynamic_domain_plan(HostStagingDomainSpec const& spec,
                                                       HostStagingDomainPlan const& plan);

/// Per-reactor lock-free cache, ABA-safe cross-partition stealer, FIFO head reservation, and
/// monotonic idle-reclaim state machine belonging to one `DynamicStagingDomain`.
class DynamicStagingPartition {
 public:
  using clock = std::chrono::steady_clock;

  static constexpr std::uint64_t k_steal_pause_bit   = std::uint64_t{1} << 63;
  static constexpr std::uint64_t k_steal_exit_bit    = std::uint64_t{1} << 62;
  static constexpr std::uint64_t k_steal_count_mask  = k_steal_exit_bit - 1U;
  static constexpr std::size_t k_return_batch_cap    = 128U;
  static constexpr auto k_reclaim_recheck_interval   = std::chrono::microseconds{250};
  static constexpr auto k_peer_wait_recheck_interval = std::chrono::microseconds{250};
  static constexpr auto k_peer_wait_max_duration     = std::chrono::milliseconds{1000};

  DynamicStagingPartition(DynamicStagingDomain& domain,
                          std::size_t partition_index,
                          std::size_t max_single_alloc_blocks);

  DynamicStagingPartition(DynamicStagingPartition const&)            = delete;
  DynamicStagingPartition& operator=(DynamicStagingPartition const&) = delete;

  /// Seed initial validated blocks before worker threads start.
  void push_initial_blocks(std::span<void* const> blocks) noexcept;

  /// Notify domain that the owning worker thread has entered its run loop; arms the first idle
  /// reclaim deadline if initial blocks were seeded.
  void on_worker_start(clock::time_point now) noexcept;

  /// Notify domain that the owning worker has drained all local I/O and DMA and is exiting.
  /// Stops new steals and drains the free list. If a peer is splitting a chain, the last
  /// active stealer adopts the remainder into its own cache without blocking either worker.
  void on_worker_exit() noexcept;

  /// Acquire `out_blocks.size()` blocks for the owning worker:
  ///   1. Worker-private `_reserved` (FIFO head reservation).
  ///   2. Own `_free_head` (lock-free `exchange(nullptr)` + splice remainder).
  ///   3. Same-domain peers (deficit-only single-try round-robin steal).
  ///   4. Synchronous batch borrow of net deficit from `HostStagingAllocator` + validation.
  ///
  /// `bind_cuda_ctx` is invoked ONLY on slow-path upstream borrows to ensure a CUDA context is
  /// current for `cuMemHostGetFlags` without retaining/releasing on hot cache/steal hits.
  [[nodiscard]] DynamicAllocOutcome try_allocate(std::span<void*> out_blocks,
                                                 std::exception_ptr& err_out,
                                                 CUresult (*bind_cuda_ctx)(void*) noexcept,
                                                 void* bind_ctx_arg) noexcept;

  /// Return previously leased blocks after kernel I/O, retries, and CUDA DMA have finished.
  /// Zero locks, zero heap allocations, zero upstream pool calls.
  void release_blocks(std::span<void* const> blocks) noexcept;

  /// Return a subset of blocks acquired via `try_allocate()` that were not needed before starting
  /// I/O (e.g. direct-I/O fallback padding blocks).
  void release_unused_blocks(std::span<void* const> blocks) noexcept { release_blocks(blocks); }

  /// Unbind the parked FIFO head when it is canceled or aborted. Leaves any already-reserved
  /// blocks privately available for the immediate next waiter; call `flush_unused_reservation()` if
  /// no staged waiter remains.
  void cancel_parked_head() noexcept;

  /// Push any unbound `_reserved` blocks back onto `_free_head` (no-op while a head is parked).
  void flush_unused_reservation() noexcept;

  /// Arm the idle-reclaim deadline when local staging demand drains (including after an allocation
  /// failure). Arms even if `_free_head` is currently null because a peer may still be splitting a
  /// detached chain. Does NOT push back an already-armed deadline (HOST/dual traffic never renews).
  void note_staging_idle(clock::time_point now) noexcept;

  /// Advance the idle-reclaim state machine from the owning worker thread at safe points.
  /// Fast O(1) inline skip without calling `clock::now()` when active or when no timer is armed.
  /// Returns true if a caller-supplied return_blocks callback ran on this worker.
  bool poll_idle_reclaim(bool has_local_staging_demand) noexcept;

  /// Request immediate reclaim of any idle blocks on this partition (bypassing idle and pressure
  /// grace periods). Lock-free, allocation-free, `noexcept`; safe to call concurrently with worker
  /// exit. Callers should wake the owning reactor immediately afterward.
  void request_immediate_reclaim() noexcept;

  /// True while an explicit `request_immediate_reclaim()` has not yet been handled by the worker.
  [[nodiscard]] bool reclaim_requested() const noexcept
  {
    return _reclaim_requested.load(std::memory_order_seq_cst);
  }

  /// True when an explicit `request_immediate_reclaim()` has not yet entered `_reclaim_pending`
  /// (worker-thread-only helper used to avoid busy-spinning during active-stealer backoff).
  [[nodiscard]] bool has_unhandled_reclaim_request() const noexcept
  {
    return !_reclaim_pending && _reclaim_requested.load(std::memory_order_seq_cst);
  }

  /// Whether either the idle-reclaim deadline, active-stealer recheck deadline, or an explicit
  /// reclaim request is pending.
  [[nodiscard]] bool has_pending_reclaim_timer() const noexcept
  {
    return _idle_since.has_value() || _reclaim_recheck_deadline.has_value() ||
           _reclaim_requested.load(std::memory_order_seq_cst);
  }

  /// Remaining duration until the next reclaim/recheck deadline (`std::nullopt` when none armed).
  /// May return `<= 0ns` when already due; callers should invoke `poll_idle_reclaim()` rather than
  /// passing a zero timeout to the kernel.
  [[nodiscard]] std::optional<std::chrono::nanoseconds> time_until_reclaim(
    clock::time_point now) const noexcept;

  /// Remaining duration until the next cross-partition peer-staging retry (`std::nullopt` when
  /// not peer-waiting). May return `<= 0ns` when due; callers must re-attempt allocation rather
  /// than passing a zero timeout to the kernel.
  [[nodiscard]] std::optional<std::chrono::nanoseconds> time_until_peer_wait_recheck(
    clock::time_point now) const noexcept;

  [[nodiscard]] bool is_peer_waiting() const noexcept
  {
    return _peer_wait_recheck_deadline.has_value();
  }
  [[nodiscard]] bool is_parked() const noexcept
  {
    return _reserved_target != 0U || _peer_wait_recheck_deadline.has_value();
  }
  [[nodiscard]] bool reserved_ready() const noexcept
  {
    if (_reserved_target != 0U) {
      return _reserved_count >= _reserved_target || _in_use_blocks == 0U;
    }
    return _peer_wait_recheck_deadline.has_value() && clock::now() >= *_peer_wait_recheck_deadline;
  }
  [[nodiscard]] bool is_parked_and_waiting() const noexcept
  {
    if (_reserved_target != 0U && _reserved_count < _reserved_target && _in_use_blocks > 0U) {
      return true;
    }
    return _peer_wait_recheck_deadline.has_value() && clock::now() < *_peer_wait_recheck_deadline;
  }
  [[nodiscard]] std::size_t in_use_blocks() const noexcept { return _in_use_blocks; }
  [[nodiscard]] std::size_t reserved_blocks() const noexcept { return _reserved_count; }
  [[nodiscard]] std::size_t reserved_target() const noexcept { return _reserved_target; }
  [[nodiscard]] std::size_t block_bytes() const noexcept;
  [[nodiscard]] std::size_t initial_blocks_per_reactor() const noexcept;
  [[nodiscard]] std::size_t partition_index() const noexcept { return _partition_index; }

  /// Lock-free deficit-only steal invoked by a sibling partition in the same domain.
  [[nodiscard]] std::size_t try_steal(std::span<void*> out_blocks,
                                      std::size_t stealer_index) noexcept;

  /// Unconditionally detach and return all remaining blocks to upstream.
  /// Precondition: no worker threads in `_domain` are running.
  void drain_all_stopped() noexcept;

  /// ABA-safe splice-prepend of a privately owned null-terminated chain onto `_free_head`.
  /// Public only for internal white-box unit tests.
  void push_chain(DynamicFreeNode* head, DynamicFreeNode* tail = nullptr) noexcept;

  /// ABA-safe atomic detach of the entire `_free_head` chain.
  /// Public only for internal white-box unit tests.
  [[nodiscard]] DynamicFreeNode* detach_all() noexcept;

 private:
  enum class ReclaimKind : std::uint8_t { IDLE, PRESSURE, TEARDOWN };

  void cancel_idle_reclaim() noexcept;
  void clear_peer_wait() noexcept;
  void push_span_to_free_head(std::span<void* const> blocks) noexcept;
  void push_span_to_reserved(std::span<void* const> blocks) noexcept;
  void return_chain_to_upstream(DynamicFreeNode* head, ReclaimKind kind) noexcept;
  [[nodiscard]] bool validate_new_blocks(std::span<void* const> blocks,
                                         std::exception_ptr& err_out,
                                         CUresult (*bind_cuda_ctx)(void*) noexcept,
                                         void* bind_ctx_arg) noexcept;

  DynamicStagingDomain& _domain;
  std::size_t _partition_index{0};

  alignas(64) std::atomic<DynamicFreeNode*> _free_head{nullptr};
  std::atomic<std::uint64_t> _steal_state{0};
  std::atomic<bool> _reclaim_requested{false};

  alignas(64) DynamicFreeNode* _reserved_head{nullptr};
  std::size_t _reserved_count{0};
  std::size_t _reserved_target{0};
  std::size_t _in_use_blocks{0};
  std::size_t _steal_cursor{0};
  bool _reclaim_pending{false};
  bool _reclaim_is_pressure{false};
  bool _needs_reclaim{false};
  bool _is_peer_wait_leader{false};
  std::optional<clock::time_point> _idle_since{};
  std::optional<clock::time_point> _last_active_pressure_trim{};
  std::optional<clock::time_point> _reclaim_recheck_deadline{};
  std::optional<clock::time_point> _peer_wait_started{};
  std::optional<clock::time_point> _peer_wait_recheck_deadline{};
  std::array<void*, k_return_batch_cap> _return_scratch{};
  std::vector<std::uintptr_t> _validate_scratch{};
};

/// Homogeneous reactor domain (one local ungrouped pool, one local `ReactorGroup`, or one HTTP
/// pool) sharing one `HostStagingAllocator` and compatible block format for cross-partition steals.
class DynamicStagingDomain {
 public:
  /// Create a dynamic staging domain for @p spec. Returns `nullptr` when `plan_domain(spec)`
  /// reports `enabled == false` (host-only domain, zero CUDA calls).
  [[nodiscard]] static std::unique_ptr<DynamicStagingDomain> create(
    std::shared_ptr<HostStagingAllocator> allocator,
    HostStagingDomainSpec spec,
    std::size_t max_single_alloc_blocks);

  ~DynamicStagingDomain() noexcept;

  DynamicStagingDomain(DynamicStagingDomain const&)            = delete;
  DynamicStagingDomain& operator=(DynamicStagingDomain const&) = delete;

  [[nodiscard]] HostStagingDomainSpec const& spec() const noexcept { return _spec; }
  [[nodiscard]] std::size_t block_bytes() const noexcept { return _block_bytes; }
  [[nodiscard]] std::size_t initial_blocks_per_reactor() const noexcept
  {
    return _initial_blocks_per_reactor;
  }
  [[nodiscard]] std::chrono::milliseconds idle_timeout() const noexcept { return _idle_timeout; }
  [[nodiscard]] std::chrono::milliseconds pressure_idle_timeout() const noexcept
  {
    return _pressure_idle_timeout;
  }
  [[nodiscard]] std::size_t num_partitions() const noexcept { return _partitions.size(); }
  [[nodiscard]] DynamicStagingPartition& partition(std::size_t index) noexcept
  {
    return *_partitions[index];
  }
  [[nodiscard]] HostStagingAllocator& allocator() noexcept { return *_allocator; }
  [[nodiscard]] HostStagingAllocator const& allocator() const noexcept { return *_allocator; }
  [[nodiscard]] std::size_t held_bytes() const noexcept
  {
    return _held_bytes.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool has_pending_reclaim_request() const noexcept;

  static constexpr std::size_t k_no_peer_wait_leader = std::numeric_limits<std::size_t>::max();

  void add_held_bytes(std::size_t bytes) noexcept;
  void sub_held_bytes(std::size_t bytes) noexcept;
  void inc_peer_waiters() noexcept { _peer_waiters.fetch_add(1U, std::memory_order_acq_rel); }
  void dec_peer_waiters() noexcept { _peer_waiters.fetch_sub(1U, std::memory_order_acq_rel); }
  [[nodiscard]] bool has_peer_waiters() const noexcept
  {
    return _peer_waiters.load(std::memory_order_acquire) != 0U;
  }
  [[nodiscard]] bool try_claim_peer_wait_leader(std::size_t partition_index) noexcept
  {
    std::size_t expected = k_no_peer_wait_leader;
    return _peer_wait_leader.compare_exchange_strong(
      expected, partition_index, std::memory_order_acq_rel, std::memory_order_relaxed);
  }
  void release_peer_wait_leader(std::size_t partition_index) noexcept
  {
    std::size_t expected = partition_index;
    _peer_wait_leader.compare_exchange_strong(
      expected, k_no_peer_wait_leader, std::memory_order_release, std::memory_order_relaxed);
  }
  void note_worker_exited() noexcept;
  void drain_all_stopped() noexcept;

 private:
  DynamicStagingDomain(std::shared_ptr<HostStagingAllocator> allocator,
                       HostStagingDomainSpec spec,
                       std::size_t block_bytes,
                       std::size_t initial_blocks_per_reactor,
                       std::chrono::milliseconds idle_timeout,
                       std::chrono::milliseconds pressure_idle_timeout,
                       std::size_t max_single_alloc_blocks);

  std::shared_ptr<HostStagingAllocator> _allocator;
  HostStagingDomainSpec _spec;
  std::size_t _block_bytes{0};
  std::size_t _initial_blocks_per_reactor{0};
  std::chrono::milliseconds _idle_timeout{std::chrono::seconds{10}};
  std::chrono::milliseconds _pressure_idle_timeout{std::chrono::milliseconds{100}};
  std::vector<std::unique_ptr<DynamicStagingPartition>> _partitions;
  alignas(64) std::atomic<std::size_t> _unexited_workers{0};
  alignas(64) std::atomic<std::size_t> _held_bytes{0};
  alignas(64) std::atomic<std::size_t> _peer_waiters{0};
  alignas(64) std::atomic<std::size_t> _peer_wait_leader{k_no_peer_wait_leader};
};

}  // namespace kvikio::experimental::detail
