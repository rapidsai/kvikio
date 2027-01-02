/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include <cuda.h>

namespace kvikio::experimental::detail {

/// Direct-index cache capacity for ungrouped staged reactor workers (`0 <= device_id < 64`).
inline constexpr std::size_t max_direct_cached_devices = 64;

/// Fixed per-device event bucket capacity (matches the reactor's 64-slot cap).
inline constexpr std::size_t max_events_per_bucket = 64;

/// Worker-private, lock-free cache of retained primary CUDA contexts (zero mutexes, zero hot-path
/// heap allocations). Uses single-call `cuCtxSetCurrent` / `cuCtxSetCurrent(nullptr)` uniformly so
/// the worker thread's CUDA context stack depth stays 0 or 1:
/// - Host-only workers (`enable_cache == false`): 0 entries, 0 CUDA calls.
/// - Grouped staged workers (`grouped_device_id >= 0`): 1 dedicated entry (supports any ordinal).
/// - Ungrouped staged workers (`grouped_device_id < 0`): 64 direct-indexed entries (`0..63`);
///   ordinals `>= 64` bypass the cache via a single slot-owned retain/release pair.
class WorkerCudaContextCache {
 public:
  struct PrimaryAcquireResult {
    CUresult rc{CUDA_SUCCESS};
    CUcontext ctx{nullptr};
    CUdevice device{0};
    /// True when the ordinal bypassed the cache (`>= 64`, disabled cache, or mismatched grouped
    /// worker) and the caller owns the single primary-context retain to release after DMA finishes.
    bool slot_owned{false};
    /// True when `CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM` is 0 (or could not
    /// be queried), so `cuMemcpyBatchAsync` must translate pinned host pointers to device aliases.
    bool needs_host_alias{true};
  };

  struct BindResult {
    CUresult rc{CUDA_SUCCESS};
    /// True only when binding observed a driver-global fatal error (`3`, `4`, `810`). Never true
    /// for ambiguous errors (`201`, unattributed `709`, `911`, `805`, `999`) so in-flight DMA
    /// slots remain fail-closed until DMA stops or the driver dies.
    bool driver_dead{false};
    /// True when this call actually verified (`cuCtxGetCurrent`) or set (`cuCtxSetCurrent`) the
    /// target context on this tick (as opposed to skipping CUDA via the clean fast-path cache).
    bool freshly_bound{false};
  };

  struct BindPrimaryResult {
    CUresult rc{CUDA_SUCCESS};
    bool driver_dead{false};
    CUcontext ctx{nullptr};
    CUdevice device{0};
    bool slot_owned{false};
  };

  explicit WorkerCudaContextCache(int grouped_device_id = -1, bool enable_cache = true);
  WorkerCudaContextCache(WorkerCudaContextCache const&)            = delete;
  WorkerCudaContextCache& operator=(WorkerCudaContextCache const&) = delete;
  ~WorkerCudaContextCache() noexcept { release_all(); }

  /// Record that an inline user callback (or an ambiguous `CUDA_ERROR_INVALID_CONTEXT` query) may
  /// have invalidated the worker thread's CUDA context binding.
  void mark_user_callback_ran() noexcept { _dirty_after_callback = true; }

  /// Clear cached thread-binding metadata without invoking CUDA.
  void reset_bound_tracking() noexcept
  {
    _bound_ctx            = nullptr;
    _bound_device_id      = -1;
    _dirty_after_callback = false;
  }

  /// Acquire (or look up in O(1)) the primary context for @p target_device without binding it.
  [[nodiscard]] PrimaryAcquireResult acquire_primary(int target_device) noexcept;

  /// Bind primary context @p target_ctx on this worker thread via single-call `cuCtxSetCurrent`.
  /// When `_bound_ctx == target_ctx`, performs 0 CUDA calls unless @p verify_current or
  /// `_dirty_after_callback` is set (in which case it checks `cuCtxGetCurrent` and restores if
  /// needed).
  [[nodiscard]] BindResult bind_context(CUcontext target_ctx,
                                        int device_id,
                                        bool verify_current = false) noexcept;

  /// Convenience wrapper: acquire and bind @p target_device's primary context (used at grouped
  /// worker startup and in unit tests).
  [[nodiscard]] BindPrimaryResult bind_primary(int target_device,
                                               bool verify_current = false) noexcept;

  /// Unbind (if current or dirty when @p may_be_bound is true) and release one slot-owned uncached
  /// primary context (`>= 64`). Caller must invoke only after DMA has stopped and any slot-owned
  /// `CUevent` has been destroyed.
  CUresult release_slot_primary(CUcontext ctx, CUdevice dev, bool may_be_bound = true) noexcept;

  /// Unbind any current context and release all cached primary contexts (skips empty entries).
  void release_all() noexcept;

  /// Forget retained handles after driver-wide termination without invoking CUDA.
  void clear_cache_without_release() noexcept;

  [[nodiscard]] int bound_device_id() const noexcept { return _bound_device_id; }
  [[nodiscard]] CUcontext bound_ctx() const noexcept { return _bound_ctx; }
  [[nodiscard]] bool is_dirty() const noexcept { return _dirty_after_callback; }
  [[nodiscard]] std::size_t entry_capacity() const noexcept { return _entries.size(); }
  [[nodiscard]] std::size_t cached_count() const noexcept;
  [[nodiscard]] CUcontext find_cached(int target_device,
                                      CUdevice* out_dev = nullptr) const noexcept;
  [[nodiscard]] bool is_cached(int target_device) const noexcept
  {
    return find_cached(target_device) != nullptr;
  }

 private:
  struct PrimaryEntry {
    int device_id{-1};
    CUdevice device{0};
    CUcontext ctx{nullptr};
    bool needs_host_alias{true};
  };

  [[nodiscard]] PrimaryEntry* find_entry_mut(int target_device) noexcept;
  [[nodiscard]] PrimaryEntry const* find_entry(int target_device) const noexcept;

  int _grouped_device_id{-1};
  std::vector<PrimaryEntry> _entries;
  CUcontext _bound_ctx{nullptr};
  int _bound_device_id{-1};
  bool _dirty_after_callback{false};
  bool _cuda_initialized{false};
};

/// Worker-private, per-device `CUevent` free-list pool (zero hot-path heap allocations):
/// - Host-only workers (`num_buckets == 0`): 0 buckets, 0 memory.
/// - Grouped staged workers (`num_buckets == 1`): 1 bucket for the grouped device.
/// - Ungrouped staged workers (`num_buckets == 64`): O(1) direct-indexed buckets for `0..63`;
///   ordinals `>= 64` never enter the pool (one-shot events created/destroyed directly by slots).
class WorkerEventPool {
 public:
  explicit WorkerEventPool(std::size_t num_buckets);
  WorkerEventPool(WorkerEventPool const&)            = delete;
  WorkerEventPool& operator=(WorkerEventPool const&) = delete;

  /// Acquire a reusable event for @p device_id (caller must already have @p device_id's cached
  /// primary context bound).
  [[nodiscard]] CUresult acquire(int device_id, CUevent& out) noexcept;

  /// Return @p ev to @p device_id's bucket, or destroy it if out-of-range/full.
  void release(int device_id, CUevent ev) noexcept;

  /// Destroy all cached events under their cached primary contexts strictly before
  /// `ctx_cache.release_all()`.
  void destroy_all(WorkerCudaContextCache& ctx_cache) noexcept;

  [[nodiscard]] std::size_t bucket_count() const noexcept { return _buckets.size(); }

 private:
  struct Bucket {
    int device_id{-1};
    std::array<CUevent, max_events_per_bucket> free_events{};
    std::size_t free_count{0};
  };

  [[nodiscard]] Bucket* bucket_for(int device_id, bool claim) noexcept;

  std::vector<Bucket> _buckets;
};

}  // namespace kvikio::experimental::detail
