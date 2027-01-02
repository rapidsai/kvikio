/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_types.hpp>

namespace kvikio::experimental::detail {

/// Owns or retains portable CUDA page-locked host staging blocks partitioned across reactors.
///
/// Supports three modes:
/// - Empty (host-only): `empty() == true`, `total_bytes() == 0`.
/// - Caller-supplied blocks (`from_external`): validates 4 KiB alignment and CUDA portable pinned
///   flags via `cuMemHostGetFlags`, partitions blocks into disjoint per-reactor slices, and retains
///   `blocks_owner`.
/// - Self-allocated (`allocate`): reserves one contiguous `mmap` region with best-effort NUMA
///   `mbind(MPOL_PREFERRED)` and `madvise(MADV_HUGEPAGE)`, registers it via
///   `cuMemHostRegister(PORTABLE | DEVICEMAP)`, and unmaps only after confirming deregistration.
class HostStagingPool {
 public:
  /// Construct an empty host-only staging pool.
  HostStagingPool() noexcept = default;
  ~HostStagingPool() noexcept;

  HostStagingPool(HostStagingPool const&)            = delete;
  HostStagingPool& operator=(HostStagingPool const&) = delete;
  HostStagingPool(HostStagingPool&& other) noexcept;
  HostStagingPool& operator=(HostStagingPool&& other) noexcept;

  /// Create a staging pool from `options`: empty if host-only, external if `blocks` supplied, or
  /// self-allocated if `budget_bytes > 0`. Set @p validate_intervals to `false` only when the
  /// caller already validated block alignment and non-overlap via
  /// `validate_external_staging_blocks()`.
  [[nodiscard]] static HostStagingPool create(HostStagingOptions const& options,
                                              std::size_t num_reactors,
                                              int device_id             = -1,
                                              std::span<int const> cpus = {},
                                              bool validate_intervals   = true);

  /// Validate and partition caller-supplied portable CUDA pinned host blocks.
  [[nodiscard]] static HostStagingPool from_external(HostStagingOptions const& options,
                                                     std::size_t num_reactors,
                                                     int device_id           = -1,
                                                     bool validate_intervals = true);

  /// Allocate, NUMA-bind (best-effort), and CUDA-register a contiguous staging region.
  [[nodiscard]] static HostStagingPool allocate(HostStagingOptions const& options,
                                                std::size_t num_reactors,
                                                int device_id             = -1,
                                                std::span<int const> cpus = {});

  [[nodiscard]] bool empty() const noexcept { return _blocks.empty(); }
  [[nodiscard]] std::size_t total_bytes() const noexcept { return _total_bytes; }
  [[nodiscard]] std::size_t block_bytes() const noexcept { return _block_bytes; }
  [[nodiscard]] std::size_t num_reactors() const noexcept { return _reactor_ranges.size(); }

  /// Disjoint slice of staging block pointers assigned to reactor @p idx.
  [[nodiscard]] std::span<void* const> blocks_for_reactor(std::size_t idx) const noexcept;

 private:
  void release_mapping() noexcept;

  /// Set only after successful registration. The mapping spans `_total_bytes` bytes.
  void* _mmap_base{nullptr};
  CUdevice _retained_device{0};
  CUcontext _retained_ctx{nullptr};
  std::shared_ptr<void const> _blocks_owner{};
  std::size_t _block_bytes{0};
  std::size_t _total_bytes{0};
  std::vector<void*> _blocks{};
  std::vector<std::pair<std::size_t, std::size_t>> _reactor_ranges{};
};

}  // namespace kvikio::experimental::detail
