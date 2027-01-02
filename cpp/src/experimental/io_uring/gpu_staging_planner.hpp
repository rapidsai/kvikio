/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <span>
#include <vector>

#include <cuda.h>

#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/request.hpp"

namespace kvikio {
class cudaAPI;
}  // namespace kvikio

namespace kvikio::experimental::detail {

class DynamicStagingPartition;

enum class CopyPollMode : std::uint8_t { NONE, EVENT_QUERY, RECHECK_EVENT, STREAM_QUERY };

enum class DynamicPlanStatus : std::uint8_t { OK, PARK, FAILED };

struct DynamicPlanResult {
  DynamicPlanStatus status{DynamicPlanStatus::OK};
  PlanStep step{};
  std::exception_ptr error{};
};

/// Per-slot staging and async H2D state composed inside the reactor's `IoSlot`.
struct GpuSlotState {
  std::vector<int> staging_block_indices;
  std::vector<void*> staging_block_ptrs;
  ByteRange logical_range{};
  ByteRange device_copy_range{};
  CUcontext copy_ctx{nullptr};
  CUdevice copy_device{0};
  CUstream copy_stream{nullptr};
  CUevent copy_event{nullptr};
  int copy_device_id{-1};
  CopyPollMode copy_poll_mode{CopyPollMode::NONE};
  CUresult copy_error{CUDA_SUCCESS};
  bool owns_primary_ctx{false};
  bool copy_event_owned{false};
  bool has_host_target{false};
  bool needs_h2d{false};
  bool allow_fixed{true};
  bool used_fixed{false};
  bool device_settled{false};

  [[nodiscard]] bool is_staged() const noexcept
  {
    return !staging_block_indices.empty() || !staging_block_ptrs.empty();
  }

  void reset() noexcept
  {
    assert(staging_block_indices.empty() && staging_block_ptrs.empty() && copy_event == nullptr &&
           !owns_primary_ctx);
    staging_block_indices.clear();
    staging_block_ptrs.clear();
    logical_range     = {};
    device_copy_range = {};
    copy_ctx          = nullptr;
    copy_device       = 0;
    copy_stream       = nullptr;
    copy_event        = nullptr;
    copy_device_id    = -1;
    copy_poll_mode    = CopyPollMode::NONE;
    copy_error        = CUDA_SUCCESS;
    owns_primary_ctx  = false;
    copy_event_owned  = false;
    has_host_target   = false;
    needs_h2d         = false;
    allow_fixed       = true;
    used_fixed        = false;
    device_settled    = false;
  }
};

/// Non-owning view of a worker's pinned host staging pool used by the GPU staging planner.
struct StagingPoolView {
  std::span<void* const> blocks{};
  std::size_t block_bytes{0};
  std::size_t slot_iov_capacity{inline_iovec_capacity};
  bool use_direct_io{true};
  std::vector<int>* free_blocks{nullptr};
};

/// Unified intersection rule (`X = logical_range ∩ effective_device_range`) configuring H2D copy
/// metadata on @p gpu for pure-device and direct pinned dual-target ops.
void configure_slot_device_intersection(GpuSlotState& gpu,
                                        RequestNode const& node,
                                        ReadSlice const& slice) noexcept;

/// Plan one staged physical read op for a pure-device slice (zero hot-path heap allocations).
[[nodiscard]] PlanStep plan_staged_device_op(RequestNode& node,
                                             IoUringOp& op,
                                             GpuSlotState& gpu,
                                             StagingPoolView& staging,
                                             std::size_t backlog);

/// Plan one dynamically staged physical read op for a pure-device slice (`READ`/`READV` only,
/// never `READ_FIXED`; zero hot-path heap allocations).
[[nodiscard]] DynamicPlanResult plan_staged_device_op_dynamic(
  RequestNode& node,
  IoUringOp& op,
  GpuSlotState& gpu,
  DynamicStagingPartition& partition,
  std::size_t slot_iov_capacity,
  bool use_direct_io,
  std::size_t backlog,
  CUresult (*bind_cuda_ctx)(void*) noexcept,
  void* bind_ctx_arg) noexcept;

/// Populate H2D segment spans for `gpu.device_copy_range` from `op.iovecs` (zero allocations).
void build_h2d_segments(IoUringOp const& op,
                        GpuSlotState const& gpu,
                        std::vector<void*>& dsts,
                        std::vector<void const*>& srcs,
                        std::vector<std::size_t>& sizes) noexcept;

/// O(1) endpoint sanity check (`cuMemHostGetFlags` on start/end byte of each non-empty H2D source
/// segment) verifying caller dual-target host buffers are CUDA page-locked under the current
/// primary context. Returns `CUDA_ERROR_INVALID_VALUE` for unpinned memory (or wrong-device
/// non-portable memory on non-UVA platforms), or propagates other CUDA driver errors directly.
[[nodiscard]] CUresult check_h2d_srcs_pinned(kvikio::cudaAPI& cuda,
                                             std::span<void const* const> srcs,
                                             std::span<std::size_t const> sizes) noexcept;

}  // namespace kvikio::experimental::detail
