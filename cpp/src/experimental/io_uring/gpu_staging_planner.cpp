/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/io_uring/gpu_staging_planner.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include <kvikio/shim/cuda.hpp>

#include "experimental/io_uring/dynamic_staging.hpp"
#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

namespace {

[[nodiscard]] bool candidate_blocks_mem_aligned(StagingPoolView const& staging,
                                                std::size_t count,
                                                std::uint32_t mem_align) noexcept
{
  if (mem_align == 0) { return false; }
  auto const& free_blocks = *staging.free_blocks;
  auto const align        = std::size_t{mem_align};
  for (std::size_t i = 0; i < count; ++i) {
    auto const blk_idx = static_cast<std::size_t>(free_blocks[free_blocks.size() - 1 - i]);
    if (reinterpret_cast<std::uintptr_t>(staging.blocks[blk_idx]) % align != 0) { return false; }
  }
  return true;
}

}  // namespace

void configure_slot_device_intersection(GpuSlotState& gpu,
                                        RequestNode const& node,
                                        ReadSlice const& slice) noexcept
{
  if (slice.device_buffer == nullptr) {
    gpu.device_copy_range = {};
    gpu.needs_h2d         = false;
    return;
  }
  auto const dev_range  = slice.device_range.value_or(slice.range);
  auto const copy_begin = std::max(gpu.logical_range.offset, dev_range.offset);
  auto const copy_end   = std::min(gpu.logical_range.end(), dev_range.end());
  if (copy_end > copy_begin) {
    gpu.device_copy_range = ByteRange{copy_begin, copy_end - copy_begin};
    gpu.needs_h2d         = true;
    gpu.copy_device_id    = node.device_id();
    gpu.copy_stream       = node.stream();
  } else {
    gpu.device_copy_range = {};
    gpu.needs_h2d         = false;
  }
}

PlanStep plan_staged_device_op(RequestNode& node,
                               IoUringOp& op,
                               GpuSlotState& gpu,
                               StagingPoolView& staging,
                               std::size_t backlog)
{
  assert(!node.empty());
  assert(staging.free_blocks != nullptr && !staging.free_blocks->empty() &&
         staging.block_bytes != 0);

  auto const* const file_ptr = dynamic_cast<LocalFile const*>(node.object());
  if (file_ptr == nullptr) {
    throw std::invalid_argument("io_uring reactor: request holds a foreign object");
  }
  auto const& file         = *file_ptr;
  auto const slice_index   = node.slice_index;
  auto const& slice        = node.slices()[slice_index];
  auto const remaining     = slice.range.size - node.byte_cursor;
  auto const logical_off   = slice.range.offset + node.byte_cursor;
  auto& free_blocks        = *staging.free_blocks;
  auto const& alignment    = file.alignment();
  auto const file_size     = file.size();
  auto const usable_blocks = std::min(free_blocks.size(), staging.slot_iov_capacity);
  auto const block_bytes   = staging.block_bytes;
  auto const target =
    std::min(dynamic_io_target(backlog, usable_blocks, block_bytes), usable_blocks * block_bytes);
  assert(remaining > 0 && logical_off + remaining <= file_size);

  bool can_direct = direct_io_available(staging.use_direct_io, file.direct_io_fd()) &&
                    alignment.supported && alignment.offset_align != 0 &&
                    alignment.mem_align != 0 && alignment.offset_align <= max_dynamic_io_size &&
                    (block_bytes % alignment.offset_align == 0);

  std::size_t logical_bytes = std::min(remaining, target);
  ByteRange phys_range{logical_off, logical_bytes};
  std::size_t needed_blocks = 0;

  if (can_direct) {
    auto const align          = std::size_t{alignment.offset_align};
    auto const head_pad       = logical_off % align;
    auto const max_phys_cap   = std::min(usable_blocks * block_bytes, max_dynamic_io_size);
    auto const max_phys_bytes = (max_phys_cap / align) * align;
    if (max_phys_bytes > head_pad) {
      auto const direct_logical = std::min(logical_bytes, max_phys_bytes - head_pad);
      auto const candidate_phys =
        align_to_physical(ByteRange{logical_off, direct_logical}, file_size, align);
      auto const candidate_blocks = (candidate_phys.size + block_bytes - 1) / block_bytes;
      if (candidate_blocks >= 1 && candidate_blocks <= usable_blocks &&
          candidate_blocks_mem_aligned(staging, candidate_blocks, alignment.mem_align)) {
        logical_bytes = direct_logical;
        phys_range    = candidate_phys;
        needed_blocks = candidate_blocks;
      } else {
        can_direct = false;
      }
    } else {
      can_direct = false;
    }
  }

  if (!can_direct) {
    logical_bytes = std::min(remaining, target);
    phys_range    = ByteRange{logical_off, logical_bytes};
    needed_blocks = (phys_range.size + block_bytes - 1) / block_bytes;
  }

  assert(logical_bytes > 0 && needed_blocks >= 1 && needed_blocks <= usable_blocks);

  op.clear();
  gpu.staging_block_indices.clear();

  op.coordinator = node.owner;
  op.file        = &file;
  op.observer    = node.observer();
  op.slice       = &slice;
  op.slice_index = slice_index;
  op.io_range    = phys_range;
  // Only bytes up to the end of the logical range are required; O_DIRECT EOF reads return fewer
  // bytes than the block-aligned physical length.
  op.expected_bytes = (logical_off - phys_range.offset) + logical_bytes;

  std::size_t fill_remaining = phys_range.size;
  for (std::size_t i = 0; i < needed_blocks; ++i) {
    int const blk_idx = free_blocks.back();
    free_blocks.pop_back();
    gpu.staging_block_indices.push_back(blk_idx);
    auto const chunk_len = std::min(block_bytes, fill_remaining);
    op.iovecs.push_back(iovec{staging.blocks[static_cast<std::size_t>(blk_idx)], chunk_len});
    fill_remaining -= chunk_len;
  }
  assert(fill_remaining == 0);

  if (can_direct && !is_direct_io_compatible(phys_range, op.iovecs.span(), alignment)) {
    can_direct            = false;
    op.io_range           = ByteRange{logical_off, logical_bytes};
    op.expected_bytes     = logical_bytes;
    auto const buf_blocks = (logical_bytes + block_bytes - 1) / block_bytes;
    while (gpu.staging_block_indices.size() > buf_blocks) {
      free_blocks.push_back(gpu.staging_block_indices.back());
      gpu.staging_block_indices.pop_back();
    }
    op.iovecs.clear();
    std::size_t rem = logical_bytes;
    for (int const blk_idx : gpu.staging_block_indices) {
      auto const len = std::min(block_bytes, rem);
      op.iovecs.push_back(iovec{staging.blocks[static_cast<std::size_t>(blk_idx)], len});
      rem -= len;
    }
    assert(rem == 0);
  }

  op.fd               = can_direct ? file.direct_io_fd() : file.buffered_fd();
  op.use_direct_io    = can_direct;
  gpu.logical_range   = ByteRange{logical_off, logical_bytes};
  gpu.has_host_target = false;
  gpu.allow_fixed     = true;
  gpu.used_fixed      = false;
  gpu.device_settled  = false;
  configure_slot_device_intersection(gpu, node, slice);

  node.byte_cursor += logical_bytes;
  node.consume_bytes(logical_bytes);
  bool const finished_slice = node.byte_cursor >= slice.range.size;
  if (finished_slice) { node.finish_current_slice(); }
  return {logical_bytes, finished_slice};
}

DynamicPlanResult plan_staged_device_op_dynamic(RequestNode& node,
                                                IoUringOp& op,
                                                GpuSlotState& gpu,
                                                DynamicStagingPartition& partition,
                                                std::size_t slot_iov_capacity,
                                                bool use_direct_io,
                                                std::size_t backlog,
                                                CUresult (*bind_cuda_ctx)(void*) noexcept,
                                                void* bind_ctx_arg) noexcept
{
  assert(!node.empty());
  auto const block_bytes = partition.block_bytes();
  assert(block_bytes != 0U && slot_iov_capacity != 0U);

  auto const* const file_ptr = dynamic_cast<LocalFile const*>(node.object());
  if (file_ptr == nullptr) {
    try {
      throw std::invalid_argument("io_uring reactor: request holds a foreign object");
    } catch (...) {
      return {DynamicPlanStatus::FAILED, {}, std::current_exception()};
    }
  }
  auto const& file       = *file_ptr;
  auto const slice_index = node.slice_index;
  auto const& slice      = node.slices()[slice_index];
  auto const remaining   = slice.range.size - node.byte_cursor;
  auto const logical_off = slice.range.offset + node.byte_cursor;
  auto const& alignment  = file.alignment();
  auto const file_size   = file.size();
  assert(remaining > 0U && logical_off + remaining <= file_size);

  bool const direct_capable =
    direct_io_available(use_direct_io, file.direct_io_fd()) && alignment.supported &&
    alignment.offset_align != 0 && alignment.mem_align != 0 &&
    alignment.offset_align <= max_dynamic_io_size && (block_bytes % alignment.offset_align == 0U);

  std::size_t usable_blocks = slot_iov_capacity;
  if (auto const parked_target = partition.reserved_target(); parked_target > 0U) {
    usable_blocks = std::min(usable_blocks, parked_target);
  }
  auto const max_bytes = usable_blocks > (std::numeric_limits<std::size_t>::max() / block_bytes)
                           ? std::numeric_limits<std::size_t>::max()
                           : usable_blocks * block_bytes;
  auto const target  = std::min(dynamic_io_target(backlog, usable_blocks, block_bytes), max_bytes);
  auto logical_bytes = std::min(remaining, target);
  ByteRange phys_range{logical_off, logical_bytes};
  bool can_direct = false;
  if (direct_capable) {
    auto const align          = std::size_t{alignment.offset_align};
    auto const head_pad       = logical_off % align;
    auto const max_phys_bytes = (std::min(max_bytes, max_dynamic_io_size) / align) * align;
    if (max_phys_bytes > head_pad) {
      auto const direct_logical = std::min(logical_bytes, max_phys_bytes - head_pad);
      auto const candidate =
        align_to_physical(ByteRange{logical_off, direct_logical}, file_size, align);
      if (candidate.size != 0U && candidate.size <= max_bytes) {
        logical_bytes = direct_logical;
        phys_range    = candidate;
        can_direct    = true;
      }
    }
  }

  assert(logical_bytes > 0U && phys_range.size > 0U);
  auto const needed_blocks = 1U + (phys_range.size - 1U) / block_bytes;
  assert(needed_blocks <= usable_blocks && gpu.staging_block_ptrs.capacity() >= needed_blocks);
  gpu.staging_block_ptrs.resize(needed_blocks, nullptr);
  std::exception_ptr alloc_err;
  auto const outcome =
    partition.try_allocate(gpu.staging_block_ptrs, alloc_err, bind_cuda_ctx, bind_ctx_arg);
  if (outcome != DynamicAllocOutcome::OK) {
    gpu.staging_block_ptrs.clear();
    if (outcome == DynamicAllocOutcome::PARK) { return {DynamicPlanStatus::PARK, {}, nullptr}; }
    return {DynamicPlanStatus::FAILED, {}, alloc_err};
  }

  op.clear();
  gpu.staging_block_indices.clear();

  op.coordinator    = node.owner;
  op.file           = &file;
  op.observer       = node.observer();
  op.slice          = &slice;
  op.slice_index    = slice_index;
  op.io_range       = phys_range;
  op.expected_bytes = (logical_off - phys_range.offset) + logical_bytes;

  std::size_t fill_remaining = phys_range.size;
  for (void* const blk : gpu.staging_block_ptrs) {
    auto const chunk_len = std::min(block_bytes, fill_remaining);
    op.iovecs.push_back(iovec{blk, chunk_len});
    fill_remaining -= chunk_len;
  }
  assert(fill_remaining == 0U);

  if (can_direct && !is_direct_io_compatible(phys_range, op.iovecs.span(), alignment)) {
    can_direct            = false;
    op.io_range           = ByteRange{logical_off, logical_bytes};
    op.expected_bytes     = logical_bytes;
    auto const buf_blocks = 1U + (logical_bytes - 1U) / block_bytes;
    if (gpu.staging_block_ptrs.size() > buf_blocks) {
      auto const excess = gpu.staging_block_ptrs.size() - buf_blocks;
      partition.release_unused_blocks(
        std::span<void* const>{gpu.staging_block_ptrs.data() + buf_blocks, excess});
      gpu.staging_block_ptrs.resize(buf_blocks);
    }
    op.iovecs.clear();
    std::size_t rem = logical_bytes;
    for (void* const blk : gpu.staging_block_ptrs) {
      auto const len = std::min(block_bytes, rem);
      op.iovecs.push_back(iovec{blk, len});
      rem -= len;
    }
    assert(rem == 0U);
  }

  op.fd               = can_direct ? file.direct_io_fd() : file.buffered_fd();
  op.use_direct_io    = can_direct;
  gpu.logical_range   = ByteRange{logical_off, logical_bytes};
  gpu.has_host_target = false;
  gpu.allow_fixed     = false;
  gpu.used_fixed      = false;
  gpu.device_settled  = false;
  configure_slot_device_intersection(gpu, node, slice);

  node.byte_cursor += logical_bytes;
  node.consume_bytes(logical_bytes);
  bool const finished_slice = node.byte_cursor >= slice.range.size;
  if (finished_slice) { node.finish_current_slice(); }
  return {DynamicPlanStatus::OK, {logical_bytes, finished_slice}, nullptr};
}

void build_h2d_segments(IoUringOp const& op,
                        GpuSlotState const& gpu,
                        std::vector<void*>& dsts,
                        std::vector<void const*>& srcs,
                        std::vector<std::size_t>& sizes) noexcept
{
  assert(op.slice != nullptr && op.slice->device_buffer != nullptr);
  auto const& slice            = *op.slice;
  auto const effective_dev_rng = slice.device_range.value_or(slice.range);
  auto* const dev_base         = static_cast<std::uint8_t*>(slice.device_buffer);

  dsts.clear();
  srcs.clear();
  sizes.clear();

  assert(gpu.device_copy_range.offset >= op.io_range.offset);
  assert(gpu.device_copy_range.offset >= effective_dev_rng.offset);
  std::size_t skip      = gpu.device_copy_range.offset - op.io_range.offset;
  std::size_t remaining = gpu.device_copy_range.size;
  std::size_t dst_off   = gpu.device_copy_range.offset - effective_dev_rng.offset;

  for (auto const& iov : op.iovecs.span()) {
    if (remaining == 0) { break; }
    if (skip >= iov.iov_len) {
      skip -= iov.iov_len;
      continue;
    }
    auto const avail = iov.iov_len - skip;
    auto const take  = std::min(avail, remaining);
    dsts.push_back(dev_base + dst_off);
    srcs.push_back(static_cast<std::uint8_t const*>(iov.iov_base) + skip);
    sizes.push_back(take);
    dst_off += take;
    remaining -= take;
    skip = 0;
  }
  assert(remaining == 0 && !dsts.empty());
}

CUresult check_h2d_srcs_pinned(kvikio::cudaAPI& cuda,
                               std::span<void const* const> srcs,
                               std::span<std::size_t const> sizes) noexcept
{
  for (std::size_t i = 0; i < srcs.size(); ++i) {
    if (sizes[i] == 0) { continue; }
    auto* const base   = static_cast<std::uint8_t*>(const_cast<void*>(srcs[i]));
    unsigned int flags = 0;
    if (auto const rc = cuda.MemHostGetFlags(&flags, base); rc != CUDA_SUCCESS) { return rc; }
    if (sizes[i] > 1) {
      if (auto const rc = cuda.MemHostGetFlags(&flags, base + sizes[i] - 1U); rc != CUDA_SUCCESS) {
        return rc;
      }
    }
  }
  return CUDA_SUCCESS;
}

}  // namespace kvikio::experimental::detail
