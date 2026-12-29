/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box GPU unit tests for HostStagingPool (self-allocated mmap + cuMemHostRegister pools,
// external portable pinned block validation, CUDA context preservation, fault rollback, and move
// semantics).

#include <sys/mman.h>

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace {

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

using kvikio::test::AlignedBuffer;
using kvikio::test::ExternalStagingSlab;
using kvikio::test::has_cuda_gpu;
using kvikio::test::ScopedCudaFault;
using kvikio::test::ScopedNonPrimaryContext;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;

[[nodiscard]] CUcontext current_cuda_context()
{
  CUcontext cur{nullptr};
  auto const rc = kvikio::cudaAPI::instance().CtxGetCurrent(&cur);
  EXPECT_EQ(rc, CUDA_SUCCESS);
  return cur;
}

[[nodiscard]] bool is_mapped(void const* base)
{
  unsigned char page{};
  if (::mincore(const_cast<void*>(base), 1, &page) == 0) { return true; }
  EXPECT_EQ(errno, ENOMEM);
  return false;
}

}  // namespace

TEST(HostStagingPoolTest, empty_pool_reports_zero)
{
  kd::HostStagingPool const default_pool;
  EXPECT_TRUE(default_pool.empty());
  EXPECT_EQ(default_pool.total_bytes(), 0U);
  EXPECT_EQ(default_pool.block_bytes(), 0U);
  EXPECT_EQ(default_pool.num_reactors(), 0U);

  auto const created = kd::HostStagingPool::create(kx::HostStagingOptions{}, 4);
  EXPECT_TRUE(created.empty());
  EXPECT_EQ(created.total_bytes(), 0U);
}

TEST(HostStagingPoolTest, self_allocated_pool_registers_portable_pinned_and_moves_cleanly)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  kx::HostStagingOptions opts;
  opts.block_bytes  = 64UL << 10;
  opts.budget_bytes = (3U * opts.block_bytes) + 4096;  // floor-rounds to 3 blocks / reactor

  // Preserve caller's current context (including nullptr when no context is pushed).
  auto const before_ctx = current_cuda_context();
  std::array<int, 1> const cpus{0};
  auto pool = kd::HostStagingPool::create(opts, /*num_reactors=*/2, /*device_id=*/0, cpus);
  EXPECT_EQ(current_cuda_context(), before_ctx);

  EXPECT_FALSE(pool.empty());
  EXPECT_EQ(pool.num_reactors(), 2U);
  EXPECT_EQ(pool.block_bytes(), opts.block_bytes);
  EXPECT_EQ(pool.total_bytes(), 6U * opts.block_bytes);
  ASSERT_EQ(pool.blocks_for_reactor(0).size(), 3U);
  ASSERT_EQ(pool.blocks_for_reactor(1).size(), 3U);

  // Verify every block is 4 KiB-aligned and CUDA registered with PORTABLE | DEVICEMAP.
  {
    ScopedPrimaryContext primary{0};
    auto& cuda = kvikio::cudaAPI::instance();
    for (std::size_t r = 0; r < 2; ++r) {
      for (void* blk : pool.blocks_for_reactor(r)) {
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(blk) % kd::staging_block_alignment, 0U);
        unsigned int flags = 0;
        ASSERT_EQ(cuda.MemHostGetFlags(&flags, blk), CUDA_SUCCESS);
        EXPECT_NE(flags & CU_MEMHOSTREGISTER_PORTABLE, 0U);
        EXPECT_NE(flags & CU_MEMHOSTREGISTER_DEVICEMAP, 0U);
      }
    }
  }

  // Move construction and move assignment transfer ownership cleanly.
  auto const* const first_blk = pool.blocks_for_reactor(0).front();
  kd::HostStagingPool moved_ctor{std::move(pool)};
  EXPECT_TRUE(pool.empty());
  EXPECT_EQ(moved_ctor.blocks_for_reactor(0).front(), first_blk);

  kd::HostStagingPool moved_assign;
  moved_assign = std::move(moved_ctor);
  EXPECT_TRUE(moved_ctor.empty());
  EXPECT_EQ(moved_assign.total_bytes(), 6U * opts.block_bytes);
}

TEST(HostStagingPoolTest, self_allocated_pool_preserves_caller_non_primary_context)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedNonPrimaryContext non_primary{0};
  ASSERT_EQ(current_cuda_context(), non_primary.ctx);

  kx::HostStagingOptions opts;
  opts.block_bytes  = 64UL << 10;
  opts.budget_bytes = opts.block_bytes;
  {
    auto pool = kd::HostStagingPool::create(opts, 1, 0);
    EXPECT_EQ(current_cuda_context(), non_primary.ctx);
    EXPECT_EQ(pool.total_bytes(), opts.block_bytes);
  }
  EXPECT_EQ(current_cuda_context(), non_primary.ctx);
}

TEST(HostStagingPoolTest, unmaps_only_after_confirmed_cuda_unregistration)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};  // Another owner keeps the registration context alive.
  ASSERT_TRUE(primary.active);
  auto& cuda = kvikio::cudaAPI::instance();
  kx::HostStagingOptions opts;
  opts.block_bytes  = 64UL << 10;
  opts.budget_bytes = opts.block_bytes;

  enum class Fault {
    NONE,
    ALREADY_REMOVED,
    GET_CONTEXT,
    PUSH_CONTEXT,
    UNREGISTER,
    AFTER_UNREGISTER
  };
  for (auto const fault : {Fault::NONE,
                           Fault::ALREADY_REMOVED,
                           Fault::GET_CONTEXT,
                           Fault::PUSH_CONTEXT,
                           Fault::UNREGISTER,
                           Fault::AFTER_UNREGISTER}) {
    SCOPED_TRACE(static_cast<int>(fault));
    auto pool        = kd::HostStagingPool::create(opts, 1, 0);
    void* const base = pool.blocks_for_reactor(0).front();
    if (fault == Fault::ALREADY_REMOVED) { ASSERT_EQ(cuda.MemHostUnregister(base), CUDA_SUCCESS); }

    bool const retain      = fault != Fault::NONE && fault != Fault::ALREADY_REMOVED;
    bool const bind_failed = fault == Fault::GET_CONTEXT || fault == Fault::PUSH_CONTEXT;
    bool mapped{};
    {
      ScopedNonPrimaryContext caller{0};
      ScopedCudaFault<&kvikio::cudaAPI::CtxGetCurrent> get;
      ScopedCudaFault<&kvikio::cudaAPI::CtxPushCurrent> push;
      ScopedCudaFault<&kvikio::cudaAPI::MemHostUnregister> unregister;
      ScopedCudaFault<&kvikio::cudaAPI::DevicePrimaryCtxRelease> release;
      if (fault == Fault::GET_CONTEXT) { get.script.set_error(CUDA_ERROR_INVALID_CONTEXT, 1); }
      if (fault == Fault::PUSH_CONTEXT) { push.script.set_error(CUDA_ERROR_INVALID_CONTEXT, 1); }
      if (fault == Fault::UNREGISTER) { unregister.script.set_error(CUDA_ERROR_UNKNOWN); }
      if (fault == Fault::AFTER_UNREGISTER) {
        unregister.script.set_error(CUDA_ERROR_UNKNOWN, 1, 0, /*run_real_first=*/true);
      }

      pool   = {};
      mapped = is_mapped(base);
      EXPECT_EQ(mapped, retain);
      EXPECT_EQ(unregister.script.total_calls.load(), bind_failed ? 0U : 1U);
      EXPECT_EQ(release.script.total_calls.load(), 1U);
      EXPECT_EQ(current_cuda_context(), caller.ctx);
    }
    // Only this test knows whether the injected fault ran the real unregister.
    if (retain && fault != Fault::AFTER_UNREGISTER) {
      EXPECT_EQ(cuda.MemHostUnregister(base), CUDA_SUCCESS);
    }
    if (retain && mapped) { EXPECT_EQ(::munmap(base, opts.block_bytes), 0); }
  }
}

TEST(HostStagingPoolTest, external_blocks_partition_evenly_and_retain_owner_lifetime)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;
  ExternalStagingSlab slab{5, blk};
  std::weak_ptr<ScopedPinnedBuffer> weak_owner = slab.owner;

  auto opts = slab.options();
  slab.owner.reset();  // Pool must keep owner alive.

  ScopedCudaFault<&kvikio::cudaAPI::MemHostUnregister> unregister;
  auto const before_ctx = current_cuda_context();
  {
    auto pool = kd::HostStagingPool::create(opts, /*num_reactors=*/3, /*device_id=*/0);
    opts.blocks_owner.reset();
    EXPECT_EQ(current_cuda_context(), before_ctx);
    EXPECT_FALSE(weak_owner.expired());
    EXPECT_EQ(pool.total_bytes(), 5U * blk);
    EXPECT_EQ(pool.blocks_for_reactor(0).size(), 2U);
    EXPECT_EQ(pool.blocks_for_reactor(1).size(), 2U);
    EXPECT_EQ(pool.blocks_for_reactor(2).size(), 1U);
  }
  EXPECT_TRUE(weak_owner.expired());
  EXPECT_EQ(unregister.script.total_calls.load(), 0U);
}

TEST(HostStagingPoolTest, ungrouped_device_id_reuses_active_cuda_context_without_touching_gpu0)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;

  // External blocks with device_id = -1 reuse the caller's active context directly without
  // probing or retaining GPU 0's primary context.
  {
    ExternalStagingSlab slab{2, blk};
    auto const before_ctx = current_cuda_context();
    ScopedCudaFault<&kvikio::cudaAPI::DeviceGet> dev_get_cnt;
    ScopedCudaFault<&kvikio::cudaAPI::DevicePrimaryCtxRetain> retain_cnt;
    ScopedCudaFault<&kvikio::cudaAPI::CtxPushCurrent> push_cnt;

    auto pool = kd::HostStagingPool::create(slab.options(), /*num_reactors=*/1, /*device_id=*/-1);
    EXPECT_EQ(pool.total_bytes(), 2U * blk);
    EXPECT_EQ(current_cuda_context(), before_ctx);
    EXPECT_EQ(dev_get_cnt.script.total_calls.load(), 0U);
    EXPECT_EQ(retain_cnt.script.total_calls.load(), 0U);
    EXPECT_EQ(push_cnt.script.total_calls.load(), 0U);
  }

  // Self-allocated pool with device_id = -1 resolves the active context's device via
  // `cuCtxGetDevice` instead of calling `cuDeviceGet(..., 0)`.
  {
    kx::HostStagingOptions opts;
    opts.block_bytes      = blk;
    opts.budget_bytes     = blk;
    auto const before_ctx = current_cuda_context();
    ScopedCudaFault<&kvikio::cudaAPI::DeviceGet> dev_get_cnt;

    auto pool = kd::HostStagingPool::create(opts, /*num_reactors=*/1, /*device_id=*/-1);
    EXPECT_EQ(pool.total_bytes(), blk);
    EXPECT_EQ(current_cuda_context(), before_ctx);
    EXPECT_EQ(dev_get_cnt.script.total_calls.load(), 0U);

    ScopedCudaFault<&kvikio::cudaAPI::CtxGetDevice> device_fault;
    device_fault.script.set_error(CUDA_ERROR_UNKNOWN, 1);
    try {
      (void)kd::HostStagingPool::create(opts, 1);
      FAIL() << "failed device lookup must not fall back to GPU 0";
    } catch (kx::CudaError const& error) {
      EXPECT_EQ(error.code(), CUDA_ERROR_UNKNOWN);
    }
    EXPECT_EQ(dev_get_cnt.script.total_calls.load(), 0U);
  }
}

TEST(HostStagingPoolTest, external_blocks_validation_and_endpoint_portable_check)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;

  // 1. Structural errors (zero reactors, conflict with budget, bad alignment, too few blocks,
  //    null pointer, duplicate/overlapping intervals across pools).
  {
    ExternalStagingSlab slab{2, blk};
    auto opts = slab.options();
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 0, 0), std::invalid_argument);
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 3, 0), std::invalid_argument);

    auto conflict         = opts;
    conflict.budget_bytes = blk;
    EXPECT_THROW((void)kd::HostStagingPool::create(conflict, 1, 0), std::invalid_argument);

    auto bad_blk_sz        = opts;
    bad_blk_sz.block_bytes = 5000;
    EXPECT_THROW((void)kd::HostStagingPool::create(bad_blk_sz, 1, 0), std::invalid_argument);

    auto unaligned_ptr   = opts;
    unaligned_ptr.blocks = {static_cast<std::uint8_t*>(opts.blocks[0]) + 64};
    EXPECT_THROW((void)kd::HostStagingPool::create(unaligned_ptr, 1, 0), std::invalid_argument);

    auto null_ptr   = opts;
    null_ptr.blocks = {nullptr};
    EXPECT_THROW((void)kd::HostStagingPool::create(null_ptr, 1, 0), std::invalid_argument);

    auto dup_ptr   = opts;
    dup_ptr.blocks = {opts.blocks[0], opts.blocks[0]};
    EXPECT_THROW((void)kd::HostStagingPool::create(dup_ptr, 1, 0), std::invalid_argument);

    auto overlap   = opts;
    overlap.blocks = {opts.blocks[0], static_cast<std::uint8_t*>(opts.blocks[0]) + 4096};
    EXPECT_THROW((void)kd::HostStagingPool::create(overlap, 1, 0), std::invalid_argument);
  }

  // 2. Pageable host memory rejected with std::invalid_argument.
  {
    AlignedBuffer pageable{blk};
    kx::HostStagingOptions opts;
    opts.block_bytes = blk;
    opts.blocks      = {pageable.data()};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1, 0), std::invalid_argument);
  }

  // 3. Non-portable pinned memory (`flags == 0`) rejected with std::invalid_argument.
  {
    ScopedPrimaryContext primary{0};
    ScopedPinnedBuffer non_portable{blk, 0x00, /*flags=*/0};
    kx::HostStagingOptions opts;
    opts.block_bytes = blk;
    opts.blocks      = {non_portable.data()};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1, 0), std::invalid_argument);
  }

  // 4. Partially pinned block (start byte portable pinned, end byte unpinned) caught by O(1)
  //    endpoint check.
  {
    ScopedPrimaryContext primary{0};
    auto& cuda = kvikio::cudaAPI::instance();
    void* const region =
      ::mmap(nullptr, 2 * blk, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(region, MAP_FAILED);
    ASSERT_EQ(cuda.MemHostRegister(region, blk, CU_MEMHOSTREGISTER_PORTABLE), CUDA_SUCCESS);
    kx::HostStagingOptions opts;
    opts.block_bytes = 2 * blk;
    opts.blocks      = {region};
    EXPECT_THROW((void)kd::HostStagingPool::create(opts, 1, 0), std::invalid_argument);
    EXPECT_EQ(cuda.MemHostUnregister(region), CUDA_SUCCESS);
    EXPECT_EQ(::munmap(region, 2 * blk), 0);
  }

  // 5. Non-INVALID_VALUE driver error during endpoint validation surfaces as CudaError.
  {
    ExternalStagingSlab slab{1, blk};
    ScopedCudaFault<&kvikio::cudaAPI::MemHostGetFlags> fault;
    fault.script.set_error(CUDA_ERROR_UNKNOWN, /*max_failures=*/1);
    EXPECT_THROW((void)kd::HostStagingPool::create(slab.options(), 1, 0), kx::CudaError);
  }
}

TEST(HostStagingPoolTest, self_allocated_validation_and_cuda_fault_rollback)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  constexpr std::size_t blk = 64UL << 10;

  // Budget < block_bytes, bad alignment, overflow.
  {
    kx::HostStagingOptions bad;
    bad.block_bytes  = blk;
    bad.budget_bytes = blk - 4096;
    EXPECT_THROW((void)kd::HostStagingPool::create(bad, 1, 0), std::invalid_argument);

    bad.block_bytes  = 4096;
    bad.budget_bytes = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)kd::HostStagingPool::create(bad, 4, 0), std::invalid_argument);
  }

  // cuMemHostRegister failure rolls back mmap & primary context without altering caller context.
  {
    auto const before_ctx = current_cuda_context();
    ScopedCudaFault<&kvikio::cudaAPI::MemHostRegister> reg_fault;
    ScopedCudaFault<&kvikio::cudaAPI::DevicePrimaryCtxRelease> release;
    reg_fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);

    kx::HostStagingOptions opts;
    opts.block_bytes  = blk;
    opts.budget_bytes = blk;
    try {
      (void)kd::HostStagingPool::create(opts, 1, 0);
      FAIL() << "expected CudaError from injected cuMemHostRegister failure";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_OUT_OF_MEMORY);
    }
    EXPECT_EQ(release.script.total_calls.load(), 1U);
    auto const* base = reg_fault.script.last_handle.load();
    ASSERT_NE(base, nullptr);
    EXPECT_FALSE(is_mapped(base));
    EXPECT_EQ(current_cuda_context(), before_ctx);
  }

  // ScopedCudaContextPush::restore() propagates cuCtxPopCurrent failure directly (no retry chain).
  {
    ScopedPrimaryContext primary{0};
    ScopedNonPrimaryContext other{0};
    auto& cuda = kvikio::cudaAPI::instance();
    ScopedCudaFault<&kvikio::cudaAPI::CtxPopCurrent> pop_fault;
    pop_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    try {
      kd::ScopedCudaContextPush push{cuda, primary.ctx, "unit-test"};
      push.restore();
      FAIL() << "expected CudaError from injected cuCtxPopCurrent failure";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_INVALID_CONTEXT);
    }
    EXPECT_EQ(pop_fault.script.injected_calls.load(), 1U);
    pop_fault.script.clear();
    // Clean up the unpopped primary context pushed during the injected pop failure.
    CUcontext popped{nullptr};
    ASSERT_EQ(cuda.CtxPopCurrent(&popped), CUDA_SUCCESS);
    EXPECT_EQ(current_cuda_context(), other.ctx);

    CUcontext retained{nullptr};
    ASSERT_EQ(cuda.DevicePrimaryCtxRetain(&retained, primary.device), CUDA_SUCCESS);
    ScopedCudaFault<&kvikio::cudaAPI::DevicePrimaryCtxRelease> release;
    release.script.set_error(CUDA_ERROR_UNKNOWN, 1, 0, /*run_real_first=*/true);
    try {
      kd::ScopedCudaContextPush push{cuda, retained, "unit-test", true, primary.device};
      push.restore();
      FAIL() << "expected release failure";
    } catch (kx::CudaError const& e) {
      EXPECT_EQ(e.code(), CUDA_ERROR_UNKNOWN);
    }
    EXPECT_EQ(release.script.total_calls.load(), 1U);
    EXPECT_EQ(current_cuda_context(), other.ctx);
  }
}
