/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box GPU unit tests for HostStagingPool (self-allocated mmap + cuMemHostRegister pools,
// external portable pinned block validation, CUDA context preservation, fault rollback, and move
// semantics).

#include <sys/mman.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/dynamic_staging.hpp"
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

namespace {

class TestDynamicAllocator final : public kx::HostStagingAllocator {
 public:
  TestDynamicAllocator(std::size_t total_blocks,
                       std::size_t block_bytes,
                       std::size_t initial_per_reactor,
                       std::chrono::milliseconds timeout = std::chrono::milliseconds{40})
    : _slab{total_blocks, block_bytes},
      _block_bytes{block_bytes},
      _initial_per_reactor{initial_per_reactor},
      _timeout{timeout}
  {
    auto opts = _slab.options();
    _free.assign(opts.blocks.begin(), opts.blocks.end());
  }

  [[nodiscard]] kx::HostStagingDomainPlan plan_domain(
    kx::HostStagingDomainSpec const& /*domain*/) const override
  {
    return kx::HostStagingDomainPlan{
      .enabled                    = true,
      .block_bytes                = _block_bytes,
      .initial_blocks_per_reactor = _initial_per_reactor,
    };
  }

  [[nodiscard]] kx::HostStagingAllocResult allocate_blocks(
    kx::HostStagingDomainSpec const& /*domain*/, std::span<void*> out_blocks) noexcept override
  {
    alloc_calls.fetch_add(1U, std::memory_order_relaxed);
    std::lock_guard lock{_mu};
    if (inject_error != nullptr || inject_empty_error) {
      inject_empty_error = false;
      auto err           = inject_error;
      inject_error       = nullptr;
      return {kx::HostStagingAllocStatus::ERROR, err};
    }
    if (inject_invalid_ptr != nullptr) {
      for (std::size_t i = 0; i < out_blocks.size(); ++i) {
        out_blocks[i] = inject_invalid_ptr;
      }
      inject_invalid_ptr = nullptr;
      return {kx::HostStagingAllocStatus::OK, nullptr};
    }
    if (_free.size() < out_blocks.size()) {
      return {kx::HostStagingAllocStatus::POOL_EXHAUSTED, nullptr};
    }
    for (std::size_t i = 0; i < out_blocks.size(); ++i) {
      out_blocks[i] = _free.back();
      _free.pop_back();
    }
    return {kx::HostStagingAllocStatus::OK, nullptr};
  }

  void return_blocks(kx::HostStagingDomainSpec const& /*domain*/,
                     std::span<void* const> blocks) noexcept override
  {
    return_calls.fetch_add(1U, std::memory_order_relaxed);
    returned_blocks.fetch_add(blocks.size(), std::memory_order_relaxed);
    std::lock_guard lock{_mu};
    if (ignore_returned_invalid) {
      ignore_returned_invalid = false;
      return;
    }
    for (void* const ptr : blocks) {
      _free.push_back(ptr);
    }
  }

  [[nodiscard]] std::chrono::milliseconds idle_reclaim_timeout() const noexcept override
  {
    return _timeout;
  }

  [[nodiscard]] std::chrono::milliseconds pressure_idle_reclaim_timeout() const noexcept override
  {
    return _pressure_timeout;
  }

  [[nodiscard]] bool should_reclaim_idle(
    kx::HostStagingDomainSpec const& /*domain*/) const noexcept override
  {
    return under_pressure.load(std::memory_order_acquire);
  }

  void set_pressure_timeout(std::chrono::milliseconds ms) noexcept { _pressure_timeout = ms; }

  [[nodiscard]] std::size_t pool_free_count() const
  {
    std::lock_guard lock{_mu};
    return _free.size();
  }

  std::atomic<std::size_t> alloc_calls{0};
  std::atomic<std::size_t> return_calls{0};
  std::atomic<std::size_t> returned_blocks{0};
  std::atomic<bool> under_pressure{false};
  std::mutex mutable _mu;
  bool inject_empty_error{false};
  std::exception_ptr inject_error{};
  void* inject_invalid_ptr{nullptr};
  bool ignore_returned_invalid{false};

 private:
  ExternalStagingSlab _slab;
  std::size_t _block_bytes;
  std::size_t _initial_per_reactor;
  std::chrono::milliseconds _timeout;
  std::chrono::milliseconds _pressure_timeout{std::chrono::milliseconds{100}};
  std::vector<void*> _free;
};

struct ScopedDynamicHooks {
  explicit ScopedDynamicHooks(kd::DynamicStagingTestHooks hooks) noexcept
  {
    kd::set_dynamic_staging_test_hooks_for_testing(hooks);
  }
  ~ScopedDynamicHooks() noexcept { kd::set_dynamic_staging_test_hooks_for_testing({}); }
};

}  // namespace

TEST(DynamicStagingTest, aba_safe_cross_partition_deficit_steal_and_idle_reclaim)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;
  // Exact CE-5 64 -> 4 MiB scenario scaled to 64 KiB blocks: 64 blocks on A, 0 on B.
  auto alloc = std::make_shared<TestDynamicAllocator>(
    /*total_blocks=*/64U, blk, /*initial_per_reactor=*/0U, std::chrono::milliseconds{25});
  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::HTTP, -1, 2U};
  auto domain = kd::DynamicStagingDomain::create(alloc, spec, 64U);
  ASSERT_NE(domain, nullptr);

  // Borrow 64 blocks into partition A via normal try_allocate + release so A holds 64 blocks
  // (1 still in-use, 63 free).
  auto& part_a = domain->partition(0);
  auto& part_b = domain->partition(1);
  part_a.on_worker_start(kd::DynamicStagingPartition::clock::now());
  part_b.on_worker_start(kd::DynamicStagingPartition::clock::now());

  std::vector<void*> a_all(64U, nullptr);
  std::exception_ptr err;
  ASSERT_EQ(part_a.try_allocate(a_all, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->held_bytes(), 64U * blk);
  EXPECT_EQ(alloc->alloc_calls.load(), 1U);
  part_a.release_blocks(std::span<void* const>{a_all.data() + 1U, 63U});
  EXPECT_EQ(part_a.in_use_blocks(), 1U);

  // B is empty and needs 4 blocks -> steals exact 4 from A (59 spliced back to A), 0 upstream!
  std::array<void*, 4> b_lease1{};
  ASSERT_EQ(part_b.try_allocate(b_lease1, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->alloc_calls.load(), 1U);
  EXPECT_EQ(alloc->held_bytes(), 64U * blk);

  // Return 2 blocks to B so B has 2 free locally; next B needs 4 -> steals ONLY deficit = 2 from A!
  part_b.release_blocks(std::span<void* const>{b_lease1.data(), 2U});
  std::array<void*, 4> b_lease2{};
  ASSERT_EQ(part_b.try_allocate(b_lease2, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->alloc_calls.load(), 1U);
  EXPECT_EQ(alloc->held_bytes(), 64U * blk);
  // B now holds 6 blocks (2 from lease1 + 4 from lease2), A holds 58 (1 in-use + 57 free).

  // A still has 1 block in-use -> polling idle reclaim must NOT return any blocks!
  std::this_thread::sleep_for(std::chrono::milliseconds{35});
  part_a.poll_idle_reclaim(/*has_local_staging_demand=*/false);
  EXPECT_EQ(alloc->returned_blocks.load(), 0U);
  EXPECT_EQ(alloc->held_bytes(), 64U * blk);

  // Now A finishes its last in-use block and goes idle -> after timeout, A returns all 58 blocks!
  part_a.release_blocks(std::span<void* const>{a_all.data(), 1U});
  part_a.note_staging_idle(kd::DynamicStagingPartition::clock::now());
  std::this_thread::sleep_for(std::chrono::milliseconds{35});
  part_a.poll_idle_reclaim(/*has_local_staging_demand=*/false);
  EXPECT_EQ(alloc->returned_blocks.load(), 58U);
  EXPECT_EQ(alloc->held_bytes(), 6U * blk);
  EXPECT_FALSE(part_a.has_pending_reclaim_timer());

  // Release B's 6 blocks and exit both workers -> all 64 blocks returned cleanly to upstream.
  part_b.release_blocks(std::span<void* const>{b_lease1.data() + 2U, 2U});
  part_b.release_blocks(b_lease2);
  part_a.on_worker_exit();
  part_b.on_worker_exit();
  EXPECT_EQ(alloc->held_bytes(), 0U);
  EXPECT_EQ(alloc->pool_free_count(), 64U);
}

namespace {

void check_steal_during_reclaim(bool donor_exits, bool second_stealer = false)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;
  auto const workers        = second_stealer ? 3U : 2U;
  auto alloc                = std::make_shared<TestDynamicAllocator>(
    /*total_blocks=*/workers * 8U, blk, /*initial_per_reactor=*/8U, std::chrono::milliseconds{20});
  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::HTTP, -1, workers};
  auto domain  = kd::DynamicStagingDomain::create(alloc, spec, 64U);
  auto& part_a = domain->partition(0);
  auto& part_b = domain->partition(1);
  part_a.on_worker_start(kd::DynamicStagingPartition::clock::now());
  part_b.on_worker_start(kd::DynamicStagingPartition::clock::now());

  // Drain B's initial 8 blocks so B must steal from A.
  std::vector<void*> b_hold(8U, nullptr);
  std::exception_ptr err;
  ASSERT_EQ(part_b.try_allocate(b_hold, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);

  std::array<void*, 8> c_hold{};
  if (second_stealer) {
    auto& part_c = domain->partition(2);
    part_c.on_worker_start(kd::DynamicStagingPartition::clock::now());
    ASSERT_EQ(part_c.try_allocate(c_hold, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  }
  auto const calls = alloc->alloc_calls.load();
  static std::mutex g_mu;
  static std::condition_variable g_cv;
  static std::array<bool, 3> g_stealer_paused;
  static std::array<bool, 3> g_release_stealer;
  static bool g_saw_pause_hook = false;
  {
    std::lock_guard lock{g_mu};
    g_stealer_paused.fill(false);
    g_release_stealer.fill(false);
    g_saw_pause_hook = false;
  }

  ScopedDynamicHooks hooks{kd::DynamicStagingTestHooks{
    .after_steal_detach =
      [](std::size_t donor, std::size_t stealer, bool has_rem) noexcept {
        if (donor == 0U) {
          EXPECT_EQ(has_rem, stealer == 1U);
          std::unique_lock lock{g_mu};
          g_stealer_paused[stealer] = true;
          g_cv.notify_all();
          EXPECT_TRUE(g_cv.wait_for(
            lock, std::chrono::seconds{5}, [stealer] { return g_release_stealer[stealer]; }));
        }
      },
    .on_reclaim_pause =
      [](std::size_t part_idx, std::uint64_t state) noexcept {
        if (part_idx == 0U && (state & kd::DynamicStagingPartition::k_steal_count_mask) == 1U) {
          std::lock_guard lock{g_mu};
          g_saw_pause_hook = true;
        }
      },
  }};

  std::array<void*, 2> b_stolen{};
  std::jthread stealer_thread([&] {
    std::exception_ptr stealer_err;
    ASSERT_EQ(part_b.try_allocate(b_stolen, stealer_err, nullptr, nullptr),
              kd::DynamicAllocOutcome::OK);
  });

  // Wait for B to detach A's 8-block chain (taking 2, holding 6 remainder before splice-back).
  {
    std::unique_lock lock{g_mu};
    ASSERT_TRUE(g_cv.wait_for(lock, std::chrono::seconds{5}, [] { return g_stealer_paused[1]; }));
  }

  // C can have registered while B owns the whole chain. C sees an empty
  // head but finishes last, so it must use the remainder for its own request.
  std::array<void*, 1> c_stolen{};
  std::jthread last;
  if (second_stealer) {
    last = std::jthread([&] {
      std::exception_ptr error;
      EXPECT_EQ(domain->partition(2).try_allocate(c_stolen, error, nullptr, nullptr),
                kd::DynamicAllocOutcome::OK);
    });
    std::unique_lock lock{g_mu};
    ASSERT_TRUE(g_cv.wait_for(lock, std::chrono::seconds{5}, [] { return g_stealer_paused[2]; }));
  }
  if (donor_exits) {
    // A must finish while B is still holding the remainder.
    part_a.on_worker_exit();
  } else {
    // A queued request cancels the initial timer, then stops while the peer owns the
    // whole chain. Even a null head must get a new deadline without further submissions.
    part_a.poll_idle_reclaim(true);
    EXPECT_FALSE(part_a.has_pending_reclaim_timer());
    part_a.poll_idle_reclaim(false);
    EXPECT_TRUE(part_a.has_pending_reclaim_timer());
    // Let A's idle deadline expire while B is paused mid-steal.
    std::this_thread::sleep_for(std::chrono::milliseconds{30});
    auto const before_poll = kd::DynamicStagingPartition::clock::now();
    part_a.poll_idle_reclaim(/*has_local_staging_demand=*/false);
    EXPECT_TRUE(g_saw_pause_hook);
    // A MUST NOT return blocks yet AND must arm a positive recheck deadline (no 0-timeout spin!).
    EXPECT_EQ(alloc->returned_blocks.load(), 0U);
    ASSERT_TRUE(part_a.has_pending_reclaim_timer());
    auto const rem = part_a.time_until_reclaim(before_poll);
    ASSERT_TRUE(rem.has_value());
    EXPECT_GE(*rem, kd::DynamicStagingPartition::k_reclaim_recheck_interval);
  }
  // B publishes the remainder before dropping the final active reference.
  {
    std::lock_guard lock{g_mu};
    g_release_stealer[1] = true;
    g_cv.notify_all();
  }
  stealer_thread.join();

  if (donor_exits) {
    if (second_stealer) {
      {
        std::lock_guard lock{g_mu};
        g_release_stealer[2] = true;
        g_cv.notify_all();
      }
      last.join();
    }
    // All six blocks must be useful to the last stealer without a refill.
    EXPECT_EQ(alloc->returned_blocks.load(), 0U);
    EXPECT_EQ(alloc->held_bytes(), workers * 8U * blk);
    auto& owner = domain->partition(workers - 1U);
    std::array<void*, 6> remainder{};
    auto spare         = std::span{remainder}.first(second_stealer ? 5U : 6U);
    auto const outcome = owner.try_allocate(spare, err, nullptr, nullptr);
    EXPECT_EQ(outcome, kd::DynamicAllocOutcome::OK);
    EXPECT_EQ(alloc->alloc_calls.load(), calls);
    if (outcome == kd::DynamicAllocOutcome::OK) { owner.release_blocks(spare); }
    if (second_stealer) {
      if (c_stolen.front() != nullptr) { owner.release_blocks(c_stolen); }
      owner.release_blocks(c_hold);
      owner.on_worker_exit();
    }
  } else {
    part_a.poll_idle_reclaim(false);
    EXPECT_EQ(alloc->returned_blocks.load(), 6U);
    EXPECT_EQ(alloc->held_bytes(), 10U * blk);
    part_a.poll_idle_reclaim(false);
    part_a.note_staging_idle(kd::DynamicStagingPartition::clock::now());
    EXPECT_FALSE(part_a.has_pending_reclaim_timer());
    part_a.on_worker_exit();
  }
  part_b.release_blocks(b_hold);
  part_b.release_blocks(b_stolen);
  part_b.note_staging_idle(kd::DynamicStagingPartition::clock::now() - std::chrono::seconds{1});
  EXPECT_TRUE(part_b.poll_idle_reclaim(false));
  EXPECT_EQ(alloc->held_bytes(), 0U);
  EXPECT_EQ(alloc->pool_free_count(), workers * 8U);
  part_b.on_worker_exit();
}

}  // namespace

TEST(DynamicStagingTest, reclaim_pause_waits_for_active_stealer_remainder_then_reclaims_all)
{
  check_steal_during_reclaim(false);
}

TEST(DynamicStagingTest, last_stealer_adopts_exited_donor_remainder_without_waiting)
{
  check_steal_during_reclaim(true);
  check_steal_during_reclaim(true, /*second_stealer=*/true);
}

TEST(DynamicStagingTest, error_classification_park_exhausted_bad_alloc_and_invalid_block_rollback)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;
  auto alloc                = std::make_shared<TestDynamicAllocator>(
    /*total_blocks=*/3U, blk, /*initial_per_reactor=*/2U, std::chrono::milliseconds{50});
  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::LOCAL, 0, 1U};
  auto domain = kd::DynamicStagingDomain::create(alloc, spec, 64U);
  auto& part  = domain->partition(0);
  part.on_worker_start(kd::DynamicStagingPartition::clock::now());

  std::array<void*, 2> held{};
  std::exception_ptr err;
  ASSERT_EQ(part.try_allocate(held, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(part.in_use_blocks(), 2U);

  // 1. Upstream returns non-capacity ERROR (std::bad_alloc) even with in-use leases -> immediate
  //    FAILED propagating std::bad_alloc; existing leases & held_bytes untouched.
  {
    std::lock_guard lock{alloc->_mu};
    alloc->inject_error = std::make_exception_ptr(std::bad_alloc{});
  }
  std::array<void*, 1> bad_req{};
  EXPECT_EQ(part.try_allocate(bad_req, err, nullptr, nullptr), kd::DynamicAllocOutcome::FAILED);
  ASSERT_NE(err, nullptr);
  EXPECT_THROW(std::rethrow_exception(err), std::bad_alloc);
  EXPECT_FALSE(part.is_parked());
  EXPECT_EQ(alloc->held_bytes(), 2U * blk);

  alloc->inject_empty_error = true;
  EXPECT_EQ(part.try_allocate(bad_req, err, nullptr, nullptr), kd::DynamicAllocOutcome::FAILED);
  ASSERT_NE(err, nullptr);
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { std::rethrow_exception(err); },
                                                std::errc::not_enough_memory));
  EXPECT_FALSE(part.is_parked());

  // 2. Reject the entire invalid batch before adding it to the held count.
  auto const reject_batch = [&](void* ptr, std::size_t count) {
    alloc->inject_invalid_ptr      = ptr;
    alloc->ignore_returned_invalid = true;
    auto const returned            = alloc->returned_blocks.load();
    std::array<void*, 2> batch{};
    EXPECT_EQ(part.try_allocate(std::span{batch}.first(count), err, nullptr, nullptr),
              kd::DynamicAllocOutcome::FAILED);
    ASSERT_NE(err, nullptr);
    EXPECT_THROW(std::rethrow_exception(err), std::invalid_argument);
    EXPECT_EQ(alloc->returned_blocks.load(), returned + count);
    EXPECT_EQ(alloc->held_bytes(), 2U * blk);
  };
  AlignedBuffer pageable{blk};
  {
    ScopedCudaFault<&kvikio::cudaAPI::MemHostGetFlags> flags;
    reject_batch(static_cast<std::uint8_t*>(pageable.data()) + 1, 1U);
    reject_batch(pageable.data(), 2U);  // Duplicate addresses.
    EXPECT_EQ(flags.script.total_calls.load(), 0U);
  }
  reject_batch(pageable.data(), 1U);
  // Register an independent range. A suballocation of portable pinned memory
  // can still report PORTABLE even if cuMemHostAlloc was called with flags 0.
  auto& cuda = kvikio::cudaAPI::instance();
  ASSERT_EQ(cuda.MemHostRegister(pageable.data(), blk, /*flags=*/0), CUDA_SUCCESS);
  unsigned int registered_flags = 0;
  EXPECT_EQ(cuda.MemHostGetFlags(&registered_flags, pageable.data()), CUDA_SUCCESS);
  EXPECT_EQ(registered_flags & CU_MEMHOSTREGISTER_PORTABLE, 0U);
  reject_batch(pageable.data(), 1U);
  EXPECT_EQ(cuda.MemHostUnregister(pageable.data()), CUDA_SUCCESS);

  {
    ScopedCudaFault<&kvikio::cudaAPI::MemHostGetFlags> fault;
    fault.script.set_error(CUDA_ERROR_ECC_UNCORRECTABLE, 1);
    EXPECT_EQ(part.try_allocate(bad_req, err, nullptr, nullptr), kd::DynamicAllocOutcome::FAILED);
    EXPECT_TRUE(kd::fatal_staging_error(err));
    EXPECT_EQ(alloc->pool_free_count(), 1U);
    EXPECT_EQ(alloc->held_bytes(), 2U * blk);
  }

  // 3. Borrow the 3rd (last) block so upstream is now empty.
  std::array<void*, 1> held3{};
  ASSERT_EQ(part.try_allocate(held3, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->held_bytes(), 3U * blk);

  // 4. Ask for 4 blocks (> 3 in-use) while upstream is POOL_EXHAUSTED -> EXHAUSTED immediately!
  std::array<void*, 4> too_big{};
  EXPECT_EQ(part.try_allocate(too_big, err, nullptr, nullptr), kd::DynamicAllocOutcome::EXHAUSTED);
  EXPECT_FALSE(part.is_parked());

  ASSERT_NE(err, nullptr);
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { std::rethrow_exception(err); },
                                                std::errc::not_enough_memory));

  // 5. Ask for 2 blocks (<= 3 in-use) while upstream is POOL_EXHAUSTED -> PARK!
  std::array<void*, 2> parked_req{};
  EXPECT_EQ(part.try_allocate(parked_req, err, nullptr, nullptr), kd::DynamicAllocOutcome::PARK);
  EXPECT_TRUE(part.is_parked_and_waiting());

  // Releasing 2 blocks feeds reservation directly -> unparks with ZERO extra upstream calls!
  auto const calls_before = alloc->alloc_calls.load();
  part.release_blocks(held);
  EXPECT_FALSE(part.is_parked_and_waiting());
  EXPECT_TRUE(part.reserved_ready());
  ASSERT_EQ(part.try_allocate(parked_req, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->alloc_calls.load(), calls_before);

  part.release_blocks(held3);
  part.release_blocks(parked_req);
  part.on_worker_exit();
  EXPECT_EQ(alloc->held_bytes(), 0U);
  EXPECT_EQ(alloc->pool_free_count(), 3U);
}

TEST(DynamicStagingTest, multithreaded_aba_stress)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk      = 4096U;
  constexpr std::size_t n_parts  = 4U;
  constexpr std::size_t n_blocks = 64U;
  auto alloc                     = std::make_shared<TestDynamicAllocator>(
    n_blocks, blk, /*initial_per_reactor=*/4U, std::chrono::milliseconds{2});
  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::HTTP, -1, n_parts};
  auto domain = kd::DynamicStagingDomain::create(alloc, spec, 16U);

  std::mutex active_mu;
  std::unordered_set<void*> active_ptrs;
  std::atomic<bool> dup_detected{false};
  std::vector<std::thread> threads;
  threads.reserve(n_parts);

  for (std::size_t p = 0U; p < n_parts; ++p) {
    threads.emplace_back([&, p] {
      ScopedPrimaryContext worker_ctx{0};
      auto& part = domain->partition(p);
      part.on_worker_start(kd::DynamicStagingPartition::clock::now());
      std::vector<void*> req;
      for (std::size_t iter = 0U; iter < 400U; ++iter) {
        std::size_t const want = (iter % 5U) + 1U;
        req.assign(want, nullptr);
        std::exception_ptr err;
        auto const res = part.try_allocate(req, err, nullptr, nullptr);
        if (res == kd::DynamicAllocOutcome::OK) {
          {
            std::lock_guard lock{active_mu};
            for (void* ptr : req) {
              if (!active_ptrs.insert(ptr).second) { dup_detected.store(true); }
            }
          }
          std::this_thread::yield();
          {
            std::lock_guard lock{active_mu};
            for (void* ptr : req) {
              active_ptrs.erase(ptr);
            }
          }
          part.release_blocks(req);
          if ((iter % 17U) == 0U) {
            part.note_staging_idle(kd::DynamicStagingPartition::clock::now());
            if ((iter % 68U) == 0U) { std::this_thread::sleep_for(std::chrono::milliseconds{3}); }
            part.poll_idle_reclaim(/*has_local_staging_demand=*/false);
          }
        }
      }
      part.on_worker_exit();
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  EXPECT_FALSE(dup_detected.load());
  EXPECT_TRUE(active_ptrs.empty());
  EXPECT_EQ(alloc->held_bytes(), 0U);
  EXPECT_EQ(alloc->pool_free_count(), n_blocks);
}

TEST(DynamicStagingTest, staggered_worker_exit_does_not_drain_unstarted_sibling)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;
  auto alloc                = std::make_shared<TestDynamicAllocator>(
    /*total_blocks=*/4U, blk, /*initial_per_reactor=*/2U, std::chrono::milliseconds{50});
  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::HTTP, -1, 2U};
  auto domain  = kd::DynamicStagingDomain::create(alloc, spec, 64U);
  auto& part_a = domain->partition(0);
  auto& part_b = domain->partition(1);

  EXPECT_EQ(alloc->held_bytes(), 4U * blk);
  auto const allocs_initial = alloc->alloc_calls.load();

  // Partition 0 starts and exits BEFORE partition 1 even enters `on_worker_start()`.
  // Domain MUST NOT run `drain_all_stopped()` until every partition in the domain has exited.
  part_a.on_worker_start(kd::DynamicStagingPartition::clock::now());
  part_a.on_worker_exit();
  EXPECT_EQ(alloc->held_bytes(), 2U * blk);
  EXPECT_EQ(alloc->pool_free_count(), 2U);

  // Partition 1 now starts and consumes its intact initial 2 blocks with zero upstream calls.
  part_b.on_worker_start(kd::DynamicStagingPartition::clock::now());
  std::array<void*, 2> b_blocks{};
  std::exception_ptr err;
  ASSERT_EQ(part_b.try_allocate(b_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->alloc_calls.load(), allocs_initial);
  EXPECT_EQ(part_b.in_use_blocks(), 2U);

  part_b.release_blocks(b_blocks);
  part_b.on_worker_exit();
  EXPECT_EQ(alloc->held_bytes(), 0U);
  EXPECT_EQ(alloc->pool_free_count(), 4U);
}

TEST(DynamicStagingTest, rollback_resets_peak_before_allocator_reuse)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  ScopedPrimaryContext primary{0};
  constexpr std::size_t block_bytes = 64UL << 10;
  auto alloc =
    std::make_shared<TestDynamicAllocator>(2U, block_bytes, 1U, std::chrono::seconds{10});
  kx::IoContextOptions opts;
  opts.host_staging_allocator = alloc;
  opts.reactor_groups.resize(2);
  opts.reactor_groups[0].device_id         = 0;
  opts.reactor_groups[0].num_read_reactors = 2;
  opts.reactor_groups[1].device_id         = 1;
  EXPECT_THROW((void)kx::IoContext{opts}, std::system_error);
  EXPECT_EQ(alloc->alloc_calls.load(), 2U);
  EXPECT_EQ(alloc->held_bytes(), 0U);
  opts.reactor_groups.resize(1);
  opts.reactor_groups.front().num_read_reactors = 1;
  kx::IoContext retry{opts};
  EXPECT_EQ(retry.host_staging_stats().peak_held_bytes, block_bytes);
}

TEST(DynamicStagingTest, long_reclaim_timeouts_do_not_wrap)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  ScopedPrimaryContext primary{0};
  using namespace std::chrono_literals;
  constexpr std::size_t block_bytes = 64UL << 10;
  constexpr auto max_timeout        = std::chrono::milliseconds::max();
  auto alloc = std::make_shared<TestDynamicAllocator>(2U, block_bytes, 1U, max_timeout);
  alloc->set_pressure_timeout(max_timeout - 1ms);
  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::LOCAL, 0, 1U};
  auto domain    = kd::DynamicStagingDomain::create(alloc, spec, 16U);
  auto& part     = domain->partition(0);
  auto const now = kd::DynamicStagingPartition::clock::now();
  part.on_worker_start(now);
  for (bool const pressure : {false, true}) {
    alloc->under_pressure.store(pressure);
    EXPECT_GT(part.time_until_reclaim(now).value_or(0ns), 0ns);
    EXPECT_FALSE(part.poll_idle_reclaim(false));
    EXPECT_EQ(alloc->held_bytes(), block_bytes);
  }
  part.request_immediate_reclaim();
  EXPECT_TRUE(part.poll_idle_reclaim(false));
  EXPECT_EQ(alloc->held_bytes(), 0U);
  std::array<void*, 3> oversized{};
  std::exception_ptr err;
  EXPECT_EQ(part.try_allocate(oversized, err, nullptr, nullptr),
            kd::DynamicAllocOutcome::EXHAUSTED);
  EXPECT_FALSE(part.poll_idle_reclaim(false));
  EXPECT_FALSE(part.has_pending_reclaim_timer());
  part.on_worker_exit();
}

TEST(DynamicStagingTest, pressure_reclaim_timeout_explicit_nudge_and_staging_stats)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;

  // Negative pressure_idle_reclaim_timeout must be rejected at validation time.
  {
    auto bad_alloc = std::make_shared<TestDynamicAllocator>(
      /*total_blocks=*/2U, blk, /*initial_per_reactor=*/1U, std::chrono::seconds{10});
    bad_alloc->set_pressure_timeout(std::chrono::milliseconds{-1});
    kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::LOCAL, 0, 1U};
    EXPECT_THROW((void)kd::DynamicStagingDomain::create(bad_alloc, spec, 16U),
                 std::invalid_argument);
  }

  // Pressure probe switches an idle partition from 10 s to 15 ms grace period, without reclaiming
  // prematurely while unpressured or losing stats accounting.
  {
    auto alloc = std::make_shared<TestDynamicAllocator>(
      /*total_blocks=*/4U, blk, /*initial_per_reactor=*/2U, std::chrono::seconds{10});
    alloc->set_pressure_timeout(std::chrono::milliseconds{15});
    kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::LOCAL, 0, 1U};
    auto domain   = kd::DynamicStagingDomain::create(alloc, spec, 16U);
    auto& part    = domain->partition(0);
    auto const t0 = kd::DynamicStagingPartition::clock::now();
    part.on_worker_start(t0);

    // Unpressured after 30 ms (< 10 s): blocks stay cached, and sleep timeout is bounded to <= 100
    // ms so pressure arising while the reactor is asleep is detected promptly.
    std::this_thread::sleep_for(std::chrono::milliseconds{30});
    EXPECT_FALSE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
    EXPECT_EQ(alloc->held_bytes(), 2U * blk);
    auto const rem_unpressured = part.time_until_reclaim(kd::DynamicStagingPartition::clock::now());
    ASSERT_TRUE(rem_unpressured.has_value());
    EXPECT_GT(*rem_unpressured, std::chrono::nanoseconds{0});
    EXPECT_LE(*rem_unpressured, std::chrono::milliseconds{100});

    // Pressure flips on: elapsed (>= 30 ms) already exceeds 15 ms -> reclaims immediately.
    alloc->under_pressure.store(true, std::memory_order_release);
    auto const rem = part.time_until_reclaim(kd::DynamicStagingPartition::clock::now());
    ASSERT_TRUE(rem.has_value());
    EXPECT_LE(*rem, std::chrono::nanoseconds{0});
    EXPECT_TRUE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
    EXPECT_EQ(alloc->held_bytes(), 0U);
    EXPECT_EQ(alloc->pool_free_count(), 4U);

    auto const st = alloc->staging_stats();
    EXPECT_EQ(st.held_bytes, 0U);
    EXPECT_EQ(st.peak_held_bytes, 2U * blk);
    EXPECT_EQ(st.idle_reclaim_events, 0U);
    EXPECT_EQ(st.pressure_reclaim_events, 1U);
    EXPECT_EQ(st.reclaimed_bytes, 2U * blk);

    // Re-borrow after pressure reclaim, then trigger explicit immediate reclaim (0 ms grace) while
    // pressure is OFF and normal timeout is 10 s.
    alloc->under_pressure.store(false, std::memory_order_release);
    std::array<void*, 3> leased{};
    std::exception_ptr err;
    ASSERT_EQ(part.try_allocate(leased, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
    part.release_blocks(leased);
    part.note_staging_idle(kd::DynamicStagingPartition::clock::now());
    EXPECT_EQ(alloc->held_bytes(), 3U * blk);

    part.request_immediate_reclaim();
    EXPECT_TRUE(part.reclaim_requested());
    auto const rem_now = part.time_until_reclaim(kd::DynamicStagingPartition::clock::now());
    ASSERT_TRUE(rem_now.has_value());
    EXPECT_EQ(*rem_now, std::chrono::nanoseconds{0});
    EXPECT_TRUE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
    EXPECT_FALSE(part.reclaim_requested());
    EXPECT_EQ(alloc->held_bytes(), 0U);

    auto const st2 = alloc->staging_stats();
    EXPECT_EQ(st2.peak_held_bytes, 3U * blk);
    EXPECT_EQ(st2.idle_reclaim_events, 0U);
    EXPECT_EQ(st2.pressure_reclaim_events, 2U);
    EXPECT_EQ(st2.reclaimed_bytes, 5U * blk);

    // Explicit reclaim overlapping with an active peer stealer must arm the positive 250 us
    // recheck deadline (no 0-ns busy-spin) while keeping `reclaim_requested()` true until drained.
    {
      auto alloc2 = std::make_shared<TestDynamicAllocator>(
        /*total_blocks=*/4U, blk, /*initial_per_reactor=*/2U, std::chrono::seconds{10});
      kx::HostStagingDomainSpec const spec2{kx::HostStagingTransportKind::LOCAL, 0, 2U};
      auto domain2  = kd::DynamicStagingDomain::create(alloc2, spec2, 16U);
      auto& donor   = domain2->partition(0);
      auto& peer    = domain2->partition(1);
      auto const s0 = kd::DynamicStagingPartition::clock::now();
      donor.on_worker_start(s0);
      peer.on_worker_start(s0);

      // Hold a mid-steal pause on donor via steal hook, trigger explicit reclaim on donor, verify
      // time_until_reclaim() honors the positive backoff instead of returning 0 ns.
      static std::mutex g_mu;
      static std::condition_variable g_cv;
      static bool g_paused  = false;
      static bool g_release = false;
      {
        std::lock_guard lock{g_mu};
        g_paused  = false;
        g_release = false;
      }
      ScopedDynamicHooks hooks{kd::DynamicStagingTestHooks{
        .after_steal_detach =
          [](std::size_t donor_idx, std::size_t, bool) noexcept {
            if (donor_idx == 0U) {
              std::unique_lock lock{g_mu};
              g_paused = true;
              g_cv.notify_all();
              EXPECT_TRUE(g_cv.wait_for(lock, std::chrono::seconds{5}, [] { return g_release; }));
            }
          },
      }};

      std::jthread stealer([&] {
        std::array<void*, 3> b{};
        std::exception_ptr e;
        ASSERT_EQ(peer.try_allocate(b, e, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
        peer.release_blocks(b);
      });
      {
        std::unique_lock lock{g_mu};
        ASSERT_TRUE(g_cv.wait_for(lock, std::chrono::seconds{5}, [] { return g_paused; }));
      }

      donor.request_immediate_reclaim();
      auto const before_poll = kd::DynamicStagingPartition::clock::now();
      EXPECT_FALSE(donor.poll_idle_reclaim(/*has_local_staging_demand=*/false));
      EXPECT_TRUE(donor.reclaim_requested());
      EXPECT_FALSE(donor.has_unhandled_reclaim_request());
      auto const rem_backoff = donor.time_until_reclaim(before_poll);
      ASSERT_TRUE(rem_backoff.has_value());
      EXPECT_GE(*rem_backoff, kd::DynamicStagingPartition::k_reclaim_recheck_interval);

      {
        std::lock_guard lock{g_mu};
        g_release = true;
      }
      g_cv.notify_all();
      stealer.join();
      EXPECT_TRUE(donor.poll_idle_reclaim(/*has_local_staging_demand=*/false));
      EXPECT_FALSE(donor.reclaim_requested());
      donor.on_worker_exit();
      peer.on_worker_exit();
      EXPECT_EQ(alloc2->held_bytes(), 0U);
    }

    // Exit clears any late explicit reclaim request cleanly without inflating reclaim counters.
    part.on_worker_exit();
    part.request_immediate_reclaim();
    EXPECT_FALSE(part.reclaim_requested());
    EXPECT_EQ(alloc->staging_stats().pressure_reclaim_events, 2U);
    EXPECT_EQ(alloc->staging_stats().idle_reclaim_events, 0U);
  }
}

TEST(DynamicStagingTest, peer_wait_single_leader_and_reclaim_suppression)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;

  // 1. Cross-partition peer-wait recovers from upstream exhaustion when sibling partitions hold
  //    in-flight blocks, suppresses sibling reclaim while waiting, and prevents multi-block
  //    livelock via single peer-wait leadership.
  {
    auto alloc = std::make_shared<TestDynamicAllocator>(
      /*total_blocks=*/4U, blk, /*initial_per_reactor=*/0U, std::chrono::seconds{10});
    alloc->set_pressure_timeout(std::chrono::milliseconds{1});
    kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::LOCAL, 0, 3U};
    auto domain   = kd::DynamicStagingDomain::create(alloc, spec, 16U);
    auto& p0      = domain->partition(0);
    auto& p1      = domain->partition(1);
    auto& p2      = domain->partition(2);
    auto const t0 = kd::DynamicStagingPartition::clock::now();
    p0.on_worker_start(t0);
    p1.on_worker_start(t0);
    p2.on_worker_start(t0);

    // Exhaust the entire 4-block upstream pool on p2.
    std::array<void*, 4> p2_blocks{};
    std::exception_ptr err;
    ASSERT_EQ(p2.try_allocate(p2_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
    EXPECT_EQ(alloc->pool_free_count(), 0U);

    // p0 needs 4 blocks with 0 local in-use blocks: parks as unique peer-wait leader.
    std::array<void*, 4> p0_blocks{};
    EXPECT_EQ(p0.try_allocate(p0_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::PARK);
    EXPECT_TRUE(p0.is_peer_waiting());
    EXPECT_TRUE(p0.is_parked());
    EXPECT_TRUE(domain->has_peer_waiters());
    auto const rem0 = p0.time_until_peer_wait_recheck(kd::DynamicStagingPartition::clock::now());
    ASSERT_TRUE(rem0.has_value());
    EXPECT_LE(*rem0, kd::DynamicStagingPartition::k_peer_wait_recheck_interval);

    // p1 also needs 4 blocks: enters non-leader peer-wait without holding any blocks privately.
    std::array<void*, 4> p1_blocks{};
    EXPECT_EQ(p1.try_allocate(p1_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::PARK);
    EXPECT_TRUE(p1.is_peer_waiting());

    // p2 releases 2 of its 4 blocks one at a time; p0 (leader) accumulates them in `_reserved_head`
    // while p1 (non-leader) cannot hoard them.
    p2.release_blocks(std::span<void* const>{p2_blocks.data(), 2U});
    std::this_thread::sleep_for(kd::DynamicStagingPartition::k_peer_wait_recheck_interval);
    EXPECT_EQ(p0.try_allocate(p0_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::PARK);
    EXPECT_EQ(p0.reserved_blocks(), 2U);

    // p2 releases the final 2 blocks and receives an explicit reclaim request while p0/p1 are
    // waiting: sibling reclaim MUST be suppressed so blocks stay stealable instead of returning to
    // the exhausted upstream pool.
    p2.release_blocks(std::span<void* const>{p2_blocks.data() + 2U, 2U});
    p2.note_staging_idle(kd::DynamicStagingPartition::clock::now());
    alloc->under_pressure.store(true, std::memory_order_release);
    p2.request_immediate_reclaim();
    EXPECT_FALSE(p2.poll_idle_reclaim(/*has_local_staging_demand=*/false));
    EXPECT_FALSE(p2.reclaim_requested());
    EXPECT_EQ(alloc->held_bytes(), 4U * blk);
    // An expired idle/pressure deadline on a suppressed sibling must yield a positive recheck
    // interval instead of 0 ns so the idle sibling does not busy-spin while a peer waits.
    auto const rem_suppressed =
      p2.time_until_reclaim(kd::DynamicStagingPartition::clock::now() + std::chrono::seconds{20});
    ASSERT_TRUE(rem_suppressed.has_value());
    EXPECT_EQ(*rem_suppressed,
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                kd::DynamicStagingPartition::k_peer_wait_recheck_interval));

    // p1 (non-leader) runs first: grabs 2 blocks from p2, falls short of 4, and returns them to its
    // stealable `_free_head` (reserved_blocks stays 0 -> deadlock-free).
    EXPECT_EQ(p1.try_allocate(p1_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::PARK);
    EXPECT_EQ(p1.reserved_blocks(), 0U);

    // p0 (leader) combines its 2 reserved blocks + 2 blocks from p1 -> OK and releases leadership.
    ASSERT_EQ(p0.try_allocate(p0_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
    EXPECT_FALSE(p0.is_peer_waiting());
    EXPECT_EQ(p0.reserved_blocks(), 0U);
    EXPECT_TRUE(domain->has_peer_waiters());  // p1 still waiting

    // p0 releases all 4 blocks; p1 now acquires all 4 -> OK and domain has 0 peer waiters.
    p0.release_blocks(p0_blocks);
    ASSERT_EQ(p1.try_allocate(p1_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
    EXPECT_FALSE(p1.is_peer_waiting());
    EXPECT_FALSE(domain->has_peer_waiters());

    // Now that peer waiters drained, normal pressure reclaim works on p1.
    p1.release_blocks(p1_blocks);
    p1.note_staging_idle(kd::DynamicStagingPartition::clock::now());
    std::this_thread::sleep_for(std::chrono::milliseconds{5});
    EXPECT_TRUE(p1.poll_idle_reclaim(/*has_local_staging_demand=*/false));
    EXPECT_EQ(alloc->held_bytes(), 0U);

    // 2. Zero domain-wide supply MUST still fail immediately with deterministic EXHAUSTED.
    std::array<void*, 5> oversized{};
    EXPECT_EQ(p0.try_allocate(oversized, err, nullptr, nullptr),
              kd::DynamicAllocOutcome::EXHAUSTED);
    EXPECT_NE(err, nullptr);
    EXPECT_FALSE(p0.is_peer_waiting());
    EXPECT_FALSE(domain->has_peer_waiters());

    // 3. Canceling a peer-waiting leader releases leadership and clears peer-waiters cleanly.
    std::array<void*, 4> all_blocks{};
    ASSERT_EQ(p2.try_allocate(all_blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
    std::array<void*, 2> p0_two{};
    EXPECT_EQ(p0.try_allocate(p0_two, err, nullptr, nullptr), kd::DynamicAllocOutcome::PARK);
    EXPECT_TRUE(p0.is_peer_waiting());
    EXPECT_TRUE(domain->has_peer_waiters());
    p0.cancel_parked_head();
    EXPECT_FALSE(p0.is_peer_waiting());
    EXPECT_FALSE(domain->has_peer_waiters());
    p2.release_blocks(all_blocks);

    p0.on_worker_exit();
    p1.on_worker_exit();
    p2.on_worker_exit();
    EXPECT_EQ(alloc->held_bytes(), 0U);
  }
}

TEST(DynamicStagingTest, active_partition_trims_free_head_under_pressure_with_throttling)
{
  if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  ScopedPrimaryContext primary{0};
  constexpr std::size_t blk = 64UL << 10;
  auto alloc                = std::make_shared<TestDynamicAllocator>(
    /*total_blocks=*/8U, blk, /*initial_per_reactor=*/0U, std::chrono::seconds{10});
  alloc->set_pressure_timeout(std::chrono::milliseconds{25});

  kx::HostStagingDomainSpec const spec{kx::HostStagingTransportKind::HTTP, 0, 1U};
  auto domain = kd::DynamicStagingDomain::create(alloc, spec, 8U);
  auto& part  = domain->partition(0U);
  part.on_worker_start(kd::DynamicStagingPartition::clock::now());

  std::array<void*, 6> blocks{};
  std::exception_ptr err;
  ASSERT_EQ(part.try_allocate(blocks, err, nullptr, nullptr), kd::DynamicAllocOutcome::OK);
  EXPECT_EQ(alloc->held_bytes(), 6U * blk);

  // Release 4 of 6 blocks (2 remain actively in use -> partition is active).
  part.release_blocks(std::span<void* const>{blocks.data(), 4U});
  EXPECT_EQ(part.in_use_blocks(), 2U);

  // Without pressure, active partition MUST keep all 4 free blocks cached.
  EXPECT_FALSE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
  EXPECT_EQ(alloc->held_bytes(), 6U * blk);

  // Under pressure, active partition trims the 4 idle blocks on `_free_head` while keeping the 2
  // in-use blocks untouched and preserving `_needs_reclaim`.
  alloc->under_pressure.store(true, std::memory_order_release);
  EXPECT_TRUE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
  EXPECT_EQ(alloc->held_bytes(), 2U * blk);
  EXPECT_EQ(part.in_use_blocks(), 2U);
  EXPECT_EQ(alloc->staging_stats().pressure_reclaim_events, 1U);
  EXPECT_EQ(alloc->staging_stats().reclaimed_bytes, 4U * blk);

  // Release 1 more block immediately: throttled within pressure_idle_timeout (25 ms) so rapid
  // completions under sustained pressure do not thrash the upstream allocator.
  part.release_blocks(std::span<void* const>{blocks.data() + 4U, 1U});
  EXPECT_FALSE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
  EXPECT_EQ(alloc->held_bytes(), 2U * blk);

  // After pressure_idle_timeout elapses, the next poll trims the newly released block.
  std::this_thread::sleep_for(std::chrono::milliseconds{35});
  EXPECT_TRUE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
  EXPECT_EQ(alloc->held_bytes(), 1U * blk);
  EXPECT_EQ(part.in_use_blocks(), 1U);

  // Releasing the final block transitions cleanly to true idle and reclaims it too.
  part.release_blocks(std::span<void* const>{blocks.data() + 5U, 1U});
  part.note_staging_idle(kd::DynamicStagingPartition::clock::now());
  std::this_thread::sleep_for(std::chrono::milliseconds{35});
  EXPECT_TRUE(part.poll_idle_reclaim(/*has_local_staging_demand=*/false));
  EXPECT_EQ(alloc->held_bytes(), 0U);

  part.on_worker_exit();
}
