/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Hot-path heap-allocation regression tests for GPU staged reads (1/16/64 slices), pinned
// dual-target reads (contiguous & scatter host_chunks + device_range), grouped & ungrouped
// workers, and lazy unstarted sender 0-CUDA guarantee.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <span>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>
#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

#if defined(__has_feature)
#define KVIKIO_HAS_ASAN __has_feature(address_sanitizer)
#define KVIKIO_HAS_TSAN __has_feature(thread_sanitizer)
#else
#define KVIKIO_HAS_ASAN 0
#define KVIKIO_HAS_TSAN 0
#endif

#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && \
  !KVIKIO_HAS_ASAN && !KVIKIO_HAS_TSAN
#define KVIKIO_ENABLE_ALLOC_HOOK 1
#else
#define KVIKIO_ENABLE_ALLOC_HOOK 0
#endif

namespace {

std::atomic<bool> g_counting{false};
std::atomic<std::size_t> g_allocations{0};

#if KVIKIO_ENABLE_ALLOC_HOOK
void* counted_alloc(std::size_t size, std::size_t alignment = 0)
{
  if (g_counting.load(std::memory_order_relaxed)) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (size == 0) { size = 1; }
  void* ptr = alignment > alignof(std::max_align_t)
                ? std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment)
                : std::malloc(size);
  if (ptr == nullptr) { throw std::bad_alloc{}; }
  return ptr;
}
#endif

}  // namespace

#if KVIKIO_ENABLE_ALLOC_HOOK
void* operator new(std::size_t size) { return counted_alloc(size); }
void* operator new[](std::size_t size) { return counted_alloc(size); }
void* operator new(std::size_t size, std::align_val_t align)
{
  return counted_alloc(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align)
{
  return counted_alloc(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted_alloc(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted_alloc(size);
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::nothrow_t const&) noexcept { std::free(p); }
void operator delete[](void* p, std::nothrow_t const&) noexcept { std::free(p); }
#endif

namespace {

namespace kx = kvikio::experimental;

using kvikio::test::copy_device_elsewhere;
using kvikio::test::ExternalStagingSlab;
using kvikio::test::fill_device_sync;
using kvikio::test::has_cuda_gpu;
using kvikio::test::holds_pattern;
using kvikio::test::PatternFile;
using kvikio::test::ScopedCudaFault;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedMemcpyBatchAsyncFault;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;

/// Zero-allocation stack-resident stdexec receiver for measuring hot-path `connect` + `start`.
struct StackBytesReceiver {
  using receiver_concept = stdexec::receiver_t;

  std::atomic<int>* state;
  std::size_t* value;

  void set_value(std::size_t bytes) && noexcept
  {
    *value = bytes;
    state->store(1, std::memory_order_release);
  }
  void set_error(std::exception_ptr) && noexcept { state->store(2, std::memory_order_release); }
  void set_stopped() && noexcept { state->store(3, std::memory_order_release); }
};

[[nodiscard]] std::size_t run_zero_alloc_read(kx::BytesSender sender, int& out_state)
{
  std::atomic<int> state{0};
  std::size_t value = 0;
  auto op           = stdexec::connect(std::move(sender), StackBytesReceiver{&state, &value});
  stdexec::start(op);
  while (state.load(std::memory_order_acquire) == 0) {
    std::this_thread::yield();
  }
  out_state = state.load(std::memory_order_relaxed);
  return value;
}

class IoGpuAllocTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
    if constexpr (!KVIKIO_ENABLE_ALLOC_HOOK) {
      GTEST_SKIP() << "allocation counting requires an optimized non-sanitizer build";
    }
  }
};

class IoGpuAllocLifetimeTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  }
};

}  // namespace

TEST_F(IoGpuAllocTest, pure_device_1_16_and_64_slice_reads_perform_zero_heap_allocations)
{
  ScopedPrimaryContext primary{0};
  ScopedStream stream;

  constexpr std::size_t blk_bytes  = 256UL << 10;
  constexpr std::size_t total_size = 64U * blk_bytes;  // 16 MiB
  PatternFile file{total_size};

  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = blk_bytes;
  opts.host_staging.budget_bytes = 64U * blk_bytes;
  kx::IoContext ctx{opts};
  auto obj = ctx.open(file.path());

  ScopedDeviceBuffer dev_buf{total_size};
  kx::ReadOptions ropts;
  ropts.device_id = 0;
  ropts.stream    = stream.stream;

  // Pre-build 64 slices once (outside counting window).
  std::array<kx::ReadSlice, 64> slices{};
  for (std::size_t i = 0; i < 64; ++i) {
    slices[i] = kx::ReadSlice{{i * blk_bytes, blk_bytes},
                              nullptr,
                              {},
                              static_cast<std::uint8_t*>(dev_buf.data()) + i * blk_bytes,
                              i};
  }

  ScopedMemcpyBatchAsyncFault batch_counter;

  for (std::size_t const n : {std::size_t{1}, std::size_t{16}, std::size_t{64}}) {
    SCOPED_TRACE(n);
    ropts.device_id = n == 1 ? -1 : 0;
    std::span<kx::ReadSlice const> const view{slices.data(), n};
    g_allocations.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_release);
    int st           = 0;
    auto const bytes = run_zero_alloc_read(ctx.batch_read(obj, view, ropts), st);
    g_counting.store(false, std::memory_order_release);

    EXPECT_EQ(st, 1);
    EXPECT_EQ(bytes, n * blk_bytes);
    EXPECT_EQ(g_allocations.load(std::memory_order_relaxed), 0U);
  }

#if CUDA_VERSION >= 12080
  if (batch_counter.has_batch_api()) {
    EXPECT_GE(batch_counter.script.total_calls.load(std::memory_order_relaxed), 3U);
  }
#endif

  auto const host_copy = copy_device_elsewhere(dev_buf.data(), total_size);
  EXPECT_TRUE(holds_pattern(host_copy.data(), 0, total_size));
}

TEST_F(IoGpuAllocTest, pinned_dual_target_and_grouped_worker_perform_zero_heap_allocations)
{
  ScopedPrimaryContext primary{0};
  ScopedStream stream;

  constexpr std::size_t blk_bytes  = 64UL << 10;
  constexpr std::size_t slice_size = 4U * blk_bytes;
  PatternFile file{slice_size};
  ExternalStagingSlab slab{4, blk_bytes};

  kx::IoContextOptions opts;
  kx::ReactorGroup group{0};
  group.num_read_reactors = 1;
  group.host_staging      = slab.options();
  opts.reactor_groups     = {std::move(group)};
  kx::IoContext ctx{opts};
  auto obj = ctx.open(file.path());

  ScopedPinnedBuffer host_buf{slice_size, 0xEE};
  ScopedDeviceBuffer dev_buf{slice_size};
  std::array<kx::HostChunk, 4> chunks{};
  for (std::size_t i = 0; i < 4; ++i) {
    chunks[i] = kx::HostChunk{{i * blk_bytes, blk_bytes}, host_buf.data() + i * blk_bytes, i};
  }

  std::atomic<std::size_t> ready_host{0};
  std::atomic<std::size_t> ready_dev{0};
  struct ReadyCounts {
    std::atomic<std::size_t>* host;
    std::atomic<std::size_t>* dev;
  } counts{&ready_host, &ready_dev};

  kx::ReadOptions ropts;
  ropts.device_id = 0;
  ropts.stream    = stream.stream;
  auto const cb =
    kx::ReadyChunkCallback{[](std::span<kx::ReadyChunk const> batch, void* user) noexcept {
                             auto* c = static_cast<ReadyCounts*>(user);
                             for (auto const& rc : batch) {
                               if (rc.memory_kind == kx::MemoryKind::HOST) {
                                 c->host->fetch_add(1, std::memory_order_relaxed);
                               } else {
                                 c->dev->fetch_add(1, std::memory_order_relaxed);
                               }
                             }
                           },
                           &counts};

  // Dual-target scatter host_chunks with strict subrange device_range.
  std::array<kx::ReadSlice, 1> const scatter_dual{kx::ReadSlice{
    {0, slice_size}, nullptr, chunks, dev_buf.data(), 42, kx::ByteRange{blk_bytes, 2 * blk_bytes}}};
  // Dual-target contiguous host_buffer.
  std::array<kx::ReadSlice, 1> const contig_dual{
    kx::ReadSlice{{0, slice_size}, host_buf.data(), {}, dev_buf.data(), 43}};

  ropts.priority = kx::IoPriority::LOW;

  // Measure scatter dual-target (named stream) + contiguous dual-target (default legacy stream).
  for (bool const use_legacy : {false, true}) {
    ropts.stream = use_legacy ? CU_STREAM_LEGACY : stream.stream;
    ready_host.store(0, std::memory_order_relaxed);
    ready_dev.store(0, std::memory_order_relaxed);
    fill_device_sync(dev_buf.data(), slice_size, 0xCC);

    auto const& slices = use_legacy ? contig_dual : scatter_dual;
    g_allocations.store(0, std::memory_order_relaxed);
    g_counting.store(true, std::memory_order_release);
    int st           = 0;
    auto const bytes = run_zero_alloc_read(ctx.batch_read(obj, slices, ropts, cb), st);
    g_counting.store(false, std::memory_order_release);

    EXPECT_EQ(st, 1);
    EXPECT_EQ(bytes, slice_size);
    EXPECT_EQ(g_allocations.load(std::memory_order_relaxed), 0U);
    EXPECT_EQ(ready_dev.load(std::memory_order_relaxed), 1U);
    EXPECT_EQ(ready_host.load(std::memory_order_relaxed), use_legacy ? 1U : 4U);
  }

  auto const dev_copy = copy_device_elsewhere(dev_buf.data(), slice_size);
  EXPECT_TRUE(holds_pattern(dev_copy.data(), 0, slice_size));
  EXPECT_TRUE(holds_pattern(host_buf.data(), 0, slice_size));
}

TEST_F(IoGpuAllocLifetimeTest, unstarted_lazy_device_sender_performs_zero_cuda_calls)
{
  ScopedPrimaryContext primary{0};

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{blk};
  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = 1;
  opts.host_staging.block_bytes  = blk;
  opts.host_staging.budget_bytes = blk;
  kx::IoContext ctx{opts};
  auto obj = ctx.open(file.path());

  ScopedDeviceBuffer dev_buf{blk};
  kx::ReadSlice const slice{{0, blk}, nullptr, {}, dev_buf.data()};
  kx::ReadOptions ropts;
  ScopedStream stream;
  ropts.device_id = -1;
  ropts.stream    = stream.stream;

  ScopedCudaFault<&kvikio::cudaAPI::Init> init_cnt;
  ScopedCudaFault<&kvikio::cudaAPI::PointerGetAttribute> ptr_cnt;
  ScopedCudaFault<&kvikio::cudaAPI::CtxGetCurrent> ctx_cnt;
  ScopedCudaFault<&kvikio::cudaAPI::StreamGetCtx> stream_cnt;
  ScopedCudaFault<&kvikio::cudaAPI::StreamIsCapturing> capture_cnt;

  {
    std::atomic<int> state{0};
    std::size_t val = 0;
    auto sender     = ctx.read(obj, slice, ropts);
    auto op         = stdexec::connect(std::move(sender), StackBytesReceiver{&state, &val});
    (void)op;
  }

  EXPECT_EQ(init_cnt.script.total_calls.load(), 0U);
  EXPECT_EQ(ptr_cnt.script.total_calls.load(), 0U);
  EXPECT_EQ(ctx_cnt.script.total_calls.load(), 0U);
  EXPECT_EQ(stream_cnt.script.total_calls.load(), 0U);
  EXPECT_EQ(capture_cnt.script.total_calls.load(), 0U);
}
