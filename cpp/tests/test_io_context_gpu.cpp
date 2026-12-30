/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Black-box public-API GPU tests for kvikio::experimental::IoContext across libkvikio.so:
// pure-device reads, pinned dual-target reads (contiguous + scatter host_chunks + capacity +
// device_range), pageable dual-target fail-fast, stream ordering / PTDS ENOTSUP / non-primary
// rejection / stream capture rejection, device_id auto-resolution, per-GPU reactor_groups,
// graceful close() H2D drain, stop_token cancellation, truncation, and multi-GPU routing.

#include <unistd.h>
#ifdef KVIKIO_IO_URING_HTTP_FOUND
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#ifdef KVIKIO_IO_URING_HTTP_FOUND
#include <cstdio>
#include <cstring>
#include <string>
#include <string_view>
#endif
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>
#include <stdexec/execution.hpp>

#ifdef KVIKIO_IO_URING_HTTP_FOUND
#include <kvikio/experimental/http_options.hpp>
#endif
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "utils/cuda_fault_injection.hpp"
#include "utils/gpu_test_utils.hpp"
#include "utils/io_test_utils.hpp"

namespace {

namespace kx = kvikio::experimental;

using kvikio::test::AlignedBuffer;
using kvikio::test::copy_device_elsewhere;
using kvikio::test::cuda_gpu_count;
using kvikio::test::ExternalStagingSlab;
using kvikio::test::extract_cuda_error;
using kvikio::test::fill_device_async;
using kvikio::test::fill_device_sync;
using kvikio::test::has_cuda_gpu;
using kvikio::test::holds_pattern;
using kvikio::test::PatternFile;
using kvikio::test::ScopedCudaFault;
using kvikio::test::ScopedDeviceBuffer;
using kvikio::test::ScopedNonPrimaryContext;
using kvikio::test::ScopedPinnedBuffer;
using kvikio::test::ScopedPrimaryContext;
using kvikio::test::ScopedStream;
using kvikio::test::ScopedStreamCapture;
using kvikio::test::StreamGate;
using kvikio::test::throws_system_error;
using kvikio::test::wait_for;
using kvikio::test::wait_until;

struct ReadyCollector {
  std::mutex mutex;
  std::vector<kx::ReadyChunk> chunks;
  std::vector<std::size_t> batch_sizes;

  kx::ReadyChunkCallback callback() noexcept
  {
    return kx::ReadyChunkCallback{[](std::span<kx::ReadyChunk const> batch, void* user) noexcept {
                                    auto* self = static_cast<ReadyCollector*>(user);
                                    std::lock_guard lock(self->mutex);
                                    self->batch_sizes.push_back(batch.size());
                                    self->chunks.insert(
                                      self->chunks.end(), batch.begin(), batch.end());
                                  },
                                  this};
  }

  [[nodiscard]] std::size_t count(kx::MemoryKind kind)
  {
    std::lock_guard lock(mutex);
    return static_cast<std::size_t>(std::count_if(
      chunks.begin(), chunks.end(), [kind](auto const& c) { return c.memory_kind == kind; }));
  }
};

[[nodiscard]] kx::IoContextOptions make_staged_options(std::size_t num_reactors = 1,
                                                       std::size_t block_bytes  = 64UL << 10,
                                                       std::size_t blocks_each  = 4)
{
  kx::IoContextOptions opts;
  opts.io_uring.num_reactors     = num_reactors;
  opts.host_staging.block_bytes  = block_bytes;
  opts.host_staging.budget_bytes = blocks_each * block_bytes;
  return opts;
}

class IoContextGpuTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
  }
};

}  // namespace

TEST_F(IoContextGpuTest, pure_device_reads_aligned_unaligned_multiblock_and_empty)
{
  ScopedPrimaryContext primary{0};
  ScopedStream stream;

  constexpr std::size_t file_size = (2UL << 20) + 12345;
  PatternFile file{file_size};
  auto const opts = make_staged_options(/*num_reactors=*/2, /*block_bytes=*/64UL << 10, 4);
  kx::IoContext ctx{opts};
  EXPECT_EQ(ctx.host_staging_bytes(), kx::IoContext::planned_host_staging_bytes(opts));
  auto obj = ctx.open(file.path());

  kx::ReadOptions ropts;
  ropts.device_id = 0;
  ropts.stream    = stream.stream;

  // 1. Unaligned small slice exercising O_DIRECT head+tail staging padding.
  {
    constexpr std::size_t off = 137;
    constexpr std::size_t len = 10'003;
    ScopedDeviceBuffer dev{len};
    fill_device_sync(dev.data(), len, 0xCC);
    auto const out =
      wait_for(ctx.read(obj, kx::ReadSlice{{off, len}, nullptr, {}, dev.data()}, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, len);
    auto const host = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(holds_pattern(host.data(), off, len));
  }

  // 2. Full multi-MiB EOF-ending read spanning many staging rounds + ReadyChunk DEVICE callback.
  {
    ScopedDeviceBuffer dev{file_size};
    fill_device_sync(dev.data(), file_size, 0xCC);
    ReadyCollector ready;
    std::array<kx::ReadSlice, 1> const batch{
      kx::ReadSlice{{0, file_size}, nullptr, {}, dev.data(), 77}};
    auto const out = wait_for(ctx.batch_read(obj, batch, ropts, ready.callback()));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, file_size);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 1U);
    EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 0U);
    ASSERT_EQ(ready.chunks.size(), 1U);
    EXPECT_EQ(ready.chunks[0].id, 77U);
    EXPECT_EQ(ready.chunks[0].range, (kx::ByteRange{0, file_size}));
    auto const host = copy_device_elsewhere(dev.data(), file_size);
    EXPECT_TRUE(holds_pattern(host.data(), 0, file_size));
  }

  // 3. Zero-byte device slice completes immediately with 0 bytes.
  {
    ScopedDeviceBuffer dev{64};
    auto const out = wait_for(ctx.read(obj, kx::ReadSlice{{0, 0}, nullptr, {}, dev.data()}, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, 0U);
  }
}

TEST_F(IoContextGpuTest, pinned_dual_target_contiguous_scatter_device_range_and_capacity)
{
  ScopedPrimaryContext primary{0};
  ScopedStream stream;

  constexpr std::size_t c2_len    = 10'000;
  constexpr std::size_t file_size = (128UL << 10) + c2_len;
  PatternFile file{file_size};
  kx::IoContext ctx{make_staged_options(2, 64UL << 10, 4)};
  auto obj = ctx.open(file.path());

  // Slice 0: contiguous pinned dual-target with strict subrange device_range.
  ScopedPinnedBuffer contig_host{64UL << 10, 0xEE};
  ScopedDeviceBuffer contig_dev{20'000};
  fill_device_sync(contig_dev.data(), 20'000, 0xCC);
  kx::ByteRange const contig_dev_rng{10'000, 20'000};

  // Slice 1: scatter pinned host_chunks (last chunk uses capacity > range.size for tail padding)
  //          with device_range spanning across chunk boundaries.
  constexpr std::size_t c0_len = 32UL << 10;
  constexpr std::size_t c1_len = 32UL << 10;
  constexpr std::size_t c2_cap = 16UL << 10;
  ScopedPinnedBuffer sc0{c0_len, 0xEE};
  ScopedPinnedBuffer sc1{c1_len, 0xEE};
  ScopedPinnedBuffer sc2{c2_cap, 0xEE};
  std::array<kx::HostChunk, 3> const chunks{
    kx::HostChunk{{64UL << 10, c0_len}, sc0.data(), 101},
    kx::HostChunk{{96UL << 10, c1_len}, sc1.data(), 102},
    kx::HostChunk{{128UL << 10, c2_len}, sc2.data(), 103, c2_cap},
  };
  kx::ByteRange const scatter_dev_rng{(64UL << 10) + 20'000, 50'000};
  ScopedDeviceBuffer scatter_dev{scatter_dev_rng.size};
  fill_device_sync(scatter_dev.data(), scatter_dev_rng.size, 0xCC);

  // Slice 2: host-only pageable slice mixed in the same batch_read.
  AlignedBuffer host_only{8192, 0xEE};

  std::array<kx::ReadSlice, 3> const slices{
    kx::ReadSlice{{0, 64UL << 10}, contig_host.data(), {}, contig_dev.data(), 1, contig_dev_rng},
    kx::ReadSlice{{64UL << 10, c0_len + c1_len + c2_len},
                  nullptr,
                  chunks,
                  scatter_dev.data(),
                  2,
                  scatter_dev_rng},
    kx::ReadSlice{{48UL << 10, 8192}, host_only.data(), {}, nullptr, 3},
  };

  ReadyCollector ready;
  kx::ReadOptions ropts;
  ropts.device_id = 0;
  ropts.stream    = stream.stream;

  auto const out = wait_for(ctx.batch_read(obj, slices, ropts, ready.callback()));
  ASSERT_TRUE(out.succeeded()) << out.what();
  EXPECT_EQ(*out.value, (64UL << 10) + (c0_len + c1_len + c2_len) + 8192);

  EXPECT_TRUE(holds_pattern(contig_host.data(), 0, 64UL << 10));
  EXPECT_TRUE(holds_pattern(sc0.data(), 64UL << 10, c0_len));
  EXPECT_TRUE(holds_pattern(sc1.data(), 96UL << 10, c1_len));
  EXPECT_TRUE(holds_pattern(sc2.data(), 128UL << 10, c2_len));
  EXPECT_TRUE(holds_pattern(host_only.data(), 48UL << 10, 8192));

  auto const cdev_host = copy_device_elsewhere(contig_dev.data(), contig_dev_rng.size);
  EXPECT_TRUE(holds_pattern(cdev_host.data(), contig_dev_rng.offset, contig_dev_rng.size));
  auto const sdev_host = copy_device_elsewhere(scatter_dev.data(), scatter_dev_rng.size);
  EXPECT_TRUE(holds_pattern(sdev_host.data(), scatter_dev_rng.offset, scatter_dev_rng.size));

  EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 2U);
  EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 5U);  // 1 contig + 3 scatter + 1 host-only
}

TEST_F(IoContextGpuTest, pageable_dual_target_fails_fast_preserving_valid_host_and_untouched_device)
{
  ScopedPrimaryContext primary{0};
  ScopedStream stream;

  constexpr std::size_t len = 16UL << 10;
  PatternFile file{len};
  kx::IoContext ctx{make_staged_options(1, 64UL << 10, 2)};
  auto obj = ctx.open(file.path());

  kx::ReadOptions ropts;
  ropts.device_id = 0;
  ropts.stream    = stream.stream;

  // 1. Contiguous pageable host_buffer + device_buffer -> std::invalid_argument.
  {
    AlignedBuffer pageable{len, 0xEE};
    ScopedDeviceBuffer dev{len};
    fill_device_sync(dev.data(), len, 0xAB);
    ReadyCollector ready;
    std::array<kx::ReadSlice, 1> const batch{
      kx::ReadSlice{{0, len}, pageable.data(), {}, dev.data(), 10}};

    auto const out = wait_for(ctx.batch_read(obj, batch, ropts, ready.callback()));
    ASSERT_EQ(out.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_THROW(std::rethrow_exception(out.error), std::invalid_argument);
    EXPECT_TRUE(holds_pattern(pageable.data(), 0, len));
    EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 1U);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 0U);
    auto const dev_bytes = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(
      std::all_of(dev_bytes.begin(), dev_bytes.end(), [](std::uint8_t b) { return b == 0xAB; }));
  }

  // 2. Scatter host_chunks with one pageable chunk inside device_range -> std::invalid_argument.
  {
    ScopedPinnedBuffer pinned{8192, 0xEE};
    AlignedBuffer pageable{8192, 0xEE};
    ScopedDeviceBuffer dev{len};
    fill_device_sync(dev.data(), len, 0xCD);
    std::array<kx::HostChunk, 2> const chunks{
      kx::HostChunk{{0, 8192}, pinned.data(), 1},
      kx::HostChunk{{8192, 8192}, pageable.data(), 2},
    };
    ReadyCollector ready;
    std::array<kx::ReadSlice, 1> const batch{
      kx::ReadSlice{{0, len}, nullptr, chunks, dev.data(), 11}};

    auto const out = wait_for(ctx.batch_read(obj, batch, ropts, ready.callback()));
    ASSERT_EQ(out.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_THROW(std::rethrow_exception(out.error), std::invalid_argument);
    EXPECT_TRUE(holds_pattern(pinned.data(), 0, 8192));
    EXPECT_TRUE(holds_pattern(pageable.data(), 8192, 8192));
    EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 2U);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 0U);
    auto const dev_bytes = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(
      std::all_of(dev_bytes.begin(), dev_bytes.end(), [](std::uint8_t b) { return b == 0xCD; }));
  }
}

TEST_F(IoContextGpuTest, stream_ordering_ptds_non_primary_and_capture_contracts)
{
  ScopedPrimaryContext primary{0};

  constexpr std::size_t len = 32UL << 10;
  PatternFile file{len};
  kx::IoContext ctx{make_staged_options(1, 64UL << 10, 2)};
  auto obj = ctx.open(file.path());
  ScopedDeviceBuffer dev{len};

  // 1. Named stream ordering: prior StreamGate + memset must execute before H2D.
  {
    ScopedStream stream;
    StreamGate gate;
    gate.enqueue_on(stream.stream);
    fill_device_async(dev.data(), len, 0x55, stream.stream);

    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    std::atomic<bool> done{false};
    kvikio::test::Outcome<std::size_t> outcome;
    std::jthread reader([&] {
      outcome = wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, nullptr, {}, dev.data()}, ropts));
      done.store(true, std::memory_order_release);
    });
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard() { gate.release(); }
    } gate_guard{gate};

    ASSERT_TRUE(gate.wait_entered());
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_FALSE(done.load(std::memory_order_acquire));

    gate.release();
    reader.join();
    ASSERT_TRUE(outcome.succeeded()) << outcome.what();
    auto const host = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(holds_pattern(host.data(), 0, len));
  }

  // 2. Default streams (`nullptr` and `CU_STREAM_LEGACY`) succeed cleanly.
  for (CUstream const s : {static_cast<CUstream>(nullptr), CU_STREAM_LEGACY}) {
    fill_device_sync(dev.data(), len, 0xCC);
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = s;
    auto const out =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, nullptr, {}, dev.data()}, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    auto const host = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(holds_pattern(host.data(), 0, len));
  }

  // 3. `CU_STREAM_PER_THREAD` throws ENOTSUP synchronously for device reads (and is ignored for
  //    pure-host reads).
  {
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = CU_STREAM_PER_THREAD;
    kx::ReadSlice const dev_slice{{0, len}, nullptr, {}, dev.data()};
    std::array<kx::ReadSlice, 1> const dev_span{dev_slice};
    EXPECT_TRUE(throws_system_error([&] { (void)ctx.read(obj, dev_slice, ropts); },
                                    std::errc::not_supported));
    EXPECT_TRUE(throws_system_error([&] { (void)ctx.batch_read(obj, dev_span, ropts); },
                                    std::errc::not_supported));

    AlignedBuffer host_buf{len};
    auto const host_out = wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, host_buf.data()}, ropts));
    ASSERT_TRUE(host_out.succeeded()) << host_out.what();
  }

  // 4. Named stream from a non-primary `cuCtxCreate` context fails with CUDA_ERROR_INVALID_CONTEXT,
  //    and subsequent primary-context reads continue to succeed.
  {
    ScopedNonPrimaryContext non_primary{0};
    ScopedStream bad_stream;
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = bad_stream.stream;

    auto const out =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, nullptr, {}, dev.data()}, ropts));
    ASSERT_EQ(out.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(extract_cuda_error(out.error), CUDA_ERROR_INVALID_CONTEXT);
  }
  {
    ScopedStream good_stream;
    fill_device_sync(dev.data(), len, 0xCC);
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = good_stream.stream;
    auto const out =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, nullptr, {}, dev.data()}, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    auto const host = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(holds_pattern(host.data(), 0, len));
  }

  // 5. Actively capturing stream fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED.
  {
    ScopedStream cap_stream;
    ScopedStreamCapture capture;
    ASSERT_EQ(capture.begin(cap_stream.stream), CUDA_SUCCESS);

    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = cap_stream.stream;
    auto const out =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, nullptr, {}, dev.data()}, ropts));
    ASSERT_EQ(out.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(extract_cuda_error(out.error), CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    EXPECT_EQ(capture.end(), CUDA_SUCCESS);
  }
}

TEST_F(IoContextGpuTest, device_id_auto_resolution_and_reactor_groups_routing)
{
  ScopedPrimaryContext primary{0};
  ScopedStream stream;

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{blk};
  ScopedDeviceBuffer dev{blk};

  // 1. Auto-resolve `device_id = -1` from device_buffer pointer attributes + invalid device error.
  {
    kx::IoContext ctx{make_staged_options(1, blk, 2)};
    auto obj = ctx.open(file.path());

    kx::ReadOptions auto_opts;
    auto_opts.device_id = -1;
    auto_opts.stream    = stream.stream;
    fill_device_sync(dev.data(), blk, 0xCC);
    AlignedBuffer host_only{blk, 0xEE};
    std::array<kx::ReadSlice, 3> const batch{kx::ReadSlice{{0, blk}, host_only.data()},
                                             kx::ReadSlice{{0, 0}, nullptr, {}, dev.data()},
                                             kx::ReadSlice{{0, blk}, nullptr, {}, dev.data()}};
    auto const out = wait_for(ctx.batch_read(obj, batch, auto_opts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    auto const host = copy_device_elsewhere(dev.data(), blk);
    EXPECT_TRUE(holds_pattern(host.data(), 0, blk));

    EXPECT_TRUE(holds_pattern(host_only.data(), 0, blk));

    // A pointer without a fixed ordinal needs the named stream's context at start.
    {
      ScopedCudaFault<&kvikio::cudaAPI::PointerGetAttribute> attr;
      ScopedCudaFault<&kvikio::cudaAPI::StreamGetCtx> get_ctx;
      attr.script.set_error(CUDA_ERROR_INVALID_VALUE, 1);
      get_ctx.script.set_error(CUDA_ERROR_UNKNOWN, 1);
      auto sender = ctx.read(obj, kx::ReadSlice{{0, blk}, nullptr, {}, dev.data()}, auto_opts);
      EXPECT_EQ(attr.script.total_calls.load(), 0U);
      EXPECT_EQ(get_ctx.script.total_calls.load(), 0U);
      auto const failed = wait_for(std::move(sender));
      ASSERT_EQ(failed.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
      EXPECT_EQ(extract_cuda_error(failed.error), CUDA_ERROR_UNKNOWN);
    }

    kx::ReadOptions bad_dev = auto_opts;
    bad_dev.device_id       = 999;
    auto const bad_out =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, blk}, nullptr, {}, dev.data()}, bad_dev));
    ASSERT_EQ(bad_out.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_TRUE(extract_cuda_error(bad_out.error).has_value());
  }

  // 2. Per-GPU reactor_groups with external staging works, and explicit host-only group rejects
  //    device reads on that GPU with ENOTSUP.
  {
    ExternalStagingSlab slab{2, blk};
    kx::IoContextOptions opts;
    kx::ReactorGroup g0{0};
    g0.num_read_reactors = 1;
    g0.host_staging      = slab.options();
    opts.reactor_groups  = {std::move(g0)};

    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), 2 * blk);
    auto obj = ctx.open(file.path());

    fill_device_sync(dev.data(), blk, 0xCC);
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, blk}, nullptr, {}, dev.data()}, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    auto const host = copy_device_elsewhere(dev.data(), blk);
    EXPECT_TRUE(holds_pattern(host.data(), 0, blk));
  }
  {
    kx::IoContextOptions opts;
    kx::ReactorGroup g0{0};
    g0.num_read_reactors = 1;
    g0.host_staging      = kx::HostStagingOptions{};  // explicit host-only group on GPU 0
    opts.reactor_groups  = {std::move(g0)};
    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), 0U);
    auto obj = ctx.open(file.path());

    kx::ReadOptions ropts;
    ropts.device_id = 0;
    EXPECT_TRUE(throws_system_error(
      [&] { (void)ctx.read(obj, kx::ReadSlice{{0, blk}, nullptr, {}, dev.data()}, ropts); },
      std::errc::not_supported));
  }
}

TEST_F(IoContextGpuTest, cuda_fault_warns_before_dma_drains_and_preserves_the_error)
{
  ScopedPrimaryContext primary{0};
  constexpr std::size_t len = 64UL << 10;
  PatternFile file{len};
  ScopedDeviceBuffer dev{len};
  ScopedPinnedBuffer pinned{len, 0xEE};
  std::array<kx::ReadSlice, 1> const batch{kx::ReadSlice{{0, len}, pinned.data(), {}, dev.data()}};

  for (auto const code :
       {CUDA_ERROR_ECC_UNCORRECTABLE, CUDA_ERROR_NO_DEVICE, CUDA_ERROR_INVALID_DEVICE}) {
    SCOPED_TRACE(static_cast<int>(code));
    ScopedStream stream;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> query;
    ScopedCudaFault<&kvikio::cudaAPI::StreamQuery> fallback;
    struct Health {
      std::atomic<int> device{-1};
      std::atomic<CUresult> code{CUDA_SUCCESS};
      std::atomic<unsigned> calls{0};
    } health;
    auto const on_cuda_fault = [](int device, CUresult rc, void* user) noexcept {
      auto& state = *static_cast<Health*>(user);
      state.device.store(device);
      state.code.store(rc);
      state.calls.fetch_add(1);
    };
    auto options = make_staged_options(1, len, 1);
    if (code == CUDA_ERROR_NO_DEVICE) { options.reactor_groups = {kx::ReactorGroup{0}}; }
    kx::IoContext ctx{options, {on_cuda_fault, &health}};
    auto obj = ctx.open(file.path());
    kx::ReadOptions read_options;
    read_options.stream = stream.stream;
    ReadyCollector ready;
    auto sender = ctx.batch_read(obj, batch, read_options, ready.callback());
    EXPECT_EQ(health.calls.load(), 0U);
    // Even on an enqueue failure, release both gates in stream order before Started waits.
    std::optional<kvikio::test::Started<kx::BytesSender>> read_state;
    std::optional<kvikio::test::Started<kx::DoneSender>> close_state;
    StreamGate later;
    StreamGate gate;
    gate.enqueue_on(stream.stream);
    auto& read = read_state.emplace(std::move(sender));

    // The copy event is already recorded. Ordinary NOT_READY polls must stay silent.
    EXPECT_TRUE(wait_until([&] { return query.script.total_calls.load() >= 2; }));
    EXPECT_EQ(health.calls.load(), 0U);
    later.enqueue_on(stream.stream);
    query.script.set_error(code);
    EXPECT_TRUE(wait_until([&] { return fallback.script.total_calls.load() >= 2 || read.done(); }));
    EXPECT_EQ(health.calls.load(), 1U);
    EXPECT_EQ(health.device.load(), 0);
    EXPECT_EQ(health.code.load(), code);
    EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 0U);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 0U);
    auto& closing = close_state.emplace(ctx.close());
    EXPECT_FALSE(read.done());
    EXPECT_FALSE(closing.done());

    // The recorded event can recover before unrelated work later on the same stream completes.
    query.script.clear();
    gate.release();
    EXPECT_TRUE(wait_until([&] { return read.done(); }));
    later.release();
    EXPECT_EQ(extract_cuda_error(read.wait().error), code);
    EXPECT_TRUE(closing.wait().succeeded());
    EXPECT_EQ(health.calls.load(), 1U);
    EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 1U);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 0U);
  }
}

TEST_F(IoContextGpuTest, close_drains_inflight_h2d_and_truncation_suppresses_device)
{
  ScopedPrimaryContext primary{0};

  // 1. close() waits for an already-launched gated H2D copy to finish cleanly.
  {
    constexpr std::size_t len = 32UL << 10;
    PatternFile file{len};
    ScopedDeviceBuffer dev{len};
    fill_device_sync(dev.data(), len, 0xCC);
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_cnt;
    kx::IoContext ctx{make_staged_options(1, 64UL << 10, 2)};
    auto obj = ctx.open(file.path());

    gate.enqueue_on(stream.stream);

    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    kvikio::test::Outcome<std::size_t> read_out;
    std::atomic<bool> read_done{false};
    std::jthread reader([&] {
      read_out = wait_for(ctx.read(obj, kx::ReadSlice{{0, len}, nullptr, {}, dev.data()}, ropts));
      read_done.store(true, std::memory_order_release);
    });
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard() { gate.release(); }
    } gate_guard{gate};

    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_cnt.script.total_calls.load() >= 1U; }));
    EXPECT_FALSE(read_done.load(std::memory_order_acquire));

    std::atomic<bool> close_done{false};
    std::jthread closer([&] {
      (void)wait_for(ctx.close());
      close_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds{25});
    EXPECT_FALSE(close_done.load(std::memory_order_acquire));

    gate.release();
    closer.join();
    reader.join();

    EXPECT_TRUE(read_out.succeeded()) << read_out.what();
    auto const host = copy_device_elsewhere(dev.data(), len);
    EXPECT_TRUE(holds_pattern(host.data(), 0, len));
  }

  // 2. stop_token cancellation on a multi-slice device read settles cleanly (STOPPED or VALUE)
  //    without hanging or leaking, suppressing DEVICE for cancelled slices.
  {
    constexpr std::size_t blk = 64UL << 10;
    PatternFile file{4 * blk};
    ScopedDeviceBuffer dev{4 * blk};
    ScopedStream stream;
    StreamGate gate;
    ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_cnt;
    ReadyCollector ready;
    kx::IoContext ctx{make_staged_options(1, blk, 1)};
    auto obj = ctx.open(file.path());

    gate.enqueue_on(stream.stream);

    std::array<kx::ReadSlice, 4> slices{};
    for (std::size_t i = 0; i < 4; ++i) {
      slices[i] = kx::ReadSlice{
        {i * blk, blk}, nullptr, {}, static_cast<std::uint8_t*>(dev.data()) + i * blk, i + 1};
    }
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    stdexec::inplace_stop_source stop_src;
    kvikio::test::Outcome<std::size_t> out;
    std::jthread reader([&] {
      out = kvikio::test::wait_for_with_stop(ctx.batch_read(obj, slices, ropts, ready.callback()),
                                             stop_src.get_token());
    });
    struct GateGuard {
      StreamGate& gate;
      ~GateGuard() { gate.release(); }
    } gate_guard{gate};

    ASSERT_TRUE(gate.wait_entered());
    ASSERT_TRUE(wait_until([&] { return eq_cnt.script.total_calls.load() >= 1U; }));
    stop_src.request_stop();
    gate.release();
    reader.join();

    EXPECT_TRUE(out.stopped());
    EXPECT_LT(ready.count(kx::MemoryKind::DEVICE), 4U);
  }

  // 3. File truncated after open() -> error, DEVICE suppressed, complete prefix HOST chunks valid.
  {
    constexpr std::size_t chunk_sz = 16UL << 10;
    constexpr std::size_t full_sz  = 4U * chunk_sz;
    PatternFile file{full_sz};
    kx::IoContext ctx{make_staged_options(1, 64UL << 10, 2)};
    auto obj = ctx.open(file.path());

    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(chunk_sz)), 0);

    ScopedPinnedBuffer host_buf{full_sz, 0xEE};
    ScopedDeviceBuffer dev{full_sz};
    std::array<kx::HostChunk, 4> chunks{};
    for (std::size_t i = 0; i < 4; ++i) {
      chunks[i] = kx::HostChunk{{i * chunk_sz, chunk_sz}, host_buf.data() + i * chunk_sz, i};
    }

    ReadyCollector ready;
    ScopedStream stream;
    kx::ReadOptions ropts;
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    std::array<kx::ReadSlice, 1> const batch{
      kx::ReadSlice{{0, full_sz}, nullptr, chunks, dev.data(), 5}};

    auto const out = wait_for(ctx.batch_read(obj, batch, ropts, ready.callback()));
    ASSERT_EQ(out.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 0U);
    EXPECT_EQ(out.error_code(), std::errc::io_error);
    ASSERT_EQ(ready.chunks.size(), 1U);
    auto const& prefix = ready.chunks.front();
    EXPECT_EQ(prefix.memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(prefix.id, chunks.front().id);
    EXPECT_EQ(prefix.data, host_buf.data());
    EXPECT_EQ(prefix.range.offset, 0U);
    EXPECT_EQ(prefix.range.size, chunk_sz);
    EXPECT_TRUE(holds_pattern(host_buf.data(), 0, chunk_sz));
  }
}

TEST_F(IoContextGpuTest, multi_gpu_grouping_auto_routing_and_cross_device_checks)
{
  if (cuda_gpu_count() < 2) { GTEST_SKIP() << "requires at least 2 CUDA GPUs"; }

  constexpr std::size_t blk = 64UL << 10;
  PatternFile file{blk};

  kx::IoContextOptions opts;
  opts.host_staging.block_bytes  = blk;
  opts.host_staging.budget_bytes = 2 * blk;
  kx::ReactorGroup g0{0};
  g0.num_read_reactors = 1;
  kx::ReactorGroup g1{1};
  g1.num_read_reactors = 1;
  opts.reactor_groups  = {std::move(g0), std::move(g1)};
  kx::IoContext ctx{opts};
  auto obj = ctx.open(file.path());

  ScopedPrimaryContext primary1{1};
  ScopedStream stream1;
  ScopedDeviceBuffer dev1{blk};
  fill_device_sync(dev1.data(), blk, 0xCC);

  // Auto-resolve `device_id = -1` routes to GPU 1's group cleanly.
  kx::ReadOptions ropts;
  ropts.device_id = -1;
  ropts.stream    = stream1.stream;
  auto const out =
    wait_for(ctx.read(obj, kx::ReadSlice{{0, blk}, nullptr, {}, dev1.data()}, ropts));
  ASSERT_TRUE(out.succeeded()) << out.what();
  auto const host = copy_device_elsewhere(dev1.data(), blk);
  EXPECT_TRUE(holds_pattern(host.data(), 0, blk));

  // Stream belonging to GPU 0 primary context rejected when targeting GPU 1.
  {
    ScopedPrimaryContext primary0{0};
    ScopedStream stream0;
    kx::ReadOptions mismatch;
    mismatch.device_id = 1;
    mismatch.stream    = stream0.stream;
    auto const bad =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, blk}, nullptr, {}, dev1.data()}, mismatch));
    ASSERT_EQ(bad.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(extract_cuda_error(bad.error), CUDA_ERROR_INVALID_CONTEXT);
  }

  // Portable pinned host buffer allocated under GPU 0 succeeds for a dual-target read on GPU 1.
  // (Under 64-bit Linux UVA, CUDA implicitly shares pinned host allocations across UVA contexts,
  // so `cuMemHostGetFlags` succeeds for non-portable allocations as well; pageable rejection on
  // GPU 1 is verified below.)
  {
    fill_device_sync(dev1.data(), blk, 0xAA);
    std::optional<ScopedPinnedBuffer> portable_gpu0;
    {
      ScopedPrimaryContext primary0{0};
      portable_gpu0.emplace(blk, 0xEE, CU_MEMHOSTALLOC_PORTABLE);
    }
    kx::ReadOptions ropts1;
    ropts1.device_id = 1;
    ropts1.stream    = stream1.stream;
    auto const ok    = wait_for(
      ctx.read(obj, kx::ReadSlice{{0, blk}, portable_gpu0->data(), {}, dev1.data()}, ropts1));
    ASSERT_TRUE(ok.succeeded()) << ok.what();
    EXPECT_EQ(*ok.value, blk);
    EXPECT_TRUE(holds_pattern(portable_gpu0->data(), 0, blk));
    auto const dev1_bytes = copy_device_elsewhere(dev1.data(), blk);
    EXPECT_TRUE(holds_pattern(dev1_bytes.data(), 0, blk));
  }

  // Pageable host buffer is rejected on GPU 1 while leaving GPU 1 device memory untouched.
  {
    AlignedBuffer pageable{blk};
    fill_device_sync(dev1.data(), blk, 0xBB);
    kx::ReadOptions ropts1;
    ropts1.device_id = 1;
    ropts1.stream    = stream1.stream;
    auto const bad =
      wait_for(ctx.read(obj, kx::ReadSlice{{0, blk}, pageable.data(), {}, dev1.data()}, ropts1));
    ASSERT_EQ(bad.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_THROW(std::rethrow_exception(bad.error), std::invalid_argument);
    EXPECT_TRUE(holds_pattern(pageable.data(), 0, blk));
    auto const dev1_bytes = copy_device_elsewhere(dev1.data(), blk);
    EXPECT_TRUE(
      std::all_of(dev1_bytes.begin(), dev1_bytes.end(), [](std::uint8_t b) { return b == 0xBB; }));
  }
}

#ifdef KVIKIO_IO_URING_HTTP_FOUND
namespace {

class MiniHttpRangeServer {
 public:
  explicit MiniHttpRangeServer(std::vector<std::uint8_t> payload) : _payload(std::move(payload))
  {
    _listen_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (_listen_fd < 0) { throw std::runtime_error("socket() failed"); }
    int const one = 1;
    (void)::setsockopt(_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    if (::bind(_listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(_listen_fd);
      throw std::runtime_error("bind() failed");
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(_listen_fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0 ||
        ::listen(_listen_fd, 16) != 0) {
      ::close(_listen_fd);
      throw std::runtime_error("listen() failed");
    }
    _port   = ntohs(addr.sin_port);
    _accept = std::thread([this] { accept_loop(); });
  }

  ~MiniHttpRangeServer()
  {
    _stop.store(true, std::memory_order_release);
    if (_accept.joinable()) { _accept.join(); }
    if (_listen_fd >= 0) {
      ::close(_listen_fd);
      _listen_fd = -1;
    }
    std::vector<std::thread> workers;
    {
      std::lock_guard lock{_mu};
      workers.swap(_workers);
    }
    for (auto& t : workers) {
      if (t.joinable()) { t.join(); }
    }
  }

  [[nodiscard]] std::uint16_t port() const noexcept { return _port; }
  [[nodiscard]] std::size_t get_count() const noexcept
  {
    return _get_count.load(std::memory_order_acquire);
  }

 private:
  static bool send_all(int fd, void const* data, std::size_t n) noexcept
  {
    auto const* p = static_cast<std::uint8_t const*>(data);
    while (n > 0U) {
      ssize_t const w = ::send(fd, p, n, MSG_NOSIGNAL);
      if (w <= 0) { return false; }
      p += static_cast<std::size_t>(w);
      n -= static_cast<std::size_t>(w);
    }
    return true;
  }

  void accept_loop()
  {
    while (!_stop.load(std::memory_order_acquire)) {
      pollfd pfd{_listen_fd, POLLIN, 0};
      int const pr = ::poll(&pfd, 1, 10);
      if (pr <= 0) { continue; }
      int const cfd = ::accept4(_listen_fd, nullptr, nullptr, SOCK_CLOEXEC);
      if (cfd < 0) { continue; }
      std::lock_guard lock{_mu};
      _workers.emplace_back([this, cfd] { handle_client(cfd); });
    }
  }

  void handle_client(int fd)
  {
    std::string buf;
    std::array<char, 4096> tmp{};
    while (!_stop.load(std::memory_order_acquire)) {
      std::size_t hdr_end = buf.find("\r\n\r\n");
      while (hdr_end == std::string::npos) {
        pollfd pfd{fd, POLLIN, 0};
        int const pr = ::poll(&pfd, 1, 10);
        if (pr == 0) {
          if (_stop.load(std::memory_order_acquire)) {
            ::close(fd);
            return;
          }
          continue;
        }
        if (pr < 0) {
          ::close(fd);
          return;
        }
        ssize_t const r = ::recv(fd, tmp.data(), tmp.size(), 0);
        if (r <= 0) {
          ::close(fd);
          return;
        }
        buf.append(tmp.data(), static_cast<std::size_t>(r));
        hdr_end = buf.find("\r\n\r\n");
      }

      std::string const req = buf.substr(0U, hdr_end + 4U);
      buf.erase(0U, hdr_end + 4U);

      bool const is_head = (req.rfind("HEAD ", 0U) == 0U);
      bool const is_get  = (req.rfind("GET ", 0U) == 0U);
      if (!is_head && !is_get) {
        ::close(fd);
        return;
      }

      std::size_t start = 0U;
      std::size_t end   = _payload.empty() ? 0U : (_payload.size() - 1U);
      bool has_range    = false;
      auto const rpos   = req.find("Range: bytes=");
      if (rpos != std::string::npos) {
        unsigned long long s = 0;
        unsigned long long e = 0;
        if (std::sscanf(req.c_str() + rpos + 13U, "%llu-%llu", &s, &e) == 2 && s <= e &&
            e < _payload.size()) {
          start     = static_cast<std::size_t>(s);
          end       = static_cast<std::size_t>(e);
          has_range = true;
        }
      }

      std::size_t const body_len = has_range ? (end - start + 1U) : _payload.size();
      std::string resp;
      if (is_get) { _get_count.fetch_add(1U, std::memory_order_release); }
      if (is_get && has_range) {
        resp =
          "HTTP/1.1 206 Partial Content\r\n"
          "ETag: \"dso-etag-v1\"\r\n"
          "Accept-Ranges: bytes\r\n"
          "Content-Range: bytes " +
          std::to_string(start) + "-" + std::to_string(end) + "/" +
          std::to_string(_payload.size()) +
          "\r\n"
          "Content-Length: " +
          std::to_string(body_len) +
          "\r\n"
          "Connection: keep-alive\r\n\r\n";
      } else {
        resp =
          "HTTP/1.1 200 OK\r\n"
          "ETag: \"dso-etag-v1\"\r\n"
          "Accept-Ranges: bytes\r\n"
          "Content-Length: " +
          std::to_string(_payload.size()) +
          "\r\n"
          "Connection: keep-alive\r\n\r\n";
      }

      if (!send_all(fd, resp.data(), resp.size())) { break; }
      if (is_get && body_len > 0U) {
        if (!send_all(fd, _payload.data() + start, body_len)) { break; }
      }
    }
    ::close(fd);
  }

  std::vector<std::uint8_t> _payload;
  int _listen_fd{-1};
  std::uint16_t _port{0};
  std::atomic<bool> _stop{false};
  std::atomic<std::size_t> _get_count{0};
  std::thread _accept;
  std::mutex _mu;
  std::vector<std::thread> _workers;
};

}  // namespace

TEST_F(IoContextGpuTest, dso_public_api_http_gpu_pure_device_and_dual_target_reads)
{
  ScopedPrimaryContext primary{0};
  constexpr std::size_t k_64k  = std::size_t{64} << 10;
  constexpr std::size_t k_192k = std::size_t{192} << 10;
  std::vector<std::uint8_t> payload(k_192k);
  for (std::size_t i = 0; i < payload.size(); ++i) {
    payload[i] = static_cast<std::uint8_t>(((i * 37U) ^ (i >> 8) ^ 0x5AU) & 0xFFU);
  }
  MiniHttpRangeServer server{payload};

  kx::IoContextOptions opts;
  opts.enable_local = false;
  opts.http.emplace();
  opts.http->num_reactors              = 1;
  opts.http->max_connections           = 2;
  opts.http->min_segment_bytes         = k_64k;
  opts.http->max_segment_bytes         = k_64k;
  opts.http->host_staging.block_bytes  = k_64k;
  opts.http->host_staging.budget_bytes = 2U * k_64k;
  opts.http->copy_poll_interval        = std::chrono::microseconds{250};

  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 2U * k_64k);
  kx::IoContext ctx{opts};
  EXPECT_EQ(ctx.host_staging_bytes(), 2U * k_64k);

  auto const url = "http://127.0.0.1:" + std::to_string(server.port()) + "/dso-gpu.bin";
  auto const obj = ctx.open(url);
  EXPECT_EQ(obj.size(), k_192k);
  EXPECT_EQ(obj.etag(), "\"dso-etag-v1\"");

  ScopedStream stream;

  // 1. Pure-device multi-segment read across libkvikio.so (192 KiB -> 3 x 64 KiB segments).
  {
    ScopedDeviceBuffer dev{k_192k};
    fill_device_sync(dev.data(), k_192k, 0xA5U);

    kx::ReadSlice slice{};
    slice.range         = {0U, k_192k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = wait_for(ctx.read(obj, slice, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, k_192k);
    EXPECT_EQ(copy_device_elsewhere(dev.data(), k_192k), payload);
  }

  // 2. Dual-target pinned read with sub-range `device_range` and `on_chunk_ready` across DSO.
  {
    ScopedPinnedBuffer pinned{k_192k, 0xEEU};
    constexpr std::size_t dev_off = 12288U;
    constexpr std::size_t dev_len = 131072U;
    ScopedDeviceBuffer dev{dev_len};
    fill_device_sync(dev.data(), dev_len, 0x3CU);

    ReadyCollector ready;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, k_192k};
    slices[0].host_buffer   = pinned.data();
    slices[0].device_buffer = dev.data();
    slices[0].device_range  = kx::ByteRange{dev_off, dev_len};
    slices[0].id            = 77U;

    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = wait_for(ctx.batch_read(obj, slices, ropts, ready.callback()));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, k_192k);
    EXPECT_EQ(ready.count(kx::MemoryKind::HOST), 1U);
    EXPECT_EQ(ready.count(kx::MemoryKind::DEVICE), 1U);
    EXPECT_TRUE(std::equal(payload.begin(), payload.end(), pinned.data()));
    EXPECT_EQ(
      copy_device_elsewhere(dev.data(), dev_len),
      std::vector<std::uint8_t>(payload.begin() + dev_off, payload.begin() + dev_off + dev_len));
  }

  auto const total_gets = server.get_count();
  EXPECT_GE(total_gets, 6U);
  ASSERT_TRUE(wait_until([&] { return ctx.http_stats().h2d_copies >= total_gets; }));
  EXPECT_EQ(ctx.http_stats().h2d_copies, total_gets);

  auto const closed = wait_for(ctx.close());
  ASSERT_TRUE(closed.succeeded()) << closed.what();
}
#endif
