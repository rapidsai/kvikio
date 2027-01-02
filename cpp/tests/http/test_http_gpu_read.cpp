/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// HTTP GPU staging & dual-target H2D tests covering:
//   1. Pure-host remote context ENOTSUP rejection (0 CUDA calls), budget/external/hybrid staging
//   2. Pure-device hard cap (`hard_max = min(max_segment_bytes, reactor_pool_bytes)` < min_segment,
//      3 MiB read on 1 MiB blocks with `2 MiB + 8192` budget -> >= 2 GETs, every Range <= 2 MiB)
//      in both EPOLL and URING wait modes, plus unaligned & empty slices
//   3. Dual-target pinned contiguous & scatter reads (0 staging blocks, cross-segment big chunks,
//      sub-range `device_range` spanning chunk & segment boundaries, exact `on_chunk_ready`)
//   4. Dual-target unpinned host rejection (`std::invalid_argument`, contiguous & scatter, DEVICE
//      readiness suppressed)
//   5. Stream contracts (`CU_STREAM_PER_THREAD -> ENOTSUP`, non-primary context rejection, stream
//      capture rejection, `device_id == -1` auto-resolution, default stream, stream ordering)
//   6. Staging exhaustion fairness (`park_staging`, host/dual-target/control/mixed-slice bypass,
//      deterministic `ENOMEM` when pool cannot fit segment)
//   7. `hold_slot_during_copy = false` vs `true` and microsecond `copy_poll_interval = 250 us`
//      verified at the kernel boundary (`SYS_epoll_pwait2` and `io_uring_submit_and_wait_timeout`)
//   8. Transient 503 retry holding staging blocks + ETag 412 suppressing dirty DEVICE publish
//   9. CUDA fault injection (pre-launch `cuEventCreate`, post-launch `cuEventRecord` /
//      `cuEventQuery` / H2D launch with `StreamQuery` DMA drain, fatal context death)
//  10. Graceful `close()` draining in-flight H2D + `stop_token` cancellation releasing staging
//  11. Optional env-gated real S3 end-to-end GPU test (`KVIKIO_TEST_S3_URI`)

#include <liburing.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "../utils/cuda_fault_injection.hpp"
#include "../utils/gpu_test_utils.hpp"
#include "../utils/io_test_utils.hpp"
#include "experimental/http/http_reactor.hpp"
#include "experimental/http/http_transport.hpp"
#include "experimental/io_context_impl.hpp"
#include "loopback_range_server.hpp"

namespace {

std::atomic<bool> g_record_uring_ts{false};
std::atomic<std::size_t> g_uring_ts_total{0};
std::atomic<std::size_t> g_uring_ts_subms_hits{0};
std::atomic<std::int64_t> g_uring_ts_min_pos_ns{0};

struct IntakeObserverCounters {
  std::atomic<std::size_t> max_lock_steps{0};
  std::atomic<std::size_t> total_lock_steps{0};
  std::atomic<std::size_t> max_private_visits_per_call{0};
  std::atomic<std::size_t> total_private_visits{0};

  void reset() noexcept
  {
    max_lock_steps.store(0U, std::memory_order_relaxed);
    total_lock_steps.store(0U, std::memory_order_relaxed);
    max_private_visits_per_call.store(0U, std::memory_order_relaxed);
    total_private_visits.store(0U, std::memory_order_relaxed);
  }

  static void record(std::size_t lock_steps, std::size_t private_visits) noexcept;
};

IntakeObserverCounters* g_intake_obs_active = nullptr;

void IntakeObserverCounters::record(std::size_t lock_steps, std::size_t private_visits) noexcept
{
  auto* const c = g_intake_obs_active;
  if (c == nullptr) { return; }
  auto prev = c->max_lock_steps.load(std::memory_order_relaxed);
  while (lock_steps > prev &&
         !c->max_lock_steps.compare_exchange_weak(prev, lock_steps, std::memory_order_relaxed)) {}
  auto prev_v = c->max_private_visits_per_call.load(std::memory_order_relaxed);
  while (private_visits > prev_v && !c->max_private_visits_per_call.compare_exchange_weak(
                                      prev_v, private_visits, std::memory_order_relaxed)) {}
  c->total_lock_steps.fetch_add(lock_steps, std::memory_order_relaxed);
  c->total_private_visits.fetch_add(private_visits, std::memory_order_relaxed);
}

}  // namespace

extern "C" {
int __real_io_uring_submit_and_wait_timeout(struct io_uring* ring,
                                            struct io_uring_cqe** cqe_ptr,
                                            unsigned wait_nr,
                                            struct __kernel_timespec* ts,
                                            sigset_t* sigmask);

int __wrap_io_uring_submit_and_wait_timeout(struct io_uring* ring,
                                            struct io_uring_cqe** cqe_ptr,
                                            unsigned wait_nr,
                                            struct __kernel_timespec* ts,
                                            sigset_t* sigmask)
{
  if (g_record_uring_ts.load(std::memory_order_acquire) && ts != nullptr) {
    auto const ns = static_cast<std::int64_t>(ts->tv_sec) * 1'000'000'000LL +
                    static_cast<std::int64_t>(ts->tv_nsec);
    if (ns > 0) {
      g_uring_ts_total.fetch_add(1, std::memory_order_relaxed);
      if (ns <= 250'000LL) { g_uring_ts_subms_hits.fetch_add(1, std::memory_order_relaxed); }
      auto prev = g_uring_ts_min_pos_ns.load(std::memory_order_relaxed);
      while ((prev == 0 || ns < prev) &&
             !g_uring_ts_min_pos_ns.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {}
    }
  }
  return __real_io_uring_submit_and_wait_timeout(ring, cqe_ptr, wait_nr, ts, sigmask);
}
}

namespace {

namespace kx   = kvikio::experimental;
namespace http = kvikio::experimental::detail::http;
namespace kt   = kvikio::test;
using namespace std::chrono_literals;

[[nodiscard]] std::vector<std::uint8_t> make_pattern(std::size_t size, std::uint8_t seed = 0x5AU)
{
  std::vector<std::uint8_t> data(size);
  for (std::size_t i = 0; i < size; ++i) {
    data[i] = static_cast<std::uint8_t>((i * 131U + (i >> 8U) * 19U + seed) & 0xFFU);
  }
  return data;
}

[[nodiscard]] std::string obj_url(kt::loopback_range_server const& server, std::string_view path)
{
  return server.endpoint() + std::string{path};
}

[[nodiscard]] kx::HttpOptions make_gpu_http_options(
  std::size_t block_bytes       = std::size_t{64} << 10,
  std::size_t budget_bytes      = std::size_t{256} << 10,
  kx::HttpWaitMode wait_mode    = kx::HttpWaitMode::EPOLL,
  std::size_t num_reactors      = 1,
  std::size_t max_connections   = 8,
  std::size_t min_segment_bytes = std::size_t{64} << 10,
  std::size_t max_segment_bytes = std::size_t{256} << 10,
  std::size_t fan_out           = 1)
{
  kx::HttpOptions opts;
  opts.num_reactors              = num_reactors;
  opts.max_connections           = max_connections;
  opts.min_segment_bytes         = min_segment_bytes;
  opts.max_segment_bytes         = max_segment_bytes;
  opts.fan_out                   = fan_out;
  opts.wait_mode                 = wait_mode;
  opts.max_retry_attempts        = 4;
  opts.max_auth_retry_attempts   = 2;
  opts.retry_backoff_base        = 5ms;
  opts.retry_jitter              = 5ms;
  opts.connect_timeout           = 5s;
  opts.request_timeout_s         = 10;
  opts.pin_to_irq_cpus           = false;
  opts.host_staging.block_bytes  = block_bytes;
  opts.host_staging.budget_bytes = budget_bytes;
  return opts;
}

[[nodiscard]] kx::IoContextOptions make_remote_only_options(kx::HttpOptions http_opts)
{
  kx::IoContextOptions opts;
  opts.enable_local = false;
  opts.http         = std::move(http_opts);
  return opts;
}

[[nodiscard]] std::optional<std::pair<std::size_t, std::size_t>> parse_range_header(
  std::string_view header) noexcept
{
  constexpr std::string_view prefix{"bytes="};
  if (!header.starts_with(prefix)) { return std::nullopt; }
  header.remove_prefix(prefix.size());
  auto const dash = header.find('-');
  if (dash == std::string_view::npos || dash == 0 || dash + 1 >= header.size()) {
    return std::nullopt;
  }
  try {
    auto const lo = std::stoull(std::string{header.substr(0, dash)});
    auto const hi = std::stoull(std::string{header.substr(dash + 1)});
    if (hi < lo) { return std::nullopt; }
    return std::pair<std::size_t, std::size_t>{static_cast<std::size_t>(lo),
                                               static_cast<std::size_t>(hi)};
  } catch (...) {
    return std::nullopt;
  }
}

struct RecordedChunk {
  std::size_t slice_index{0};
  std::uint64_t id{0};
  kx::ByteRange range{};
  kx::MemoryKind memory{kx::MemoryKind::HOST};
  void* data{nullptr};
};

struct ChunkRecorder {
  std::mutex mutex;
  std::vector<RecordedChunk> chunks;

  static void on_ready(std::span<kx::ReadyChunk const> batch, void* user_data) noexcept
  {
    auto* const self = static_cast<ChunkRecorder*>(user_data);
    try {
      std::lock_guard lock{self->mutex};
      for (auto const& c : batch) {
        self->chunks.push_back(RecordedChunk{c.slice_index, c.id, c.range, c.memory_kind, c.data});
      }
    } catch (...) {
    }
  }

  [[nodiscard]] kx::ReadyChunkCallback callback() noexcept
  {
    return kx::ReadyChunkCallback{&on_ready, this};
  }

  [[nodiscard]] std::vector<RecordedChunk> snapshot()
  {
    std::lock_guard lock{mutex};
    return chunks;
  }

  [[nodiscard]] std::size_t count(kx::MemoryKind kind)
  {
    std::lock_guard lock{mutex};
    return static_cast<std::size_t>(std::count_if(
      chunks.begin(), chunks.end(), [kind](RecordedChunk const& c) { return c.memory == kind; }));
  }
};

template <typename ExceptionT>
[[nodiscard]] bool has_exception(std::exception_ptr const& ep) noexcept
{
  if (ep == nullptr) { return false; }
  try {
    std::rethrow_exception(ep);
  } catch (ExceptionT const&) {
    return true;
  } catch (...) {
    return false;
  }
}

struct ScopedDisableStagingHardCap {
  ScopedDisableStagingHardCap() noexcept { http::set_disable_staging_hard_cap_for_testing(true); }
  ~ScopedDisableStagingHardCap() noexcept { http::set_disable_staging_hard_cap_for_testing(false); }
  ScopedDisableStagingHardCap(ScopedDisableStagingHardCap const&)            = delete;
  ScopedDisableStagingHardCap& operator=(ScopedDisableStagingHardCap const&) = delete;
};

struct ScopedWaitObservers {
  static inline std::atomic<std::size_t> epoll_subms_hits{0};
  static inline std::atomic<std::size_t> epoll_total_pos{0};
  static inline std::atomic<std::int64_t> epoll_min_pos_ns{0};

  static inline std::atomic<std::size_t> uring_subms_hits{0};
  static inline std::atomic<std::size_t> uring_total_pos{0};
  static inline std::atomic<std::int64_t> uring_min_pos_ns{0};

  static void on_epoll_pwait2(timespec const* timeout, int /*rc*/, int /*err*/) noexcept
  {
    if (timeout == nullptr) { return; }
    auto const ns = static_cast<std::int64_t>(timeout->tv_sec) * 1'000'000'000LL +
                    static_cast<std::int64_t>(timeout->tv_nsec);
    if (ns <= 0) { return; }
    epoll_total_pos.fetch_add(1, std::memory_order_relaxed);
    if (ns <= 250'000LL) { epoll_subms_hits.fetch_add(1, std::memory_order_relaxed); }
    auto prev = epoll_min_pos_ns.load(std::memory_order_relaxed);
    while ((prev == 0 || ns < prev) &&
           !epoll_min_pos_ns.compare_exchange_weak(prev, ns, std::memory_order_relaxed)) {}
  }

  static void on_uring_wait(std::int64_t timeout_ns) noexcept
  {
    if (timeout_ns <= 0) { return; }
    uring_total_pos.fetch_add(1, std::memory_order_relaxed);
    if (timeout_ns <= 250'000LL) { uring_subms_hits.fetch_add(1, std::memory_order_relaxed); }
    auto prev = uring_min_pos_ns.load(std::memory_order_relaxed);
    while ((prev == 0 || timeout_ns < prev) &&
           !uring_min_pos_ns.compare_exchange_weak(prev, timeout_ns, std::memory_order_relaxed)) {}
  }

  ScopedWaitObservers() noexcept
  {
    reset();
    http::set_epoll_pwait2_observer_for_testing(&on_epoll_pwait2);
    http::set_uring_wait_observer_for_testing(&on_uring_wait);
    g_record_uring_ts.store(true, std::memory_order_release);
  }

  ~ScopedWaitObservers() noexcept
  {
    g_record_uring_ts.store(false, std::memory_order_release);
    http::set_epoll_pwait2_observer_for_testing(nullptr);
    http::set_uring_wait_observer_for_testing(nullptr);
  }

  static void reset() noexcept
  {
    epoll_subms_hits.store(0, std::memory_order_relaxed);
    epoll_total_pos.store(0, std::memory_order_relaxed);
    epoll_min_pos_ns.store(0, std::memory_order_relaxed);
    uring_subms_hits.store(0, std::memory_order_relaxed);
    uring_total_pos.store(0, std::memory_order_relaxed);
    uring_min_pos_ns.store(0, std::memory_order_relaxed);
    g_uring_ts_total.store(0, std::memory_order_relaxed);
    g_uring_ts_subms_hits.store(0, std::memory_order_relaxed);
    g_uring_ts_min_pos_ns.store(0, std::memory_order_relaxed);
  }

  ScopedWaitObservers(ScopedWaitObservers const&)            = delete;
  ScopedWaitObservers& operator=(ScopedWaitObservers const&) = delete;
};

struct GateGuard {
  kt::StreamGate& gate;
  ~GateGuard() noexcept { gate.release(); }
};

struct StreamSyncGuard {
  CUstream stream{nullptr};
  ~StreamSyncGuard() noexcept
  {
    if (stream != nullptr) {
      try {
        (void)kvikio::cudaAPI::instance().StreamSynchronize(stream);
      } catch (...) {
      }
    }
  }
};

[[nodiscard]] bool kernel_supports_uring_ext_arg() noexcept
{
  io_uring ring{};
  io_uring_params params{};
  if (io_uring_queue_init_params(8U, &ring, &params) != 0) { return false; }
  bool const supported = (params.features & IORING_FEAT_EXT_ARG) != 0U;
  io_uring_queue_exit(&ring);
  return supported;
}

class HttpGpuReadTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    if (!kt::has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }
    _primary_ctx.emplace(0);
    if (!_primary_ctx->active) { GTEST_SKIP() << "unable to retain primary CUDA context"; }
  }

  void TearDown() override { _primary_ctx.reset(); }

 private:
  std::optional<kt::ScopedPrimaryContext> _primary_ctx;
};

// -------------------------------------------------------------------------------------------------
// 1. Pure-host remote context makes ZERO CUDA calls and rejects device / dual-target with ENOTSUP

TEST(HttpGpuPureHostTest, pure_host_http_context_makes_zero_cuda_calls)
{
  KVIKIO_SKIP_WITHOUT_IO_URING();
  if (!kt::has_cuda_gpu()) { GTEST_SKIP() << "no CUDA GPU available"; }

  auto const payload = make_pattern(32U * 1024U, 0x10U);
  kt::loopback_range_server server{payload};

  kt::ScopedCudaFault<&kvikio::cudaAPI::DevicePrimaryCtxRetain> primary_retain_cnt;
  kt::ScopedCudaFault<&kvikio::cudaAPI::CtxSetCurrent> ctx_set_cnt;
  kt::ScopedCudaFault<&kvikio::cudaAPI::CtxGetCurrent> ctx_get_cnt;
  kt::ScopedCudaFault<&kvikio::cudaAPI::EventCreate> event_create_cnt;
  kt::ScopedCudaFault<&kvikio::cudaAPI::MemHostRegister> host_reg_cnt;
  kt::ScopedCudaFault<&kvikio::cudaAPI::MemHostAlloc> host_alloc_cnt;
  kt::ScopedCudaFault<&kvikio::cudaAPI::PointerGetAttribute> ptr_attr_cnt;

  {
    auto http_opts                      = make_gpu_http_options();
    http_opts.host_staging.budget_bytes = 0;
    http_opts.host_staging.blocks.clear();
    auto const ctx_opts = make_remote_only_options(std::move(http_opts));

    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(ctx_opts), 0U);
    kx::IoContext ctx{ctx_opts};
    EXPECT_EQ(ctx.host_staging_bytes(), 0U);

    auto const obj = ctx.open(obj_url(server, "/zero-cuda.bin"));

    // Host-only read completes cleanly with 0 CUDA calls.
    std::vector<std::uint8_t> host_buf(8192U, 0xEEU);
    kx::ReadSlice host_slice{};
    host_slice.range       = {0U, host_buf.size()};
    host_slice.host_buffer = host_buf.data();
    auto const hout        = kt::wait_for(ctx.read(obj, host_slice));
    ASSERT_TRUE(hout.succeeded()) << hout.what();
    EXPECT_EQ(host_buf,
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + host_buf.size()));

    // Pure-device and dual-target rejections (both explicit device_id and -1) make 0 CUDA calls.
    void* const dummy_dev = reinterpret_cast<void*>(std::uintptr_t{0x1000});
    for (int const dev_id : {0, -1}) {
      kx::ReadOptions ropts{};
      ropts.device_id = dev_id;
      ropts.stream    = nullptr;

      kx::ReadSlice dev_slice{};
      dev_slice.range         = {0U, 4096U};
      dev_slice.device_buffer = dummy_dev;
      EXPECT_TRUE(kt::throws_system_error([&] { (void)ctx.read(obj, dev_slice, ropts); },
                                          std::errc::not_supported));

      kx::ReadSlice dual_slice{};
      dual_slice.range         = {0U, 4096U};
      dual_slice.host_buffer   = host_buf.data();
      dual_slice.device_buffer = dummy_dev;
      EXPECT_TRUE(kt::throws_system_error([&] { (void)ctx.read(obj, dual_slice, ropts); },
                                          std::errc::not_supported));
    }

    auto const closed = kt::wait_for(ctx.close());
    ASSERT_TRUE(closed.succeeded()) << closed.what();
  }

  EXPECT_EQ(primary_retain_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ctx_set_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ctx_get_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(event_create_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(host_reg_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(host_alloc_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
  EXPECT_EQ(ptr_attr_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
}

TEST_F(HttpGpuReadTest, pure_host_context_rejects_device_and_dual_target_with_enotsup)
{
  auto const payload = make_pattern(64U * 1024U, 0x11U);
  kt::loopback_range_server server{payload};

  auto http_opts                      = make_gpu_http_options();
  http_opts.host_staging.budget_bytes = 0;
  http_opts.host_staging.blocks.clear();
  auto const ctx_opts = make_remote_only_options(std::move(http_opts));

  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(ctx_opts), 0U);
  kx::IoContext ctx{ctx_opts};
  EXPECT_EQ(ctx.host_staging_bytes(), 0U);

  auto const obj = ctx.open(obj_url(server, "/pure-host.bin"));
  kt::ScopedDeviceBuffer dev{4096U};
  kt::ScopedPinnedBuffer pinned{4096U};
  kt::ScopedStream stream;

  // Pure-device read throws ENOTSUP synchronously.
  {
    kx::ReadSlice slice{};
    slice.range         = {0U, 4096U};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    try {
      (void)ctx.read(obj, slice, ropts);
      FAIL() << "expected std::system_error(ENOTSUP)";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::make_error_code(std::errc::not_supported));
    }
  }

  // Dual-target pinned read ALSO throws ENOTSUP synchronously when staging pool is empty.
  {
    kx::ReadSlice slice{};
    slice.range         = {0U, 4096U};
    slice.host_buffer   = pinned.data();
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    try {
      (void)ctx.read(obj, slice, ropts);
      FAIL() << "expected std::system_error(ENOTSUP)";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::make_error_code(std::errc::not_supported));
    }
  }
}

// -------------------------------------------------------------------------------------------------
// 2. Budget-backed, external-block, and hybrid local+remote staging pools

TEST_F(HttpGpuReadTest, staging_pool_budget_external_blocks_and_hybrid_local_remote)
{
  auto const payload = make_pattern(256U * 1024U, 0x22U);
  kt::loopback_range_server server{payload};
  kt::PatternFile local_file{128U * 1024U};

  // Budget-backed multi-reactor remote pool: budget floors to whole blocks per reactor.
  {
    auto http_opts  = make_gpu_http_options(/*block_bytes=*/std::size_t{64} << 10,
                                           /*budget_bytes=*/(std::size_t{128} << 10) + 4096U,
                                           kx::HttpWaitMode::EPOLL,
                                           /*num_reactors=*/2);
    auto const opts = make_remote_only_options(std::move(http_opts));
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), std::size_t{256} << 10);
    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), std::size_t{256} << 10);
  }

  // External blocks: fewer than `num_reactors` rejected; non-pinned external block rejected.
  {
    kt::ExternalStagingSlab small_slab{1, 64U * 1024U};
    auto http_opts = make_gpu_http_options(0, 0, kx::HttpWaitMode::EPOLL, /*num_reactors=*/2);
    http_opts.host_staging = small_slab.options();
    auto const opts        = make_remote_only_options(std::move(http_opts));
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);

    kt::AlignedBuffer unpinned{64U * 1024U};
    auto bad_http                     = make_gpu_http_options(0, 0, kx::HttpWaitMode::EPOLL, 1);
    bad_http.host_staging.block_bytes = 64U * 1024U;
    bad_http.host_staging.blocks      = {unpinned.data()};
    EXPECT_THROW(kx::IoContext{make_remote_only_options(std::move(bad_http))},
                 std::invalid_argument);
  }

  // Hybrid local + remote context with disjoint external pinned slabs works on BOTH channels.
  {
    kt::ExternalStagingSlab local_slab{2, 64U * 1024U};
    kt::ExternalStagingSlab remote_slab{2, 64U * 1024U};
    kx::IoContextOptions opts;
    opts.enable_local          = true;
    opts.io_uring.num_reactors = 1;
    opts.host_staging          = local_slab.options();
    opts.http                  = make_gpu_http_options(0, 0, kx::HttpWaitMode::EPOLL, 2);
    opts.http->host_staging    = remote_slab.options();

    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), std::size_t{256} << 10);
    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), std::size_t{256} << 10);

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer local_dev{64U * 1024U};
    kt::ScopedDeviceBuffer remote_dev{100U * 1024U};
    kt::fill_device_sync(local_dev.data(), 64U * 1024U, 0xAAU);
    kt::fill_device_sync(remote_dev.data(), 100U * 1024U, 0xBBU);

    auto const lobj = ctx.open(local_file.path());
    auto const robj = ctx.open(obj_url(server, "/hybrid.bin"));

    kx::ReadSlice lslice{};
    lslice.range         = {4096U, 64U * 1024U};
    lslice.device_buffer = local_dev.data();
    kx::ReadSlice rslice{};
    rslice.range         = {12345U, 100U * 1024U};
    rslice.device_buffer = remote_dev.data();

    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const lout = kt::wait_for(ctx.read(lobj, lslice, ropts));
    auto const rout = kt::wait_for(ctx.read(robj, rslice, ropts));
    ASSERT_TRUE(lout.succeeded()) << lout.what();
    ASSERT_TRUE(rout.succeeded()) << rout.what();
    EXPECT_EQ(*lout.value, 64U * 1024U);
    EXPECT_EQ(*rout.value, 100U * 1024U);

    auto const lbytes = kt::copy_device_elsewhere(local_dev.data(), 64U * 1024U);
    EXPECT_TRUE(kt::holds_pattern(lbytes.data(), 4096U, 64U * 1024U));

    auto const rbytes = kt::copy_device_elsewhere(remote_dev.data(), 100U * 1024U);
    EXPECT_EQ(
      rbytes,
      std::vector<std::uint8_t>(payload.begin() + 12345, payload.begin() + 12345 + 100 * 1024));
  }
}

// -------------------------------------------------------------------------------------------------
// 3. Pure-device hard cap: 1 MiB block + (2 MiB + 8192) budget, 3 MiB read -> >=2 GETs, each <= 2
// MiB

TEST_F(HttpGpuReadTest, pure_device_hard_cap_3mib_on_2mib_plus_8192_budget_both_wait_modes)
{
  constexpr std::size_t k_1mib = std::size_t{1} << 20;
  constexpr std::size_t k_2mib = std::size_t{2} << 20;
  constexpr std::size_t k_3mib = std::size_t{3} << 20;
  auto const payload           = make_pattern(k_3mib + 65536U, 0x33U);

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    SCOPED_TRACE(mode == kx::HttpWaitMode::EPOLL ? "EPOLL" : "URING");
    kt::loopback_range_server server{payload};

    // Spec §3.3 / Task 7 gate:
    //   block_bytes = 1 MiB, budget_bytes = 2 MiB + 8192 (floors to 2 MiB),
    //   min_segment_bytes = 4 MiB, max_segment_bytes = 16 MiB
    //   -> hard_max = 2 MiB < min_segment_bytes (MUST NOT pull target back up to 4 MiB!).
    auto http_opts  = make_gpu_http_options(/*block_bytes=*/k_1mib,
                                           /*budget_bytes=*/k_2mib + 8192U,
                                           mode,
                                           /*num_reactors=*/1,
                                           /*max_connections=*/4,
                                           /*min_segment_bytes=*/std::size_t{4} << 20,
                                           /*max_segment_bytes=*/std::size_t{16} << 20);
    auto const opts = make_remote_only_options(std::move(http_opts));
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), k_2mib);

    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), k_2mib);
    auto const obj = ctx.open(obj_url(server, "/three-mib.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_3mib};
    kt::fill_device_sync(dev.data(), k_3mib, 0xCCU);

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].id            = 77U;
    slices[0].range         = {0U, k_3mib};
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, k_3mib);

    auto const gets = server.get_requests();
    EXPECT_GE(gets.size(), 2U);
    std::size_t total_requested = 0;
    for (auto const& rec : gets) {
      ASSERT_EQ(rec.ranges.size(), 1U);
      auto const rng = parse_range_header(rec.ranges[0]);
      ASSERT_TRUE(rng.has_value()) << rec.ranges[0];
      auto const seg_len = rng->second - rng->first + 1U;
      EXPECT_LE(seg_len, k_2mib) << "physical GET exceeded reactor pool hard_max (2 MiB)";
      total_requested += seg_len;
    }
    EXPECT_EQ(total_requested, k_3mib);

    // Exact GPU payload verification WITHOUT syncing caller stream (`copy_device_elsewhere`).
    auto const gpu_bytes = kt::copy_device_elsewhere(dev.data(), k_3mib);
    EXPECT_EQ(gpu_bytes, std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_3mib));

    // Exactly 1 DEVICE ready chunk and 0 HOST ready chunks.
    auto const chunks = recorder.snapshot();
    ASSERT_EQ(chunks.size(), 1U);
    EXPECT_EQ(chunks[0].memory, kx::MemoryKind::DEVICE);
    EXPECT_EQ(chunks[0].id, 77U);
    EXPECT_EQ(chunks[0].range.offset, 0U);
    EXPECT_EQ(chunks[0].range.size, k_3mib);
    EXPECT_EQ(chunks[0].data, dev.data());

    // Unaligned offset & odd size across multiple staging blocks + empty slice.
    constexpr std::size_t unaligned_off = 777U;
    constexpr std::size_t unaligned_len = k_1mib + 3333U;
    kt::ScopedDeviceBuffer dev2{unaligned_len};
    kt::fill_device_sync(dev2.data(), unaligned_len, 0xDDU);
    std::array<kx::ReadSlice, 2> mixed_slices{};
    mixed_slices[0].range         = {unaligned_off, unaligned_len};
    mixed_slices[0].device_buffer = dev2.data();
    mixed_slices[1].range         = {123U, 0U};  // empty slice
    mixed_slices[1].device_buffer = dev2.data();

    kx::ReadOptions ropts2{};
    ropts2.device_id = 0;
    ropts2.stream    = stream.stream;
    auto const out2  = kt::wait_for(ctx.batch_read(obj, mixed_slices, ropts2));
    ASSERT_TRUE(out2.succeeded()) << out2.what();
    EXPECT_EQ(*out2.value, unaligned_len);

    auto const gpu_bytes2 = kt::copy_device_elsewhere(dev2.data(), unaligned_len);
    EXPECT_EQ(gpu_bytes2,
              std::vector<std::uint8_t>(payload.begin() + unaligned_off,
                                        payload.begin() + unaligned_off + unaligned_len));

    auto const total_gets = server.get_requests().size();
    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().h2d_copies >= total_gets; }));
    EXPECT_EQ(ctx.http_stats().h2d_copies, total_gets);
    EXPECT_GE(ctx.http_stats().h2d_copies, 3U);
  }
}

// -------------------------------------------------------------------------------------------------
// 4. Dual-target pinned contiguous & scatter (zero staging, cross-segment big chunk, device_range)

TEST_F(HttpGpuReadTest, dual_target_pinned_contiguous_and_scatter_cross_segment_with_device_range)
{
  constexpr std::size_t k_obj_size = 1024U * 1024U;
  auto const payload               = make_pattern(k_obj_size, 0x44U);
  kt::loopback_range_server server{payload};

  // Deliberately tiny 1-block 64 KiB staging pool while max_segment_bytes = 256 KiB:
  // dual-target reads use ZERO staging blocks and are NOT clamped by the 64 KiB staging pool!
  auto http_opts = make_gpu_http_options(/*block_bytes=*/std::size_t{64} << 10,
                                         /*budget_bytes=*/std::size_t{64} << 10,
                                         kx::HttpWaitMode::EPOLL,
                                         /*num_reactors=*/1,
                                         /*max_connections=*/4,
                                         /*min_segment_bytes=*/std::size_t{128} << 10,
                                         /*max_segment_bytes=*/std::size_t{256} << 10);
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
  auto const obj = ctx.open(obj_url(server, "/dual.bin"));
  kt::ScopedStream stream;

  // (a) Contiguous pinned host + device across 3 physical segments (700 KiB / 256 KiB).
  {
    constexpr std::size_t off = 1024U;
    constexpr std::size_t len = 700U * 1024U;
    kt::ScopedPinnedBuffer host{len, 0xEEU};
    kt::ScopedDeviceBuffer dev{len};
    kt::fill_device_sync(dev.data(), len, 0x55U);

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].id            = 10U;
    slices[0].range         = {off, len};
    slices[0].host_buffer   = host.data();
    slices[0].device_buffer = dev.data();

    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, len);

    // Verify dual-target segments exceeded the 64 KiB pure-device staging pool (proving zero
    // staging).
    bool saw_over_64k = false;
    for (auto const& rec : server.get_requests()) {
      ASSERT_EQ(rec.ranges.size(), 1U);
      auto const rng = parse_range_header(rec.ranges[0]);
      ASSERT_TRUE(rng.has_value());
      if (rng->second - rng->first + 1U > 64U * 1024U) { saw_over_64k = true; }
    }
    EXPECT_TRUE(saw_over_64k);

    std::vector<std::uint8_t> const expected(payload.begin() + off, payload.begin() + off + len);
    EXPECT_EQ(std::vector<std::uint8_t>(host.data(), host.data() + len), expected);
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), len), expected);

    EXPECT_EQ(recorder.count(kx::MemoryKind::HOST), 1U);
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 1U);
  }

  // (b) Scatter pinned `host_chunks` with a 350 KiB chunk split across `max_segment_bytes = 256
  // KiB`
  //     plus strict sub-range `device_range` spanning across chunk AND segment boundaries!
  {
    constexpr std::size_t c0_len = 80U * 1024U;   // [0, 80K)
    constexpr std::size_t c1_len = 350U * 1024U;  // [80K, 430K) -> split across >=2 segments!
    constexpr std::size_t c2_len = 100U * 1024U;  // [430K, 530K)
    constexpr std::size_t total  = c0_len + c1_len + c2_len;

    kt::ScopedPinnedBuffer p0{c0_len, 0xAAU};
    kt::ScopedPinnedBuffer p1{c1_len, 0xBBU};
    kt::ScopedPinnedBuffer p2{c2_len, 0xCCU};

    // Sub-range starts inside chunk 0, spans all of split chunk 1, ends inside chunk 2.
    constexpr std::size_t dev_off = 50U * 1024U + 123U;
    constexpr std::size_t dev_len = 410U * 1024U + 456U;
    kt::ScopedDeviceBuffer dev{dev_len};
    kt::fill_device_sync(dev.data(), dev_len, 0x77U);

    std::array<kx::HostChunk, 3> hchunks{{
      kx::HostChunk{{0U, c0_len}, p0.data(), 100U},
      kx::HostChunk{{c0_len, c1_len}, p1.data(), 101U},
      kx::HostChunk{{c0_len + c1_len, c2_len}, p2.data(), 102U},
    }};

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].id            = 20U;
    slices[0].range         = {0U, total};
    slices[0].host_chunks   = hchunks;
    slices[0].device_buffer = dev.data();
    slices[0].device_range  = kx::ByteRange{dev_off, dev_len};

    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(*out.value, total);

    EXPECT_EQ(std::vector<std::uint8_t>(p0.data(), p0.data() + c0_len),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + c0_len));
    EXPECT_EQ(
      std::vector<std::uint8_t>(p1.data(), p1.data() + c1_len),
      std::vector<std::uint8_t>(payload.begin() + c0_len, payload.begin() + c0_len + c1_len));
    EXPECT_EQ(
      std::vector<std::uint8_t>(p2.data(), p2.data() + c2_len),
      std::vector<std::uint8_t>(payload.begin() + c0_len + c1_len, payload.begin() + total));

    auto const gpu_bytes = kt::copy_device_elsewhere(dev.data(), dev_len);
    EXPECT_EQ(
      gpu_bytes,
      std::vector<std::uint8_t>(payload.begin() + dev_off, payload.begin() + dev_off + dev_len));

    // Each of the 3 HostChunks delivered ONCE, plus 1 DEVICE ready chunk with `device_range`.
    EXPECT_EQ(recorder.count(kx::MemoryKind::HOST), 3U);
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 1U);
    auto const chunks = recorder.snapshot();
    std::vector<std::uint64_t> host_ids;
    for (auto const& c : chunks) {
      if (c.memory == kx::MemoryKind::HOST) {
        host_ids.push_back(c.id);
      } else {
        EXPECT_EQ(c.id, 20U);
        EXPECT_EQ(c.range.offset, dev_off);
        EXPECT_EQ(c.range.size, dev_len);
        EXPECT_EQ(c.data, dev.data());
      }
    }
    std::sort(host_ids.begin(), host_ids.end());
    EXPECT_EQ(host_ids, (std::vector<std::uint64_t>{100U, 101U, 102U}));
  }

  auto const total_gets = server.get_requests().size();
  ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().h2d_copies >= total_gets; }));
  EXPECT_EQ(ctx.http_stats().h2d_copies, total_gets);
  EXPECT_GE(ctx.http_stats().h2d_copies, 6U);
  EXPECT_EQ(ctx.http_stats().staging_waits, 0U);
}

// -------------------------------------------------------------------------------------------------
// 5. Dual-target unpinned host buffer rejected with std::invalid_argument + DEVICE suppressed

TEST_F(HttpGpuReadTest, dual_target_unpinned_host_rejected_with_invalid_argument)
{
  auto const payload = make_pattern(128U * 1024U, 0x55U);
  kt::loopback_range_server server{payload};

  kx::IoContext ctx{make_remote_only_options(make_gpu_http_options())};
  auto const obj = ctx.open(obj_url(server, "/unpinned.bin"));
  kt::ScopedStream stream;

  // (a) Contiguous pageable host buffer + device buffer.
  {
    std::vector<std::uint8_t> pageable(32U * 1024U, 0xEEU);
    kt::ScopedDeviceBuffer dev{pageable.size()};
    kt::fill_device_sync(dev.data(), pageable.size(), 0x99U);

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, pageable.size()};
    slices[0].host_buffer   = pageable.data();
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_TRUE(has_exception<std::invalid_argument>(out.error)) << out.what();
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);
    EXPECT_EQ(recorder.count(kx::MemoryKind::HOST), 1U);
    // Device buffer was never touched by H2D (check rejected before launch).
    auto const gpu_bytes = kt::copy_device_elsewhere(dev.data(), pageable.size());
    EXPECT_TRUE(
      std::all_of(gpu_bytes.begin(), gpu_bytes.end(), [](std::uint8_t b) { return b == 0x99U; }));
  }

  // (b) Scatter chunks: chunk 0 pinned, chunk 1 pageable -> fails with invalid_argument, DEVICE=0.
  {
    kt::ScopedPinnedBuffer p0{16U * 1024U};
    std::vector<std::uint8_t> pageable1(16U * 1024U, 0xEEU);
    kt::ScopedDeviceBuffer dev{32U * 1024U};
    kt::fill_device_sync(dev.data(), 32U * 1024U, 0x88U);

    std::array<kx::HostChunk, 2> hchunks{{
      kx::HostChunk{{0U, 16U * 1024U}, p0.data(), 1U},
      kx::HostChunk{{16U * 1024U, 16U * 1024U}, pageable1.data(), 2U},
    }};

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, 32U * 1024U};
    slices[0].host_chunks   = hchunks;
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_TRUE(has_exception<std::invalid_argument>(out.error)) << out.what();
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);
  }
}

// -------------------------------------------------------------------------------------------------
// 6. Stream contracts: PTDS ENOTSUP, non-primary context, capture, auto device_id, stream order

TEST_F(HttpGpuReadTest, stream_contracts_ptds_non_primary_capture_and_stream_ordering)
{
  auto const payload = make_pattern(128U * 1024U, 0x66U);
  kt::loopback_range_server server{payload};

  kx::IoContext ctx{make_remote_only_options(make_gpu_http_options())};
  auto const obj = ctx.open(obj_url(server, "/streams.bin"));
  kt::ScopedDeviceBuffer dev{32U * 1024U};
  kt::ScopedPinnedBuffer pinned{32U * 1024U};

  // (a) CU_STREAM_PER_THREAD synchronously throws ENOTSUP for pure-device & dual-target,
  //     but is ignored for host-only reads.
  {
    kx::ReadSlice pure_dev{};
    pure_dev.range         = {0U, 4096U};
    pure_dev.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = CU_STREAM_PER_THREAD;
    try {
      (void)ctx.read(obj, pure_dev, ropts);
      FAIL() << "expected ENOTSUP for CU_STREAM_PER_THREAD";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::make_error_code(std::errc::not_supported));
    }

    kx::ReadSlice dual{};
    dual.range         = {0U, 4096U};
    dual.host_buffer   = pinned.data();
    dual.device_buffer = dev.data();
    try {
      (void)ctx.read(obj, dual, ropts);
      FAIL() << "expected ENOTSUP for CU_STREAM_PER_THREAD dual-target";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::make_error_code(std::errc::not_supported));
    }

    kx::ReadSlice host_only{};
    host_only.range       = {0U, 4096U};
    host_only.host_buffer = pinned.data();
    auto const hout       = kt::wait_for(ctx.read(obj, host_only, ropts));
    ASSERT_TRUE(hout.succeeded()) << hout.what();
  }

  // (b) Named stream belonging to a non-primary CUcontext fails with CUDA_ERROR_INVALID_CONTEXT.
  {
    kt::ScopedNonPrimaryContext non_primary{0};
    kt::ScopedStream foreign_stream;
    kx::ReadSlice slice{};
    slice.range         = {0U, 8192U};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = foreign_stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    auto const code = kt::extract_cuda_error(out.error);
    ASSERT_TRUE(code.has_value()) << out.what();
    EXPECT_EQ(*code, CUDA_ERROR_INVALID_CONTEXT);
  }

  // (c) Stream under active CUDA Graph capture fails with CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED.
  {
    kt::ScopedStream cap_stream;
    kt::ScopedStreamCapture capture;
    ASSERT_EQ(capture.begin(cap_stream.stream), CUDA_SUCCESS);

    kx::ReadSlice slice{};
    slice.range         = {0U, 8192U};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = cap_stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
    (void)capture.end();

    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    auto const code = kt::extract_cuda_error(out.error);
    ASSERT_TRUE(code.has_value()) << out.what();
    EXPECT_EQ(*code, CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
  }

  // (d) `device_id == -1` auto-resolution + default `nullptr` (CU_STREAM_LEGACY) stream.
  {
    kt::fill_device_sync(dev.data(), 16U * 1024U, 0x12U);
    kx::ReadSlice slice{};
    slice.range         = {4096U, 16U * 1024U};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = -1;
    ropts.stream    = nullptr;
    auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    auto const gpu_bytes = kt::copy_device_elsewhere(dev.data(), 16U * 1024U);
    EXPECT_EQ(
      gpu_bytes,
      std::vector<std::uint8_t>(payload.begin() + 4096, payload.begin() + 4096 + 16 * 1024));
  }

  // (e) Stream ordering: earlier fill on the caller's stream executes strictly BEFORE our H2D.
  {
    kt::ScopedStream ordered_stream;
    kt::StreamGate gate;
    gate.enqueue_on(ordered_stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    kt::fill_device_async(dev.data(), 16U * 1024U, 0xFFU, ordered_stream.stream);

    kx::ReadSlice slice{};
    slice.range         = {0U, 16U * 1024U};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = ordered_stream.stream;

    auto started = kt::start(ctx.read(obj, slice, ropts));
    GateGuard gate_guard{gate};
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(started.done());

    gate.release();
    auto const out = started.wait();
    ASSERT_TRUE(out.succeeded()) << out.what();
    auto const gpu_bytes = kt::copy_device_elsewhere(dev.data(), 16U * 1024U);
    EXPECT_EQ(gpu_bytes, std::vector<std::uint8_t>(payload.begin(), payload.begin() + 16 * 1024));
  }
}

// -------------------------------------------------------------------------------------------------
// 7. Staging exhaustion fairness (`park_staging`), unstaged bypass, and deterministic ENOMEM

TEST_F(HttpGpuReadTest, blocked_staging_does_not_spin_on_idle_upkeep_deadline)
{
  constexpr std::size_t block = 65536;
  auto const payload          = make_pattern(2 * block);
  for (auto mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto control = std::make_shared<kt::range_response_control>();
    kt::range_fault_policy fault;
    fault.body.control          = control;
    fault.body.hold_after_bytes = 1024;
    kt::loopback_range_server server{payload, fault};
    auto opts            = make_gpu_http_options(block, block, mode, 1, 2, block, block);
    opts.upkeep_http1    = true;
    opts.upkeep_interval = 50ms;
    opts.authorizer      = std::make_shared<kx::SigV4HeaderAuthorizer>(
      kx::S3Credentials{"test", "test", ""}, "us-east-1", server.endpoint());
    kx::IoContext ctx{make_remote_only_options(std::move(opts))};
    kt::ScopedDeviceBuffer dev{payload.size()};
    ctx.warmup("s3://idle-bkt");
    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().responses_2xx >= 2; }));
    kx::OpenOptions known;
    known.known_size = payload.size();
    auto obj         = ctx.open("s3://idle-bkt/staged", known);
    kx::ReadSlice slice{};
    slice.range         = {0, payload.size()};
    slice.device_buffer = dev.data();
    kx::ReadOptions ro{};
    ro.device_id = 0;
    auto op      = kt::start(ctx.read(obj, slice, ro));
    kt::response_release_guard guard{control};
    ASSERT_TRUE(control->wait_for_holds(1, 5s));
    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().staging_waits != 0; }));
    auto const before = ctx.http_stats();
    std::this_thread::sleep_for(150ms);
    auto const held = ctx.http_stats();
    EXPECT_LT(held.passes - before.passes, 100U);
    EXPECT_EQ(held.upkeeps, before.upkeeps);
    control->release_all();
    auto result = op.wait(5s);
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_TRUE(kt::wait_until([&] { return ctx.http_stats().upkeeps > before.upkeeps; }));
  }
}

TEST_F(HttpGpuReadTest, staging_exhaustion_fairness_bypass_and_deterministic_enomem)
{
  constexpr std::size_t k_64k  = std::size_t{64} << 10;
  constexpr std::size_t k_256k = std::size_t{256} << 10;
  auto const payload           = make_pattern(k_256k, 0x77U);
  kt::loopback_range_server server{payload};

  // Single 64 KiB staging block on 1 reactor with 8 connections.
  auto http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                         /*budget_bytes=*/k_64k,
                                         kx::HttpWaitMode::EPOLL,
                                         /*num_reactors=*/1,
                                         /*max_connections=*/8,
                                         /*min_segment_bytes=*/k_64k,
                                         /*max_segment_bytes=*/k_64k);
  http_opts.copy_poll_interval = 500us;
  kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_probe;
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
  auto const obj = ctx.open(obj_url(server, "/fairness.bin"));

  // Pre-allocate all CUDA buffers & streams BEFORE holding `StreamGate` (CUDA's `cuMemAlloc` /
  // `cuMemHostAlloc` / `cuMemFree*` synchronize across the primary context and would block on the
  // held host callback).
  kt::ScopedStream stream_a;
  kt::ScopedStream stream_b;
  kt::ScopedDeviceBuffer dev_parked{k_256k};
  kt::fill_device_sync(dev_parked.data(), k_256k, 0x11U);
  kt::ScopedPinnedBuffer pinned_b{k_64k};
  kt::ScopedDeviceBuffer dev_b{k_64k};
  kt::fill_device_sync(dev_b.data(), k_64k, 0x22U);
  kt::ScopedDeviceBuffer mixed_dev{8192U};
  kt::fill_device_sync(mixed_dev.data(), 8192U, 0x33U);

  // Hold Stream A so pure-device op #1 (256 KiB -> 4x64 KiB segments) grabs the sole 64 KiB block,
  // completes GET #1, enters `copying`, and parks segments 2..4 in `staging_wait`!
  kt::StreamGate gate_a;
  gate_a.enqueue_on(stream_a.stream);
  ASSERT_TRUE(gate_a.wait_entered());

  kx::ReadSlice parked_slice{};
  parked_slice.range         = {0U, k_256k};
  parked_slice.device_buffer = dev_parked.data();
  kx::ReadOptions parked_opts{};
  parked_opts.device_id = 0;
  parked_opts.stream    = stream_a.stream;
  parked_opts.priority  = kx::IoPriority::LOW;

  auto parked_op = kt::start(ctx.read(obj, parked_slice, parked_opts));
  GateGuard gate_a_guard{gate_a};

  // Deterministically wait until segment 1 has launched H2D and is actively polled in `copying`
  // (holding the sole 64 KiB staging block) while segments 2..4 are parked in `staging_wait`.
  ASSERT_TRUE(kt::wait_until(
    [&] { return eq_probe.script.total_calls.load(std::memory_order_acquire) >= 1U; }));
  ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().staging_waits >= 1U; }));
  EXPECT_FALSE(parked_op.done());

  // While staging is 100% exhausted (gate_a still closed):
  // (a) Host-only HIGH-priority read bypasses `staging_wait` and completes immediately!
  {
    std::vector<std::uint8_t> host_buf(k_64k, 0xEEU);
    kx::ReadSlice hslice{};
    hslice.range       = {k_64k, k_64k};
    hslice.host_buffer = host_buf.data();
    kx::ReadOptions hopts{};
    hopts.priority  = kx::IoPriority::HIGH;
    auto const hout = kt::wait_for(ctx.read(obj, hslice, hopts), 2s);
    ASSERT_TRUE(hout.succeeded()) << hout.what();
    EXPECT_EQ(host_buf,
              std::vector<std::uint8_t>(payload.begin() + k_64k, payload.begin() + 2U * k_64k));
  }

  // (b) Pinned dual-target read on Stream B uses 0 staging blocks and bypasses `staging_wait`!
  {
    kx::ReadSlice dslice{};
    dslice.range         = {0U, k_64k};
    dslice.host_buffer   = pinned_b.data();
    dslice.device_buffer = dev_b.data();
    kx::ReadOptions dopts{};
    dopts.device_id = 0;
    dopts.stream    = stream_b.stream;
    auto const dout = kt::wait_for(ctx.read(obj, dslice, dopts), 2s);
    ASSERT_TRUE(dout.succeeded()) << dout.what();
    EXPECT_EQ(std::vector<std::uint8_t>(pinned_b.data(), pinned_b.data() + k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
  }

  // (c) Multi-slice mixed node (slice 0 host-only, slice 1 pure-device) followed by another
  //     host-only read: the second host-only read MUST still bypass while slice 1 waits!
  {
    std::vector<std::uint8_t> mixed_host(8192U, 0xEEU);
    std::array<kx::ReadSlice, 2> mslices{};
    mslices[0].range         = {0U, 8192U};
    mslices[0].host_buffer   = mixed_host.data();
    mslices[1].range         = {8192U, 8192U};
    mslices[1].device_buffer = mixed_dev.data();
    kx::ReadOptions mopts{};
    mopts.device_id = 0;
    mopts.stream    = stream_b.stream;
    auto mixed_op   = kt::start(ctx.batch_read(obj, mslices, mopts));
    GateGuard mixed_gate_guard{gate_a};

    std::vector<std::uint8_t> after_host(8192U, 0xEEU);
    kx::ReadSlice after_slice{};
    after_slice.range       = {16384U, 8192U};
    after_slice.host_buffer = after_host.data();
    auto const aout         = kt::wait_for(ctx.read(obj, after_slice), 2s);
    ASSERT_TRUE(aout.succeeded()) << aout.what();
    EXPECT_EQ(after_host,
              std::vector<std::uint8_t>(payload.begin() + 16384, payload.begin() + 24576));

    // (d) Control-plane HEAD (`open()`) ALSO bypasses staging exhaustion immediately!
    auto const obj2 = ctx.open(obj_url(server, "/fairness-head.bin"));
    EXPECT_EQ(obj2.size(), k_256k);

    // Release Stream A -> both `parked_op` and `mixed_op` drain cleanly!
    gate_a.release();
    auto const pout = parked_op.wait(5s);
    ASSERT_TRUE(pout.succeeded()) << pout.what();
    EXPECT_EQ(*pout.value, k_256k);
    EXPECT_EQ(kt::copy_device_elsewhere(dev_parked.data(), k_256k), payload);
    EXPECT_EQ(kt::copy_device_elsewhere(dev_b.data(), k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));

    auto const mout = mixed_op.wait(5s);
    ASSERT_TRUE(mout.succeeded()) << mout.what();
    EXPECT_EQ(kt::copy_device_elsewhere(mixed_dev.data(), 8192U),
              std::vector<std::uint8_t>(payload.begin() + 8192, payload.begin() + 16384));

    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().h2d_copies >= 6U; }));
    EXPECT_GE(ctx.http_stats().staging_waits, 3U);
  }

  // (e) Deterministic ENOMEM when segment requires more blocks than pool capacity (0 holders):
  //     use white-box toggle to bypass `hard_max` clamping on a 1-block (64 KiB) pool.
  {
    auto http_enomem = make_gpu_http_options(/*block_bytes=*/k_64k,
                                             /*budget_bytes=*/k_64k,
                                             kx::HttpWaitMode::EPOLL,
                                             /*num_reactors=*/1,
                                             /*max_connections=*/2,
                                             /*min_segment_bytes=*/k_256k,
                                             /*max_segment_bytes=*/k_256k);
    kx::IoContext enomem_ctx{make_remote_only_options(std::move(http_enomem))};
    auto const eobj = enomem_ctx.open(obj_url(server, "/enomem.bin"));

    ScopedDisableStagingHardCap disable_cap;
    kt::ScopedDeviceBuffer big_dev{128U * 1024U};
    kx::ReadSlice slice{};
    slice.range         = {0U, 128U * 1024U};
    slice.device_buffer = big_dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream_b.stream;

    auto const out = kt::wait_for(enomem_ctx.read(eobj, slice, ropts));
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(out.error_code(), std::make_error_code(std::errc::not_enough_memory)) << out.what();
  }
}

// -------------------------------------------------------------------------------------------------
// 8. `hold_slot_during_copy = false` vs `true` + 250 us microsecond copy_poll_interval
// (EPOLL/URING)

TEST_F(HttpGpuReadTest, hold_slot_during_copy_and_250us_copy_poll_interval_both_wait_modes)
{
  constexpr std::size_t k_64k = std::size_t{64} << 10;
  auto const payload          = make_pattern(k_64k * 2U, 0x88U);

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    SCOPED_TRACE(mode == kx::HttpWaitMode::EPOLL ? "EPOLL" : "URING");
    kt::loopback_range_server server{payload};

    // (a) `hold_slot_during_copy = false` with `max_connections = 1` and `copy_poll_interval =
    //     250us`.
    {
      auto http_opts                  = make_gpu_http_options(/*block_bytes=*/k_64k,
                                             /*budget_bytes=*/k_64k * 2U,
                                             mode,
                                             /*num_reactors=*/1,
                                             /*max_connections=*/1,
                                             /*min_segment_bytes=*/k_64k,
                                             /*max_segment_bytes=*/k_64k);
      http_opts.hold_slot_during_copy = false;
      http_opts.copy_poll_interval    = 250us;
      kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
      auto const obj = ctx.open(obj_url(server, "/slot-free.bin"));

      kt::ScopedStream stream_a;
      kt::ScopedDeviceBuffer dev1{k_64k};
      kt::fill_device_sync(dev1.data(), k_64k, 0xAAU);
      kt::StreamGate gate;
      gate.enqueue_on(stream_a.stream);
      ASSERT_TRUE(gate.wait_entered());

      ScopedWaitObservers wait_obs;

      kx::ReadSlice slice1{};
      slice1.range         = {0U, k_64k};
      slice1.device_buffer = dev1.data();
      kx::ReadOptions ropts1{};
      ropts1.device_id = 0;
      ropts1.stream    = stream_a.stream;

      auto op1 = kt::start(ctx.read(obj, slice1, ropts1));
      GateGuard gate_guard{gate};
      ASSERT_TRUE(kt::wait_until([&] { return server.get_requests().size() >= 1U; }));

      // Wait until the reactor enters bounded <= 250 us polling with `inflight == 0` and
      // `copying == 1`.
      if (mode == kx::HttpWaitMode::EPOLL) {
        ASSERT_TRUE(kt::wait_until([] {
          return ScopedWaitObservers::epoll_subms_hits.load(std::memory_order_relaxed) >= 2U;
        }));
        auto const min_ns = ScopedWaitObservers::epoll_min_pos_ns.load(std::memory_order_relaxed);
        EXPECT_GT(min_ns, 0);
        EXPECT_LE(min_ns, 250'000LL) << "EPOLL copy_poll_interval rounded above 250 us";
      } else {
        ASSERT_TRUE(kt::wait_until([] {
          return ScopedWaitObservers::uring_subms_hits.load(std::memory_order_relaxed) >= 2U;
        }));
        auto const min_ns = ScopedWaitObservers::uring_min_pos_ns.load(std::memory_order_relaxed);
        EXPECT_GT(min_ns, 0);
        EXPECT_LE(min_ns, 250'000LL) << "URING copy_poll_interval rounded above 250 us";
        // Also confirm the raw `__kernel_timespec` passed into `io_uring_submit_and_wait_timeout`
        // unconditionally whenever the kernel supports IORING_FEAT_EXT_ARG.
        if (kernel_supports_uring_ext_arg()) {
          EXPECT_GT(g_uring_ts_total.load(std::memory_order_relaxed), 0U)
            << "expected io_uring_submit_and_wait_timeout to be invoked on IORING_FEAT_EXT_ARG "
               "kernel";
          EXPECT_GE(g_uring_ts_subms_hits.load(std::memory_order_relaxed), 1U);
          auto const raw_min = g_uring_ts_min_pos_ns.load(std::memory_order_relaxed);
          EXPECT_GT(raw_min, 0);
          EXPECT_LE(raw_min, 250'000LL);
        }
      }

      // With `hold_slot_during_copy == false`, slot 0 is FREE while op1 is still held in `copying`!
      // A second read on the sole connection slot MUST complete immediately!
      std::vector<std::uint8_t> host2(k_64k, 0xEEU);
      kx::ReadSlice slice2{};
      slice2.range       = {k_64k, k_64k};
      slice2.host_buffer = host2.data();
      auto const out2    = kt::wait_for(ctx.read(obj, slice2), 2s);
      ASSERT_TRUE(out2.succeeded()) << out2.what();
      EXPECT_EQ(host2, std::vector<std::uint8_t>(payload.begin() + k_64k, payload.end()));
      EXPECT_FALSE(op1.done());

      // Release StreamGate -> op1 completes cleanly with `inflight == 0` via bounded copy polling!
      gate.release();
      auto const out1 = op1.wait(5s);
      ASSERT_TRUE(out1.succeeded()) << out1.what();
      EXPECT_EQ(kt::copy_device_elsewhere(dev1.data(), k_64k),
                std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
    }

    // (b) Contrast: `hold_slot_during_copy = true` with `max_connections = 1` holds slot 0 until
    //     H2D completes, then releases slot 0 so op2 completes promptly.
    {
      auto http_opts                  = make_gpu_http_options(/*block_bytes=*/k_64k,
                                             /*budget_bytes=*/k_64k * 2U,
                                             mode,
                                             /*num_reactors=*/1,
                                             /*max_connections=*/1,
                                             /*min_segment_bytes=*/k_64k,
                                             /*max_segment_bytes=*/k_64k);
      http_opts.hold_slot_during_copy = true;
      http_opts.copy_poll_interval    = 250us;
      kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_probe;
      kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
      auto const obj = ctx.open(obj_url(server, "/slot-held.bin"));

      kt::ScopedStream stream_a;
      kt::ScopedDeviceBuffer dev1{k_64k};
      kt::StreamGate gate;
      gate.enqueue_on(stream_a.stream);
      ASSERT_TRUE(gate.wait_entered());

      kx::ReadSlice slice1{};
      slice1.range         = {0U, k_64k};
      slice1.device_buffer = dev1.data();
      kx::ReadOptions ropts1{};
      ropts1.device_id = 0;
      ropts1.stream    = stream_a.stream;

      auto op1 = kt::start(ctx.read(obj, slice1, ropts1));
      GateGuard gate_guard1{gate};
      ASSERT_TRUE(kt::wait_until(
        [&] { return eq_probe.script.total_calls.load(std::memory_order_acquire) >= 1U; }));

      std::vector<std::uint8_t> host2(k_64k, 0xEEU);
      kx::ReadSlice slice2{};
      slice2.range       = {k_64k, k_64k};
      slice2.host_buffer = host2.data();
      auto op2           = kt::start(ctx.read(obj, slice2));
      GateGuard gate_guard2{gate};

      // Slot 0 is held by op1's H2D -> op2 cannot run until gate is released.
      std::this_thread::sleep_for(30ms);
      EXPECT_FALSE(op1.done());
      EXPECT_FALSE(op2.done());

      gate.release();
      ASSERT_TRUE(op1.wait(5s).succeeded());
      auto const out2 = op2.wait(5s);
      ASSERT_TRUE(out2.succeeded()) << out2.what();
      EXPECT_EQ(host2, std::vector<std::uint8_t>(payload.begin() + k_64k, payload.end()));
    }
  }
}

// -------------------------------------------------------------------------------------------------
// 9. Transient 503 retry with staging blocks + ETag 412 suppresses dirty DEVICE publish

TEST_F(HttpGpuReadTest, retry_with_staging_and_etag_412_no_dirty_device_publish)
{
  constexpr std::size_t k_128k = std::size_t{128} << 10;
  auto const payload           = make_pattern(k_128k, 0x99U);

  // (a) Pure-device read survives transient 503 retry while holding staging blocks.
  {
    kt::range_fault_policy fault{};
    fault.fail_first_gets = 1;
    fault.fail_status     = 503;
    kt::loopback_range_server server{payload, fault};

    kx::IoContext ctx{make_remote_only_options(make_gpu_http_options(
      /*block_bytes=*/std::size_t{64} << 10,
      /*budget_bytes=*/std::size_t{64} << 10,
      kx::HttpWaitMode::EPOLL,
      1,
      2,
      std::size_t{64} << 10,
      std::size_t{64} << 10))};
    auto const obj = ctx.open(obj_url(server, "/retry-gpu.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_128k};
    kt::fill_device_sync(dev.data(), k_128k, 0x11U);
    kx::ReadSlice slice{};
    slice.range         = {0U, k_128k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.read(obj, slice, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_GE(server.get_requests().size(), 3U);
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), k_128k), payload);
  }

  // (b) 2-segment dual-target read: GET #1 succeeds (206), GET #2 returns 412 -> ObjectChangedError
  //     and DEVICE readiness MUST be suppressed!
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    kt::key_response_script sc;
    kt::scripted_response h0{};
    h0.status = 0;
    h0.etag   = "\"v1\"";
    sc.heads.push_back(h0);
    kt::scripted_response g0{};
    g0.status = 0;
    g0.etag   = "\"v1\"";
    kt::scripted_response g1{};
    g1.status = 412;
    g1.etag   = "\"v2\"";
    sc.gets.push_back(g0);
    sc.gets.push_back(g1);
    scripts.emplace("etag-412.bin", std::move(sc));

    kt::loopback_range_server server{payload, {}, {}, std::move(scripts)};

    // max_connections = 1 so segment 1 runs before segment 2 deterministically.
    kx::IoContext ctx{make_remote_only_options(make_gpu_http_options(
      /*block_bytes=*/std::size_t{64} << 10,
      /*budget_bytes=*/std::size_t{64} << 10,
      kx::HttpWaitMode::EPOLL,
      1,
      1,
      std::size_t{64} << 10,
      std::size_t{64} << 10))};
    auto const obj = ctx.open(obj_url(server, "/etag-412.bin"));

    kt::ScopedStream stream;
    kt::ScopedPinnedBuffer host{k_128k};
    kt::ScopedDeviceBuffer dev{k_128k};
    ChunkRecorder recorder;

    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, k_128k};
    slices[0].host_buffer   = host.data();
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto const out = kt::wait_for(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_TRUE(has_exception<kx::ObjectChangedError>(out.error)) << out.what();
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);
  }
}

// -------------------------------------------------------------------------------------------------
// 10. CUDA fault injection: pre-launch, post-launch StreamQuery drain, and fatal context death

TEST_F(HttpGpuReadTest, overflow_copy_event_destroy_error_suppresses_device_ready)
{
  // Park one more copy than the per-device event pool can cache.
  constexpr std::size_t block  = 4096;
  constexpr std::size_t copies = 65;
  auto const payload           = make_pattern(copies * block);
  kt::loopback_range_server server{payload};
  auto opts =
    make_gpu_http_options(block, payload.size(), kx::HttpWaitMode::EPOLL, 1, 2, block, block);
  opts.hold_slot_during_copy = false;
  kx::IoContext ctx{make_remote_only_options(std::move(opts))};
  auto const obj = ctx.open(obj_url(server, "/overflow.bin"));
  kt::ScopedStream stream;
  kt::ScopedDeviceBuffer dev{payload.size()};
  kt::StreamGate gate;
  gate.enqueue_on(stream.stream);
  ASSERT_TRUE(gate.wait_entered());
  kt::ScopedCudaFault<&kvikio::cudaAPI::EventRecord> records;
  kt::ScopedCudaFault<&kvikio::cudaAPI::EventDestroy> destroy;
  destroy.script.set_error(CUDA_ERROR_UNKNOWN, 1, 0, /*run_real_first=*/true);
  ChunkRecorder recorder;
  std::array<kx::ReadSlice, 1> slices{};
  slices[0].range         = {0, payload.size()};
  slices[0].device_buffer = dev.data();
  kx::ReadOptions ropts{};
  ropts.device_id = 0;
  ropts.stream    = stream.stream;
  auto op         = kt::start(ctx.batch_read(obj, slices, ropts, recorder.callback()));
  GateGuard guard{gate};
  ASSERT_TRUE(kt::wait_until([&] { return records.script.total_calls.load() >= copies; }));
  EXPECT_FALSE(op.done());
  gate.release();
  auto const result = op.wait(5s);
  ASSERT_EQ(result.how, kt::Outcome<std::size_t>::Kind::ERROR);
  EXPECT_EQ(kt::extract_cuda_error(result.error), CUDA_ERROR_UNKNOWN);
  EXPECT_EQ(destroy.script.injected_calls.load(), 1U);
  EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);
}

TEST_F(HttpGpuReadTest, cuda_fault_injection_pre_launch_post_launch_and_fatal_death)
{
  constexpr std::size_t k_64k = std::size_t{64} << 10;
  auto const payload          = make_pattern(k_64k, 0xA5U);
  kt::loopback_range_server server{payload};

  auto http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                         /*budget_bytes=*/k_64k,
                                         kx::HttpWaitMode::EPOLL,
                                         /*num_reactors=*/1,
                                         /*max_connections=*/2,
                                         /*min_segment_bytes=*/k_64k,
                                         /*max_segment_bytes=*/k_64k);
  http_opts.copy_poll_interval = 500us;
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
  auto const obj = ctx.open(obj_url(server, "/faults.bin"));

  kt::ScopedStream stream;
  kt::ScopedDeviceBuffer dev{k_64k};

  auto verify_healthy_read = [&]() {
    kt::fill_device_sync(dev.data(), k_64k, 0x00U);
    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), k_64k), payload);
  };

  // (a) Pre-launch `cuEventCreate` failure -> CudaError, staging released, next read succeeds.
  {
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventCreate> fault;
    fault.script.set_error(CUDA_ERROR_OUT_OF_MEMORY, /*max_failures=*/1);

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_OUT_OF_MEMORY);
    EXPECT_EQ(ctx.http_stats().failures, 1U);
  }
  verify_healthy_read();

  // (b) Post-launch `cuEventRecord` non-fatal error: MUST fall back to `cuStreamQuery` and NOT
  //     release staging or settle while StreamGate holds the DMA!
  {
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kt::ScopedCudaFault<&kvikio::cudaAPI::EventRecord> fault;
    fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, k_64k};
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    GateGuard gate_guard{gate};
    ASSERT_TRUE(kt::wait_until(
      [&] { return fault.script.injected_calls.load(std::memory_order_acquire) >= 1U; }));
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(op.done()) << "settled before StreamQuery proved DMA drained!";

    gate.release();
    auto const out = op.wait(5s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_INVALID_VALUE);
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);
  }
  verify_healthy_read();

  // (c) Post-launch `cuEventQuery` non-fatal error: falls back to `cuStreamQuery`, waits for gate.
  {
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> fault;
    fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.read(obj, slice, ropts));
    GateGuard gate_guard{gate};
    ASSERT_TRUE(kt::wait_until(
      [&] { return fault.script.injected_calls.load(std::memory_order_acquire) >= 1U; }));
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(op.done()) << "settled before StreamQuery drained DMA after EventQuery fault!";

    gate.release();
    auto const out = op.wait(5s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_INVALID_VALUE);
  }
  verify_healthy_read();

  // (d) Post-launch H2D copy error (`cuMemcpyBatchAsync` on CUDA 12.8+ named streams, or
  //     `cuMemcpyAsync` fallback): real launch happens behind StreamGate, then returns a
  //     non-fatal error -> MUST NOT settle or release staging until StreamGate releases and
  //     `cuStreamQuery` proves DMA drained!
  {
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kt::ScopedMemcpyBatchAsyncFault batch_fault;
    kt::ScopedCudaFault<&kvikio::cudaAPI::MemcpyAsync> single_fault;
    if (batch_fault.has_batch_api()) {
      batch_fault.script.set_error(
        CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/true);
    } else {
      single_fault.script.set_error(
        CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1, /*on_call=*/0, /*run_real_first=*/true);
    }

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.read(obj, slice, ropts));
    GateGuard gate_guard{gate};
    ASSERT_TRUE(kt::wait_until([&] {
      return (batch_fault.has_batch_api()
                ? batch_fault.script.injected_calls.load(std::memory_order_acquire)
                : single_fault.script.injected_calls.load(std::memory_order_acquire)) >= 1U;
    }));
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(op.done()) << "settled before StreamQuery drained DMA after H2D copy fault!";

    gate.release();
    auto const out = op.wait(5s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_INVALID_VALUE);
  }
  verify_healthy_read();

  // Multi-block (2 staging blocks -> 2-segment `cuMemcpyBatchAsync`) post-launch fault + recovery.
  {
    kt::ScopedMemcpyBatchAsyncFault batch_fault;
    if (batch_fault.has_batch_api()) {
      auto const payload2 = make_pattern(k_64k * 2U, 0xA6U);
      kt::loopback_range_server server2{payload2};
      auto http_opts2 = make_gpu_http_options(/*block_bytes=*/k_64k,
                                              /*budget_bytes=*/k_64k * 2U,
                                              kx::HttpWaitMode::EPOLL,
                                              1,
                                              2,
                                              k_64k * 2U,
                                              k_64k * 2U);
      kx::IoContext ctx2{make_remote_only_options(std::move(http_opts2))};
      auto const obj2 = ctx2.open(obj_url(server2, "/fault-batch.bin"));

      kt::ScopedDeviceBuffer dev2{k_64k * 2U};
      batch_fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);

      kx::ReadSlice slice{};
      slice.range         = {0U, k_64k * 2U};
      slice.device_buffer = dev2.data();
      kx::ReadOptions ropts{};
      ropts.device_id = 0;
      ropts.stream    = stream.stream;
      auto const out  = kt::wait_for(ctx2.read(obj2, slice, ropts));
      ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
      EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_INVALID_VALUE);
      EXPECT_GE(batch_fault.script.injected_calls.load(std::memory_order_acquire), 1U);

      // Next 2-block pure-device read succeeds cleanly after staging release.
      batch_fault.script.clear();
      auto const out_ok = kt::wait_for(ctx2.read(obj2, slice, ropts));
      ASSERT_TRUE(out_ok.succeeded()) << out_ok.what();
      EXPECT_EQ(kt::copy_device_elsewhere(dev2.data(), k_64k * 2U), payload2);
    }
  }

  // (e) Fatal context error (`CUDA_ERROR_ILLEGAL_ADDRESS` on `cuEventQuery`): settles immediately
  //     without hanging on StreamGate, suppresses DEVICE, and reports fatal CudaError.
  {
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    // Declared BEFORE `GateGuard` so even on `ASSERT_*` failure, `gate` releases FIRST and
    // `cuStreamSynchronize` drains the queued DMA BEFORE `~IoContext()` destroys `HostStagingPool`.
    StreamSyncGuard sync_guard{stream.stream};

    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> fault;
    fault.script.set_error(CUDA_ERROR_ILLEGAL_ADDRESS, /*max_failures=*/1);

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, k_64k};
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.batch_read(obj, slices, ropts, recorder.callback()));
    GateGuard gate_guard{gate};
    auto const out = op.wait(2s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_ILLEGAL_ADDRESS);
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);

    // Release gate AFTER observing immediate settlement so StreamGate destructor cleans up safely.
    gate.release();
    ASSERT_EQ(kvikio::cudaAPI::instance().StreamSynchronize(stream.stream), CUDA_SUCCESS);
  }
}

TEST_F(HttpGpuReadTest,
       cuda_fault_callback_non_driver_dead_bind_drain_recheck_event_and_pre_submit_alias_failure)
{
  constexpr std::size_t k_64k = std::size_t{64} << 10;
  auto const payload          = make_pattern(k_64k, 0xC3U);
  kt::loopback_range_server server{payload};

  struct FaultRecorder {
    std::mutex mu;
    std::vector<std::pair<int, CUresult>> calls;
    std::atomic<std::size_t> count{0};

    static void invoke(int device_id, CUresult code, void* user_data) noexcept
    {
      auto* self = static_cast<FaultRecorder*>(user_data);
      try {
        std::lock_guard lock{self->mu};
        self->calls.emplace_back(device_id, code);
      } catch (...) {
      }
      self->count.fetch_add(1U, std::memory_order_release);
    }

    [[nodiscard]] kx::CudaFaultCallback callback() noexcept
    {
      return kx::CudaFaultCallback{&invoke, this};
    }

    void clear()
    {
      std::lock_guard lock{mu};
      calls.clear();
      count.store(0U, std::memory_order_release);
    }
  } fault_rec;

  auto http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                         /*budget_bytes=*/k_64k,
                                         kx::HttpWaitMode::EPOLL,
                                         /*num_reactors=*/1,
                                         /*max_connections=*/2,
                                         /*min_segment_bytes=*/k_64k,
                                         /*max_segment_bytes=*/k_64k);
  http_opts.copy_poll_interval = 500us;
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts)), fault_rec.callback()};
  auto const obj = ctx.open(obj_url(server, "/parity.bin"));

  kt::ScopedStream stream;
  kt::ScopedDeviceBuffer dev{k_64k};

  // Warm up worker primary CUDA context cache on device 0.
  {
    kx::ReadSlice s{};
    s.range         = {0U, k_64k};
    s.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, s, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
  }

  // (a) Non-driver-dead fatal error on `cuCtxSetCurrent` during copy polling (simulating an
  //     async error from another device's previous context): MUST NOT settle or free staging while
  //     `StreamGate` holds active DMA, MUST fire `CudaFaultCallback`, and MUST settle cleanly with
  //     that CUDA error once `StreamGate` releases!
  {
    fault_rec.clear();
    kt::ScopedNonPrimaryContext other_ctx;
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    CUcontext primary_ctx{nullptr};
    CUdevice cu_dev{0};
    ASSERT_EQ(kvikio::cudaAPI::instance().DeviceGet(&cu_dev, 0), CUDA_SUCCESS);
    ASSERT_EQ(kvikio::cudaAPI::instance().DevicePrimaryCtxRetain(&primary_ctx, cu_dev),
              CUDA_SUCCESS);
    struct PrimaryGuard {
      CUdevice dev;
      ~PrimaryGuard() noexcept { (void)kvikio::cudaAPI::instance().DevicePrimaryCtxRelease(dev); }
    } const primary_guard{cu_dev};

    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_cnt;
    kt::ScopedCudaFault<&kvikio::cudaAPI::CtxSetCurrent> set_fault;

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.read(obj, slice, ropts));
    GateGuard gate_guard{gate};
    ASSERT_TRUE(kt::wait_until(
      [&] { return eq_cnt.script.total_calls.load(std::memory_order_acquire) >= 1U; }));

    // Trigger a worker-thread host-read callback that switches current context to `other_ctx` so
    // the next `try_complete_copy` tick executes `cuCtxSetCurrent(primary_ctx)`.
    set_fault.script.set_target_handle(primary_ctx);
    set_fault.script.set_error(CUDA_ERROR_CONTEXT_IS_DESTROYED, /*max_failures=*/1);

    std::vector<std::uint8_t> host_buf(4096, 0U);
    struct ContextSwitcher {
      CUcontext ctx;
      static void on_ready(std::span<kx::ReadyChunk const>, void* ud) noexcept
      {
        auto* self = static_cast<ContextSwitcher*>(ud);
        (void)kvikio::cudaAPI::instance().CtxSetCurrent(self->ctx);
      }
    } switcher{other_ctx.ctx};

    std::array<kx::ReadSlice, 1> host_slices{};
    host_slices[0].range       = {0U, host_buf.size()};
    host_slices[0].host_buffer = host_buf.data();
    auto const host_out        = kt::wait_for(ctx.batch_read(
      obj, host_slices, {}, kx::ReadyChunkCallback{&ContextSwitcher::on_ready, &switcher}));
    ASSERT_TRUE(host_out.succeeded()) << host_out.what();

    ASSERT_TRUE(kt::wait_until(
      [&] { return set_fault.script.injected_calls.load(std::memory_order_acquire) >= 1U; }));
    ASSERT_TRUE(
      kt::wait_until([&] { return fault_rec.count.load(std::memory_order_acquire) >= 1U; }));

    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(op.done()) << "settled while active DMA was still gated behind StreamGate!";

    {
      std::lock_guard lock{fault_rec.mu};
      ASSERT_GE(fault_rec.calls.size(), 1U);
      EXPECT_EQ(fault_rec.calls[0].first, 0);
      EXPECT_EQ(fault_rec.calls[0].second, CUDA_ERROR_CONTEXT_IS_DESTROYED);
    }

    gate.release();
    auto const out = op.wait(5s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_CONTEXT_IS_DESTROYED);
  }

  // (b) `cuEventQuery` returns `CUDA_ERROR_INVALID_CONTEXT` once while `bind_res.freshly_bound` is
  //     false on a named stream: `CopyPollMode::RECHECK_EVENT` must force rebind on the next tick
  //     and recover cleanly with SUCCESS (zero livelock, zero spurious error).
  {
    fault_rec.clear();
    kt::fill_device_sync(dev.data(), k_64k, 0x00U);
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_fault;
    eq_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, /*max_failures=*/1);

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), k_64k), payload);
    EXPECT_EQ(fault_rec.count.load(std::memory_order_acquire), 0U);
  }

  // (c) Non-fatal `cuEventQuery` error while `StreamGate` holds DMA: fires `CudaFaultCallback`
  //     early while still draining, keeps polling, and settles cleanly after `StreamGate` releases.
  {
    fault_rec.clear();
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_fault;
    eq_fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.read(obj, slice, ropts));
    GateGuard gate_guard{gate};
    ASSERT_TRUE(
      kt::wait_until([&] { return fault_rec.count.load(std::memory_order_acquire) >= 1U; }));
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(op.done()) << "settled before StreamGate released!";

    {
      std::lock_guard lock{fault_rec.mu};
      ASSERT_EQ(fault_rec.calls.size(), 1U);
      EXPECT_EQ(fault_rec.calls[0].first, 0);
      EXPECT_EQ(fault_rec.calls[0].second, CUDA_ERROR_INVALID_VALUE);
    }

    gate.release();
    auto const out = op.wait(5s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_INVALID_VALUE);
  }

  // (d) Pointer alias translation on `cuMemcpyBatchAsync`:
  //     (d1) When `CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM != 0`, steady-state
  //          batch copies skip `cuPointerGetAttribute` completely.
  //     (d2) When the attribute is 0 (or unqueryable, e.g. WSL2), a pre-submission
  //          `cuPointerGetAttribute` failure MUST settle immediately without waiting on
  //          `StreamGate`!
  if (kvikio::cudaAPI::instance().MemcpyBatchAsync) {
    int can_use_host_ptr = 0;
    CUdevice cu_dev{0};
    if (kvikio::cudaAPI::instance().DeviceGet(&cu_dev, 0) == CUDA_SUCCESS &&
        kvikio::cudaAPI::instance().DeviceGetAttribute(
          &can_use_host_ptr, CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM, cu_dev) ==
          CUDA_SUCCESS &&
        can_use_host_ptr != 0) {
      kt::ScopedCudaFault<&kvikio::cudaAPI::PointerGetAttribute> ptr_cnt;
      kx::ReadSlice slice{};
      slice.range         = {0U, k_64k};
      slice.device_buffer = dev.data();
      kx::ReadOptions ropts{};
      ropts.device_id = 0;
      ropts.stream    = stream.stream;
      auto const out  = kt::wait_for(ctx.read(obj, slice, ropts));
      ASSERT_TRUE(out.succeeded()) << out.what();
      EXPECT_EQ(ptr_cnt.script.total_calls.load(std::memory_order_acquire), 0U);
    }

    fault_rec.clear();
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    auto alias_http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                                 /*budget_bytes=*/k_64k,
                                                 kx::HttpWaitMode::EPOLL,
                                                 /*num_reactors=*/1,
                                                 /*max_connections=*/2,
                                                 /*min_segment_bytes=*/k_64k,
                                                 /*max_segment_bytes=*/k_64k);
    alias_http_opts.copy_poll_interval = 500us;
    kx::IoContext alias_ctx{make_remote_only_options(std::move(alias_http_opts)),
                            fault_rec.callback()};
    auto const alias_obj = alias_ctx.open(obj_url(server, "/parity.bin"));

    kt::ScopedCudaFault<&kvikio::cudaAPI::DeviceGetAttribute> dev_attr_fault;
    dev_attr_fault.script.set_error(CUDA_ERROR_INVALID_VALUE, /*max_failures=*/1);
    kt::ScopedCudaFault<&kvikio::cudaAPI::PointerGetAttribute> ptr_fault;
    ptr_fault.script.set_error(CUDA_ERROR_UNKNOWN, /*max_failures=*/1);

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(alias_ctx.read(alias_obj, slice, ropts));
    GateGuard gate_guard{gate};
    auto const out = op.wait(2s);
    ASSERT_EQ(out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(kt::extract_cuda_error(out.error), CUDA_ERROR_UNKNOWN);
    EXPECT_EQ(fault_rec.count.load(std::memory_order_acquire), 0U);
    gate.release();
  }
}

// -------------------------------------------------------------------------------------------------
// 11. Graceful `close()` drains in-flight H2D + `stop_token` cancels cleanly and releases staging

TEST_F(HttpGpuReadTest, graceful_close_drains_inflight_h2d_and_stop_token_cancels_cleanly)
{
  constexpr std::size_t k_64k  = std::size_t{64} << 10;
  constexpr std::size_t k_256k = std::size_t{256} << 10;
  auto const payload           = make_pattern(k_256k, 0xB4U);

  // (a) Graceful `close()` MUST wait for an active H2D copy in `copying` before returning/freeing
  //     staging blocks!
  {
    kt::loopback_range_server server{payload};
    auto http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                           /*budget_bytes=*/k_64k,
                                           kx::HttpWaitMode::EPOLL,
                                           1,
                                           2,
                                           k_64k,
                                           k_64k);
    http_opts.copy_poll_interval = 500us;
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_probe;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    auto const obj = ctx.open(obj_url(server, "/close-drain.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_64k};
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kx::ReadSlice slice{};
    slice.range         = {0U, k_64k};
    slice.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    auto op = kt::start(ctx.read(obj, slice, ropts));
    GateGuard gate_guard_op{gate};
    ASSERT_TRUE(kt::wait_until(
      [&] { return eq_probe.script.total_calls.load(std::memory_order_acquire) >= 1U; }));

    std::atomic<bool> close_finished{false};
    std::jthread closer([&] {
      auto const closed = kt::wait_for(ctx.close(), 10s);
      EXPECT_TRUE(closed.succeeded()) << closed.what();
      close_finished.store(true, std::memory_order_release);
    });
    GateGuard gate_guard_closer{gate};

    std::this_thread::sleep_for(40ms);
    EXPECT_FALSE(close_finished.load(std::memory_order_acquire))
      << "ctx.close() returned while GPU H2D DMA was still reading staging memory!";

    gate.release();
    closer.join();
    EXPECT_TRUE(close_finished.load(std::memory_order_acquire));
    auto const out = op.wait(5s);
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
  }

  // (b) `stop_token` cancels a multi-segment pure-device read while GET #1 is held on server,
  //     suppresses DEVICE, releases all staging blocks, and subsequent read succeeds!
  {
    auto body_ctl = std::make_shared<kt::range_response_control>();
    kt::response_release_guard release_guard{body_ctl};
    kt::range_fault_policy fault{};
    fault.body.control          = body_ctl;
    fault.body.chunk_bytes      = 1024U;
    fault.body.hold_after_bytes = 1024U;
    kt::loopback_range_server server{payload, fault};

    auto http_opts = make_gpu_http_options(/*block_bytes=*/k_64k,
                                           /*budget_bytes=*/k_64k,
                                           kx::HttpWaitMode::EPOLL,
                                           1,
                                           2,
                                           k_64k,
                                           k_64k);
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    auto const obj = ctx.open(obj_url(server, "/stop-gpu.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_256k};
    ChunkRecorder recorder;

    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, k_256k};
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    stdexec::inplace_stop_source stop_src;
    auto op = kt::start_with_stop(ctx.batch_read(obj, slices, ropts, recorder.callback()),
                                  stop_src.get_token());

    ASSERT_TRUE(body_ctl->wait_for_holds(1U, 5s));
    stop_src.request_stop();

    auto const out = op.wait(5s);
    body_ctl->release_all();
    EXPECT_TRUE(out.stopped()) << "expected STOPPED, got: " << out.what();
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);

    // Confirm staging block was released by issuing a fresh pure-device read on a non-held server.
    kt::loopback_range_server server2{payload};
    auto const obj2 = ctx.open(obj_url(server2, "/after-stop.bin"));
    kt::ScopedDeviceBuffer dev2{k_64k};
    kx::ReadSlice slice2{};
    slice2.range         = {0U, k_64k};
    slice2.device_buffer = dev2.data();
    kx::ReadOptions ropts2{};
    ropts2.device_id = 0;
    ropts2.stream    = stream.stream;
    auto const out2  = kt::wait_for(ctx.read(obj2, slice2, ropts2));
    ASSERT_TRUE(out2.succeeded()) << out2.what();
    EXPECT_EQ(kt::copy_device_elsewhere(dev2.data(), k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
  }

  // (c) `stop_token` cancellation while segment 1 is actively in `copying` behind `StreamGate`
  //     AND segment 2+ are parked in `staging_wait`: parked segments abort immediately without
  //     issuing GETs, active DMA finishes cleanly before settling STOPPED, DEVICE is suppressed,
  //     and the staging block is returned for reuse!
  {
    kt::loopback_range_server server{payload};
    auto http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                           /*budget_bytes=*/k_64k,
                                           kx::HttpWaitMode::EPOLL,
                                           1,
                                           2,
                                           k_64k,
                                           k_64k);
    http_opts.copy_poll_interval = 500us;
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_probe;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    auto const obj = ctx.open(obj_url(server, "/stop-copying-and-parked.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_256k};
    kt::ScopedDeviceBuffer dev2{k_64k};
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    ChunkRecorder recorder;
    std::array<kx::ReadSlice, 1> slices{};
    slices[0].range         = {0U, k_256k};
    slices[0].device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    stdexec::inplace_stop_source stop_src;
    auto op = kt::start_with_stop(ctx.batch_read(obj, slices, ropts, recorder.callback()),
                                  stop_src.get_token());
    GateGuard gate_guard{gate};

    // Deterministically prove segment 1 is in `copying` AND segment 2 is parked in `staging_wait`.
    ASSERT_TRUE(kt::wait_until(
      [&] { return eq_probe.script.total_calls.load(std::memory_order_acquire) >= 1U; }));
    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().staging_waits >= 1U; }));

    stop_src.request_stop();
    std::this_thread::sleep_for(30ms);
    EXPECT_FALSE(op.done()) << "settled while segment 1 H2D DMA was still held behind StreamGate!";

    gate.release();
    auto const out = op.wait(5s);
    EXPECT_TRUE(out.stopped()) << "expected STOPPED, got: " << out.what();
    EXPECT_EQ(recorder.count(kx::MemoryKind::DEVICE), 0U);
    EXPECT_EQ(server.get_requests().size(), 1U)
      << "parked segments in staging_wait should have been canceled without issuing GETs";

    // Confirm the sole staging block was cleanly returned after segment 1's DMA finished.
    kx::ReadSlice slice2{};
    slice2.range         = {0U, k_64k};
    slice2.device_buffer = dev2.data();
    auto const out2      = kt::wait_for(ctx.read(obj, slice2, ropts));
    ASSERT_TRUE(out2.succeeded()) << out2.what();
    EXPECT_EQ(kt::copy_device_elsewhere(dev2.data(), k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
  }
}

// -------------------------------------------------------------------------------------------------
// 11b. [B-23] O(1) lock-held intrusive intake + O(N) staging bypass + O(N) interleaved cancel

TEST_F(HttpGpuReadTest, staging_bypass_preserves_device_fifo_and_low_credit)
{
  constexpr std::size_t block = 65536U;
  for (auto mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto const data = make_pattern(block);
    kt::loopback_range_server server{data};
    auto opts                  = make_gpu_http_options(block, block, mode, 1, 2);
    opts.hold_slot_during_copy = false;
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> query;
    kx::IoContext ctx{make_remote_only_options(std::move(opts))};
    auto const obj = ctx.open(obj_url(server, "/credit.bin"));
    kt::ScopedStream stream;
    kt::ScopedStream older_stream;
    kt::ScopedDeviceBuffer dst{block};
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    kx::ReadOptions high{};
    high.device_id = 0;
    high.stream    = stream.stream;
    high.priority  = kx::IoPriority::HIGH;
    auto device    = [&](std::size_t offset) {
      kx::ReadSlice slice{};
      slice.range         = {offset, 1024U};
      slice.device_buffer = static_cast<char*>(dst.data()) + offset;
      return slice;
    };
    auto hold = kt::start(ctx.read(obj, device(0), high));
    GateGuard release{gate};
    ASSERT_TRUE(kt::wait_until([&] { return query.script.total_calls.load() > 0; }));

    std::array<kx::ReadSlice, 9> older{};
    for (std::size_t i = 0; i < older.size(); ++i) {
      older[i] = device((i + 1) * 1024U);
    }
    kt::StreamGate first_high;
    first_high.enqueue_on(older_stream.stream);
    auto older_opts   = high;
    older_opts.stream = older_stream.stream;
    auto queued       = kt::start(ctx.batch_read(obj, older, older_opts));
    std::array<char, 1024> host{};
    std::array<kx::ReadSlice, 2> mixed{{{{10240U, 1024U}, host.data()}, device(11264U)}};
    auto bypass = kt::start(ctx.batch_read(obj, mixed, high));
    EXPECT_TRUE(kt::wait_until([&] { return server.get_count() == 2U; }));
    auto low     = high;
    low.priority = kx::IoPriority::LOW;
    auto waiting = kt::start(ctx.read(obj, device(12288U), low));
    GateGuard unblock_first{first_high};
    GateGuard unblock_hold{gate};
    gate.release();
    // Host functions on different streams can be serialized by the CUDA driver.
    EXPECT_TRUE(first_high.wait_entered());
    EXPECT_TRUE(kt::wait_until([&] { return server.get_count() == 3U; }));
    // A younger LOW host request may bypass but must not spend the older LOW device turn.
    std::array<char, 1024> younger{};
    auto host_op = kt::start(ctx.read(obj, kx::ReadSlice{{13312U, 1024U}, younger.data()}, low));
    EXPECT_TRUE(host_op.wait(3s).succeeded());
    first_high.release();
    EXPECT_TRUE(hold.wait().succeeded());
    EXPECT_TRUE(queued.wait().succeeded());
    EXPECT_TRUE(bypass.wait().succeeded());
    EXPECT_TRUE(waiting.wait().succeeded());
    auto const requests = server.get_requests();
    std::array<std::size_t, 14> const expected{0, 10, 1, 13, 2, 3, 4, 5, 6, 7, 8, 12, 9, 11};
    ASSERT_EQ(requests.size(), expected.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      ASSERT_EQ(requests[i].ranges.size(), 1U);
      auto const range = parse_range_header(requests[i].ranges.front());
      ASSERT_TRUE(range.has_value());
      EXPECT_EQ(range->first, 1024U * expected[i]) << "GET " << i;
    }
  }
}

TEST_F(HttpGpuReadTest, intrusive_intake_o1_lock_staging_bypass_and_linear_interleaved_cancel)
{
  IntakeObserverCounters g_obs;
  struct ObsGuard {
    ~ObsGuard() noexcept
    {
      kx::detail::http::set_intake_observer_for_testing(nullptr);
      g_intake_obs_active = nullptr;
    }
  } const obs_guard;
  g_intake_obs_active = &g_obs;
  kx::detail::http::set_intake_observer_for_testing(&IntakeObserverCounters::record);

  constexpr std::size_t k_64k = std::size_t{64} << 10;
  auto const payload          = make_pattern(k_64k, 0x7DU);
  kt::loopback_range_server server{payload};

  // (a) Staging saturation: 256 queued pure-device reads ahead of 64 pure-host reads.
  //     All 64 host reads bypass while staging is blocked behind StreamGate; lock-held steps per
  //     lock acquisition stay <= 1 (strict O(1)) and total private visits stay linear O(N)
  //     (old O(N^2) scanned 256 * 64 = 16,384 times under `_intake_mutex`).
  {
    g_obs.reset();
    auto http_opts               = make_gpu_http_options(/*block_bytes=*/k_64k,
                                           /*budget_bytes=*/k_64k,
                                           kx::HttpWaitMode::EPOLL,
                                           /*num_reactors=*/1,
                                           /*max_connections=*/8,
                                           /*min_segment_bytes=*/k_64k,
                                           /*max_segment_bytes=*/k_64k);
    http_opts.copy_poll_interval = 500us;
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventQuery> eq_probe;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    auto const obj = ctx.open(obj_url(server, "/b23-bypass.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer hold_dev{k_64k};
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kx::ReadOptions gpu_opts{};
    gpu_opts.device_id = 0;
    gpu_opts.stream    = stream.stream;
    kx::ReadSlice hold_slice{};
    hold_slice.range         = {0U, k_64k};
    hold_slice.device_buffer = hold_dev.data();
    auto hold_op             = kt::start(ctx.read(obj, hold_slice, gpu_opts));
    GateGuard release_hold{gate};
    ASSERT_TRUE(kt::wait_until(
      [&] { return eq_probe.script.total_calls.load(std::memory_order_acquire) >= 1U; }));

    constexpr std::size_t k_staged   = 256U;
    constexpr std::size_t k_unstaged = 64U;
    kt::ScopedDeviceBuffer batch_dev{k_64k};
    std::vector<stdexec::inplace_stop_source> gpu_stops(k_staged);
    using ReadSender = decltype(ctx.read(obj, hold_slice, gpu_opts));
    struct StoppableBox {
      kt::Started<ReadSender, kt::StoppableTestReceiver> op;
      StoppableBox(ReadSender&& s, stdexec::inplace_stop_token tok)
        : op(kt::start_with_stop(std::move(s), tok))
      {
      }
    };
    struct StartedBox {
      kt::Started<ReadSender> op;
      explicit StartedBox(ReadSender&& s) : op(kt::start(std::move(s))) {}
    };
    std::vector<std::unique_ptr<StoppableBox>> gpu_ops;
    GateGuard release_gpu{gate};
    gpu_ops.reserve(k_staged);
    kx::ReadSlice gpu_slice{};
    gpu_slice.range         = {0U, 4096U};
    gpu_slice.device_buffer = batch_dev.data();
    for (std::size_t i = 0; i < k_staged; ++i) {
      gpu_ops.push_back(std::make_unique<StoppableBox>(ctx.read(obj, gpu_slice, gpu_opts),
                                                       gpu_stops[i].get_token()));
    }

    std::vector<std::vector<std::uint8_t>> host_bufs(k_unstaged,
                                                     std::vector<std::uint8_t>(4096U, 0U));
    std::vector<std::unique_ptr<StartedBox>> host_ops;
    GateGuard release_host{gate};
    host_ops.reserve(k_unstaged);
    for (std::size_t i = 0; i < k_unstaged; ++i) {
      host_ops.push_back(std::make_unique<StartedBox>(
        ctx.read(obj, kx::ReadSlice{{0U, 4096U}, host_bufs[i].data()})));
    }

    // All 64 host reads MUST bypass the 256 queued GPU reads while staging is still held!
    for (std::size_t i = 0; i < k_unstaged; ++i) {
      auto const r = host_ops[i]->op.wait(10s);
      ASSERT_TRUE(r.succeeded()) << "host read " << i << ": " << r.what();
      EXPECT_EQ(std::memcmp(host_bufs[i].data(), payload.data(), 4096U), 0);
    }

    EXPECT_LE(g_obs.max_lock_steps.load(std::memory_order_relaxed), 1U);
    EXPECT_LT(g_obs.total_private_visits.load(std::memory_order_relaxed),
              (k_staged + k_unstaged) * 4U)
      << "bypass visits grew super-linearly (expected O(N), not O(N^2))";

    // Cancel trailing GPU reads and release gate so leading GPU reads complete cleanly.
    constexpr std::size_t k_keep_gpu = 8U;
    for (std::size_t i = k_keep_gpu; i < k_staged; ++i) {
      gpu_stops[i].request_stop();
    }
    gate.release();
    ASSERT_TRUE(hold_op.wait(10s).succeeded());
    for (std::size_t i = 0; i < k_staged; ++i) {
      auto const r = gpu_ops[i]->op.wait(10s);
      if (i < k_keep_gpu) {
        ASSERT_TRUE(r.succeeded()) << "gpu read " << i << ": " << r.what();
      } else {
        EXPECT_TRUE(r.stopped()) << "gpu read " << i << ": " << r.what();
      }
    }
    EXPECT_LE(g_obs.max_lock_steps.load(std::memory_order_relaxed), 1U);
  }

  // (b) Interleaved cancellation of queued requests (180 canceled, 20 survivors) + survivor FIFO +
  //     reentrant enqueue-then-stop from inside a cancellation callback: O(1) lock-held steps,
  //     O(N) private visits, single completion per op, exact survivor FIFO!
  {
    g_obs.reset();
    auto body_ctl = std::make_shared<kt::range_response_control>();
    kt::range_fault_policy fault{};
    fault.body.control          = body_ctl;
    fault.body.chunk_bytes      = 1024U;
    fault.body.hold_after_bytes = 1024U;
    kt::loopback_range_server held_server{payload, fault};

    auto http_opts = make_gpu_http_options(/*block_bytes=*/k_64k,
                                           /*budget_bytes=*/k_64k,
                                           kx::HttpWaitMode::EPOLL,
                                           /*num_reactors=*/1,
                                           /*max_connections=*/1,
                                           /*min_segment_bytes=*/k_64k,
                                           /*max_segment_bytes=*/k_64k);
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    auto const obj = ctx.open(obj_url(held_server, "/b23-cancel.bin"));

    // Hold the single connection so all subsequent requests stay queued in worker-private intake.
    std::vector<std::uint8_t> blocker_buf(4096U, 0U);
    auto blocker_op = kt::start(ctx.read(obj, kx::ReadSlice{{0U, 4096U}, blocker_buf.data()}));
    kt::response_release_guard release_blocker{body_ctl};
    ASSERT_TRUE(body_ctl->wait_for_holds(1U, 5s));

    constexpr std::size_t k_n = 200U;
    auto const is_survivor    = [](std::size_t i) noexcept { return (i % 10U) == 1U; };
    std::vector<std::vector<std::uint8_t>> bufs(k_n, std::vector<std::uint8_t>(256U, 0U));
    stdexec::inplace_stop_source cancel_stop;
    stdexec::inplace_stop_source keep_stop;
    std::vector<std::size_t> survivor_order;
    std::mutex order_mu;

    struct CallbackRecv {
      using receiver_concept = stdexec::receiver_t;
      struct Shared {
        stdexec::inplace_stop_source* stop_src{nullptr};
        std::function<void()> on_value;
        std::function<void()> on_stopped;
        std::atomic<int> completions{0};
        std::atomic<int> values{0};
        std::atomic<int> stops{0};
        std::atomic<int> errors{0};
        std::mutex mu;
        std::condition_variable cv;
      };
      struct Env {
        stdexec::inplace_stop_source* src;
        auto query(stdexec::get_stop_token_t) const noexcept { return src->get_token(); }
      };
      Shared* shared;
      [[nodiscard]] Env get_env() const noexcept { return Env{shared->stop_src}; }
      void set_value(std::size_t) && noexcept
      {
        if (shared->on_value) { shared->on_value(); }
        shared->values.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lock{shared->mu};
        shared->completions.fetch_add(1, std::memory_order_release);
        shared->cv.notify_all();
      }
      void set_error(std::exception_ptr) && noexcept
      {
        shared->errors.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lock{shared->mu};
        shared->completions.fetch_add(1, std::memory_order_release);
        shared->cv.notify_all();
      }
      void set_stopped() && noexcept
      {
        if (shared->on_stopped) { shared->on_stopped(); }
        shared->stops.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lock{shared->mu};
        shared->completions.fetch_add(1, std::memory_order_release);
        shared->cv.notify_all();
      }
    };

    // Reentrant child started & immediately stopped from inside canceled op 0's callback.
    std::vector<std::uint8_t> reentrant_buf(256U, 0U);
    stdexec::inplace_stop_source reentrant_stop;
    CallbackRecv::Shared reentrant_shared{};
    reentrant_shared.stop_src = &reentrant_stop;
    auto reentrant_op =
      stdexec::connect(ctx.read(obj, kx::ReadSlice{{0U, 256U}, reentrant_buf.data()}),
                       CallbackRecv{&reentrant_shared});
    std::atomic<bool> reentrant_started{false};

    using CancelSender = decltype(ctx.read(obj, kx::ReadSlice{{0U, 256U}, bufs[0].data()}));
    using OpState = decltype(stdexec::connect(std::declval<CancelSender>(), CallbackRecv{nullptr}));
    struct OpHolder {
      OpState op;
      OpHolder(CancelSender&& s, CallbackRecv r) : op(stdexec::connect(std::move(s), std::move(r)))
      {
      }
    };
    static std::atomic<bool> pause_worker{false};
    static std::atomic<bool> paused{false};
    paused.store(false);
    pause_worker.store(true);
    struct PauseGuard {
      ~PauseGuard()
      {
        pause_worker.store(false);
        http::set_transport_test_hook_for_testing(nullptr);
      }
    } const resume;
    http::set_transport_test_hook_for_testing([](auto&, bool init) noexcept {
      if (!init && pause_worker.load(std::memory_order_acquire)) {
        paused.store(true, std::memory_order_release);
        while (pause_worker.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        return true;
      }
      return false;
    });
    std::vector<CallbackRecv::Shared> shared(k_n);
    std::vector<std::unique_ptr<OpHolder>> ops;
    // On a failed assertion release both barriers and drain before borrowed receivers die.
    struct DrainGuard {
      kx::IoContext& ctx;
      kt::range_response_control& body;
      ~DrainGuard()
      {
        pause_worker.store(false);
        body.release_all();
        (void)kt::wait_for(ctx.close());
      }
    } const drain{ctx, *body_ctl};
    ops.reserve(k_n);
    for (std::size_t i = 0; i < k_n; ++i) {
      shared[i].stop_src = is_survivor(i) ? &keep_stop : &cancel_stop;
      if (is_survivor(i)) {
        shared[i].on_value = [&, idx = i] {
          std::lock_guard lock{order_mu};
          survivor_order.push_back(idx);
        };
      } else if (i == 0U) {
        shared[i].on_stopped = [&] {
          if (!reentrant_started.exchange(true, std::memory_order_acq_rel)) {
            stdexec::start(reentrant_op);
            reentrant_stop.request_stop();
          }
        };
      }
      ops.push_back(std::make_unique<OpHolder>(
        ctx.read(obj, kx::ReadSlice{{0U, 256U}, bufs[i].data()}), CallbackRecv{&shared[i]}));
      stdexec::start(ops.back()->op);
      if (i == 0) {
        // A saturated worker can go to sleep after loading the previous hook.
        // Force a pass even if it saw the enqueue just before publishing sleep.
        kx::detail::IoContextAccess::impl(ctx).get_remote_transport()->wake();
        ASSERT_TRUE(kt::wait_until([] { return paused.load(); }));
      }
    }

    // Keep the worker at the pass boundary until all 180 stop callbacks have returned.
    // Otherwise the number of independently triggered sweeps depends on thread scheduling.
    cancel_stop.request_stop();
    pause_worker.store(false, std::memory_order_release);

    // All canceled requests + reentrant child MUST settle while blocker still holds the conn!
    for (std::size_t i = 0; i < k_n; ++i) {
      if (is_survivor(i)) { continue; }
      std::unique_lock lock{shared[i].mu};
      ASSERT_TRUE(shared[i].cv.wait_for(
        lock, 5s, [&] { return shared[i].completions.load(std::memory_order_acquire) >= 1; }));
      EXPECT_EQ(shared[i].completions.load(), 1);
      EXPECT_EQ(shared[i].stops.load(), 1);
      EXPECT_EQ(shared[i].values.load(), 0);
      EXPECT_EQ(shared[i].errors.load(), 0);
    }
    {
      std::unique_lock lock{reentrant_shared.mu};
      ASSERT_TRUE(reentrant_shared.cv.wait_for(lock, 5s, [&] {
        return reentrant_shared.completions.load(std::memory_order_acquire) >= 1;
      }));
      EXPECT_EQ(reentrant_shared.completions.load(), 1);
      EXPECT_EQ(reentrant_shared.stops.load(), 1);
    }

    // One intake and one compaction, plus the reentrant intake and survivor pass.
    EXPECT_LE(g_obs.max_lock_steps.load(std::memory_order_relaxed), 1U);
    EXPECT_LE(g_obs.max_private_visits_per_call.load(std::memory_order_relaxed), k_n + 2U);
    EXPECT_LT(g_obs.total_private_visits.load(std::memory_order_relaxed), k_n * 3U)
      << "interleaved cancellation visits exceeded linear bound";

    // Release blocker -> all 20 survivors complete in exact FIFO order (1, 11, 21, ..., 191).
    body_ctl->release_all();
    ASSERT_TRUE(blocker_op.wait(10s).succeeded());
    for (std::size_t i = 0; i < k_n; ++i) {
      if (!is_survivor(i)) { continue; }
      std::unique_lock lock{shared[i].mu};
      ASSERT_TRUE(shared[i].cv.wait_for(
        lock, 10s, [&] { return shared[i].completions.load(std::memory_order_acquire) >= 1; }));
      EXPECT_EQ(shared[i].completions.load(), 1);
      EXPECT_EQ(shared[i].values.load(), 1);
      EXPECT_EQ(shared[i].stops.load(), 0);
      EXPECT_EQ(shared[i].errors.load(), 0);
    }
    ASSERT_EQ(survivor_order.size(), k_n / 10U);
    for (std::size_t j = 0; j < survivor_order.size(); ++j) {
      EXPECT_EQ(survivor_order[j], 10U * j + 1U) << "survivor FIFO broken at position " << j;
    }
    EXPECT_LE(g_obs.max_lock_steps.load(std::memory_order_relaxed), 1U);
  }
}

// -------------------------------------------------------------------------------------------------
// 12. Optional env-gated real S3 end-to-end GPU verification (`KVIKIO_TEST_S3_URI`)

TEST_F(HttpGpuReadTest, real_s3_gpu_read_if_configured)
{
  auto const env_or_empty = [](char const* name) -> std::string {
    char const* const v = std::getenv(name);
    return v != nullptr ? std::string{v} : std::string{};
  };

  auto const s3_uri = env_or_empty("KVIKIO_TEST_S3_URI");
  if (s3_uri.empty()) {
    GTEST_SKIP() << "set KVIKIO_TEST_S3_URI (and AWS credentials/region) to run real S3 GPU test";
  }
  auto const access_key = env_or_empty("AWS_ACCESS_KEY_ID");
  auto const secret_key = env_or_empty("AWS_SECRET_ACCESS_KEY");
  auto region           = env_or_empty("AWS_REGION");
  if (region.empty()) { region = env_or_empty("AWS_DEFAULT_REGION"); }
  if (access_key.empty() || secret_key.empty() || region.empty()) {
    GTEST_SKIP() << "AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, and AWS_REGION required";
  }

  kx::S3Credentials creds{};
  creds.access_key_id     = access_key;
  creds.secret_access_key = secret_key;
  creds.session_token     = env_or_empty("AWS_SESSION_TOKEN");
  auto const endpoint     = env_or_empty("AWS_ENDPOINT_URL");

  auto http_opts       = make_gpu_http_options(/*block_bytes=*/std::size_t{1} << 20,
                                         /*budget_bytes=*/std::size_t{2} << 20,
                                         kx::HttpWaitMode::EPOLL,
                                         /*num_reactors=*/1,
                                         /*max_connections=*/4,
                                         /*min_segment_bytes=*/std::size_t{1} << 20,
                                         /*max_segment_bytes=*/std::size_t{4} << 20);
  http_opts.authorizer = std::make_shared<kx::SigV4HeaderAuthorizer>(creds, region, endpoint);
  http_opts.tls.verify = true;

  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
  auto const obj = ctx.open(s3_uri);
  ASSERT_GT(obj.size(), 0U);
  auto const read_len = std::min<std::size_t>(obj.size(), std::size_t{3} << 20);

  kt::ScopedStream stream;
  std::vector<std::uint8_t> ref_host(read_len, 0xEEU);
  {
    kx::ReadSlice s{};
    s.range        = {0U, read_len};
    s.host_buffer  = ref_host.data();
    auto const out = kt::wait_for(ctx.read(obj, s));
    ASSERT_TRUE(out.succeeded()) << out.what();
  }

  // Pure-device read (multi-segment if object > 2 MiB) matches host read byte-for-byte.
  {
    kt::ScopedDeviceBuffer dev{read_len};
    kx::ReadSlice s{};
    s.range         = {0U, read_len};
    s.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, s, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), read_len), ref_host);
  }

  // Pinned dual-target read matches host read byte-for-byte on both host and GPU.
  {
    kt::ScopedPinnedBuffer host{read_len};
    kt::ScopedDeviceBuffer dev{read_len};
    kx::ReadSlice s{};
    s.range         = {0U, read_len};
    s.host_buffer   = host.data();
    s.device_buffer = dev.data();
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto const out  = kt::wait_for(ctx.read(obj, s, ropts));
    ASSERT_TRUE(out.succeeded()) << out.what();
    EXPECT_EQ(std::vector<std::uint8_t>(host.data(), host.data() + read_len), ref_host);
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), read_len), ref_host);
  }
}

namespace {

class HttpTestDynamicAllocator final : public kx::HostStagingAllocator {
 public:
  HttpTestDynamicAllocator(std::size_t total_blocks,
                           std::size_t block_bytes,
                           std::size_t initial_per_reactor,
                           std::chrono::milliseconds timeout = std::chrono::milliseconds{100})
    : _slab{total_blocks, block_bytes},
      _block_bytes{block_bytes},
      _initial_per_reactor{initial_per_reactor},
      _timeout{timeout},
      _cap{total_blocks}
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
    if (inject_error != nullptr) {
      auto err     = inject_error;
      inject_error = nullptr;
      return {kx::HostStagingAllocStatus::ERROR, err};
    }
    if (_borrowed + out_blocks.size() > _cap || _free.size() < out_blocks.size()) {
      return {kx::HostStagingAllocStatus::POOL_EXHAUSTED, nullptr};
    }
    for (std::size_t i = 0; i < out_blocks.size(); ++i) {
      out_blocks[i] = _free.back();
      _free.pop_back();
    }
    _borrowed += out_blocks.size();
    return {kx::HostStagingAllocStatus::OK, nullptr};
  }

  void return_blocks(kx::HostStagingDomainSpec const& /*domain*/,
                     std::span<void* const> blocks) noexcept override
  {
    return_calls.fetch_add(1U, std::memory_order_relaxed);
    std::lock_guard lock{_mu};
    for (void* const ptr : blocks) {
      _free.push_back(ptr);
    }
    _borrowed -= blocks.size();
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

  void set_cap(std::size_t cap)
  {
    std::lock_guard lock{_mu};
    _cap = cap;
  }

  [[nodiscard]] std::size_t borrowed_count() const
  {
    std::lock_guard lock{_mu};
    return _borrowed;
  }

  std::atomic<std::size_t> alloc_calls{0};
  std::atomic<std::size_t> return_calls{0};
  std::atomic<bool> under_pressure{false};
  mutable std::mutex _mu;
  std::exception_ptr inject_error{};

 private:
  kt::ExternalStagingSlab _slab;
  std::size_t _block_bytes;
  std::size_t _initial_per_reactor;
  std::chrono::milliseconds _timeout;
  std::chrono::milliseconds _pressure_timeout{std::chrono::milliseconds{100}};
  std::size_t _cap;
  std::size_t _borrowed{0};
  std::vector<void*> _free;
};

}  // namespace

TEST_F(HttpGpuReadTest, dynamic_staging_grow_65_concurrent_hold_slot_reclaim_and_errors)
{
  constexpr std::size_t k_64k = std::size_t{64} << 10;
  auto const payload          = make_pattern(k_64k * 4U, 0x33U);
  kt::loopback_range_server server{payload};

  // 1. T3-6 + R3-1: 65 concurrent 64 KiB pure-device GETs with `hold_slot_during_copy = true`,
  //    65 connection slots, only 2 initial blocks -> grows dynamically to 65 blocks with ZERO
  //    staging_waits while StreamGate holds all 65 H2D DMAs, then reclaims to 0 while keeping
  //    HTTP keep-alive connections open!
  {
    auto alloc = std::make_shared<HttpTestDynamicAllocator>(
      /*total_blocks=*/68U, k_64k, /*initial_per_reactor=*/2U, std::chrono::milliseconds{100});
    kx::IoContextOptions opts{};
    opts.enable_local           = false;
    opts.host_staging_allocator = alloc;
    opts.http.emplace();
    opts.http->num_reactors          = 1U;
    opts.http->max_connections       = 65U;
    opts.http->queue_depth           = 132U;
    opts.http->min_segment_bytes     = k_64k;
    opts.http->max_segment_bytes     = k_64k;
    opts.http->hold_slot_during_copy = true;
    opts.http->copy_poll_interval    = std::chrono::microseconds{250};

    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 2U * k_64k);
    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), 2U * k_64k);
    auto const obj = ctx.open(obj_url(server, "/dyn-65.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer devs{65U * k_64k};
    auto dev_at = [&](std::size_t i) {
      return static_cast<std::uint8_t*>(devs.data()) + i * k_64k;
    };

    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());

    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    kt::ScopedCudaFault<&kvikio::cudaAPI::EventRecord> recorded;
    using StartedOp =
      decltype(kt::start(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev_at(0)}, ropts)));
    std::vector<std::optional<StartedOp>> ops(65U);
    GateGuard guard{gate};
    for (std::size_t i = 0; i < 65U; ++i) {
      std::size_t const off = (i % 4U) * k_64k;
      ops[i].emplace(
        kt::start(ctx.read(obj, kx::ReadSlice{{off, k_64k}, nullptr, {}, dev_at(i)}, ropts)));
    }

    ASSERT_TRUE(kt::wait_until([&] { return recorded.script.total_calls.load() >= 65U; }, 5s));
    EXPECT_EQ(ctx.host_staging_bytes(), 65U * k_64k);
    EXPECT_EQ(ctx.http_stats().staging_waits, 0U);
    for (auto const& op : ops) {
      EXPECT_FALSE(op->done());
    }

    gate.release();
    for (std::size_t i = 0; i < 65U; ++i) {
      auto const out = ops[i]->wait(5s);
      ASSERT_TRUE(out.succeeded()) << out.what();
      EXPECT_EQ(*out.value, k_64k);
      std::size_t const off = (i % 4U) * k_64k;
      EXPECT_EQ(kt::copy_device_elsewhere(dev_at(i), k_64k),
                std::vector<std::uint8_t>(payload.begin() + off, payload.begin() + off + k_64k));
    }

    // Idle reclaim returns ALL 65 blocks to 0 while keeping keep-alive connections open!
    auto const conns_before_reclaim = server.accepted_connection_count();
    ASSERT_TRUE(kt::wait_until([&] { return ctx.host_staging_bytes() == 0U; }, 3s));
    ASSERT_TRUE(kt::wait_until([&] { return alloc->borrowed_count() == 0U; }, 3s));

    // Subsequent pure-device read re-borrows and reuses an existing keep-alive connection.
    auto const after_reclaim =
      kt::wait_for(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev_at(0)}, ropts));
    ASSERT_TRUE(after_reclaim.succeeded()) << after_reclaim.what();
    EXPECT_EQ(server.accepted_connection_count(), conns_before_reclaim);
    EXPECT_EQ(kt::copy_device_elsewhere(dev_at(0), k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
    ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
    EXPECT_EQ(alloc->held_bytes(), 0U);
  }

  // 2. POOL_EXHAUSTED parking (zero repeated upstream calls during HOST bypass!) vs ERROR
  //    (std::bad_alloc fails immediately while preserving in-flight DMA leases).
  {
    auto alloc = std::make_shared<HttpTestDynamicAllocator>(
      /*total_blocks=*/4U, k_64k, /*initial_per_reactor=*/2U, std::chrono::milliseconds{500});
    alloc->set_cap(2U);

    kx::IoContextOptions opts{};
    opts.enable_local           = false;
    opts.host_staging_allocator = alloc;
    opts.http.emplace();
    opts.http->num_reactors          = 1U;
    opts.http->max_connections       = 8U;
    opts.http->min_segment_bytes     = 4U * k_64k;
    opts.http->max_segment_bytes     = 4U * k_64k;
    opts.http->hold_slot_during_copy = true;
    opts.http->copy_poll_interval    = std::chrono::microseconds{250};

    kx::IoContext ctx{opts};
    auto const obj = ctx.open(obj_url(server, "/dyn-oom.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev1{k_64k};
    kt::ScopedDeviceBuffer dev2{k_64k};
    kt::ScopedDeviceBuffer dev3{k_64k};
    kt::ScopedDeviceBuffer dev4{k_64k};

    kt::ScopedDeviceBuffer large{4U * k_64k};
    kt::StreamGate gate;
    gate.enqueue_on(stream.stream);
    ASSERT_TRUE(gate.wait_entered());
    kt::ScopedCudaFault<&kvikio::cudaAPI::EventRecord> rec_probe;

    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    // Hold one block and then both available blocks behind StreamGate.
    auto hold1 =
      kt::start(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev1.data()}, ropts));
    GateGuard guard1{gate};
    ASSERT_TRUE(kt::wait_until([&] { return rec_probe.script.total_calls.load() >= 1U; }, 5s));

    // One cached block and one outstanding DMA cannot satisfy a four-block GET.
    // No parking, segment splitting or second upstream attempt is possible here.
    auto const calls   = alloc->alloc_calls.load();
    auto const too_big = kt::wait_for(
      ctx.read(obj, kx::ReadSlice{{0U, 4U * k_64k}, nullptr, {}, large.data()}, ropts));
    ASSERT_NE(too_big.error, nullptr);
    EXPECT_TRUE(kt::throws_system_error([&] { std::rethrow_exception(too_big.error); },
                                        std::errc::not_enough_memory));
    EXPECT_EQ(alloc->alloc_calls.load(), calls + 1U);
    EXPECT_EQ(ctx.http_stats().staging_waits, 0U);
    EXPECT_FALSE(hold1.done());

    auto hold2 =
      kt::start(ctx.read(obj, kx::ReadSlice{{k_64k, k_64k}, nullptr, {}, dev2.data()}, ropts));
    GateGuard guard{gate};
    ASSERT_TRUE(kt::wait_until([&] { return rec_probe.script.total_calls.load() >= 2U; }, 5s));

    // 3rd pure-device read hits POOL_EXHAUSTED -> parks after EXACTLY ONE upstream call!
    auto const allocs_before_3rd = alloc->alloc_calls.load();
    auto parked =
      kt::start(ctx.read(obj, kx::ReadSlice{{2U * k_64k, k_64k}, nullptr, {}, dev3.data()}, ropts));
    GateGuard guard_parked{gate};
    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().staging_waits >= 1U; }, 5s));
    EXPECT_EQ(alloc->alloc_calls.load(), allocs_before_3rd + 1U);

    // 4 unrelated HOST reads bypass cleanly and MUST NOT re-call upstream allocate_blocks()!
    std::vector<std::uint8_t> hbuf(k_64k, 0U);
    for (int i = 0; i < 4; ++i) {
      auto const hr = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, hbuf.data()}));
      ASSERT_TRUE(hr.succeeded()) << hr.what();
      EXPECT_EQ(hbuf, std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
    }
    EXPECT_EQ(alloc->alloc_calls.load(), allocs_before_3rd + 1U);
    EXPECT_FALSE(parked.done());

    // Release StreamGate -> hold1/hold2 feed reservation directly, parked succeeds with 0 extra
    // upstream calls!
    gate.release();
    ASSERT_TRUE(hold1.wait(5s).succeeded());
    ASSERT_TRUE(hold2.wait(5s).succeeded());
    ASSERT_TRUE(parked.wait(5s).succeeded());
    EXPECT_EQ(alloc->alloc_calls.load(), allocs_before_3rd + 1U);
    EXPECT_EQ(
      kt::copy_device_elsewhere(dev3.data(), k_64k),
      std::vector<std::uint8_t>(payload.begin() + 2U * k_64k, payload.begin() + 3U * k_64k));

    // Inject non-capacity ERROR (std::bad_alloc) while 2 blocks are active behind a new StreamGate:
    // 3rd read MUST fail immediately with std::bad_alloc while active leases stay healthy!
    alloc->set_cap(4U);
    kt::StreamGate gate2;
    gate2.enqueue_on(stream.stream);
    ASSERT_TRUE(gate2.wait_entered());
    auto const rec_before_gate2 = rec_probe.script.total_calls.load();

    auto active1 =
      kt::start(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev1.data()}, ropts));
    auto active2 =
      kt::start(ctx.read(obj, kx::ReadSlice{{k_64k, k_64k}, nullptr, {}, dev2.data()}, ropts));
    GateGuard guard2{gate2};
    ASSERT_TRUE(kt::wait_until(
      [&] { return rec_probe.script.total_calls.load() >= rec_before_gate2 + 2U; }, 5s));

    {
      std::lock_guard lock{alloc->_mu};
      alloc->inject_error = std::make_exception_ptr(std::bad_alloc{});
    }
    auto const err_out =
      kt::wait_for(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev4.data()}, ropts));
    EXPECT_EQ(err_out.how, kt::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_TRUE(has_exception<std::bad_alloc>(err_out.error));
    EXPECT_FALSE(active1.done());
    EXPECT_FALSE(active2.done());

    // Remove the parked head before either DMA completes. No subsequent submission
    // should be needed to reclaim its reservation.
    alloc->set_cap(2U);
    auto const waits = ctx.http_stats().staging_waits;
    stdexec::inplace_stop_source stop;
    auto canceled = kt::start_with_stop(
      ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev4.data()}, ropts), stop.get_token());
    GateGuard cancel_guard{gate2};
    ASSERT_TRUE(kt::wait_until([&] { return ctx.http_stats().staging_waits > waits; }, 5s));
    stop.request_stop();
    ASSERT_TRUE(canceled.wait(5s).stopped());
    EXPECT_EQ(ctx.host_staging_bytes(), 2U * k_64k);

    gate2.release();
    ASSERT_TRUE(active1.wait(5s).succeeded());
    ASSERT_TRUE(active2.wait(5s).succeeded());
    ASSERT_TRUE(kt::wait_until(
      [&] { return ctx.host_staging_bytes() == 0U && alloc->borrowed_count() == 0U; }, 3s));
    ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
    EXPECT_EQ(alloc->held_bytes(), 0U);
  }

  // 3. Expired idle-reclaim timer with queued pure-device work in `staging_wait` while all slots
  //    are occupied by a blocked HOST read must cancel the timer instead of spinning
  //    `wait_for_events`.
  {
    auto body_ctl = std::make_shared<kt::range_response_control>();
    kt::range_fault_policy fault{};
    fault.body.control          = body_ctl;
    fault.body.chunk_bytes      = 1024U;
    fault.body.hold_after_bytes = 1024U;
    kt::loopback_range_server held_server{payload, fault};

    auto alloc = std::make_shared<HttpTestDynamicAllocator>(
      /*total_blocks=*/4U, k_64k, /*initial_per_reactor=*/1U, std::chrono::milliseconds{30});
    kx::IoContextOptions opts{};
    opts.enable_local           = false;
    opts.host_staging_allocator = alloc;
    opts.http.emplace();
    opts.http->num_reactors          = 1U;
    opts.http->max_connections       = 1U;
    opts.http->queue_depth           = 16U;
    opts.http->min_segment_bytes     = k_64k;
    opts.http->max_segment_bytes     = k_64k;
    opts.http->hold_slot_during_copy = true;
    opts.http->copy_poll_interval    = std::chrono::microseconds{250};

    kx::IoContext ctx{opts};
    auto const obj = ctx.open(obj_url(held_server, "/dyn-no-spin.bin"));

    std::vector<std::uint8_t> hbuf(4096U, 0U);
    auto host_op = kt::start(ctx.read(obj, kx::ReadSlice{{0U, 4096U}, hbuf.data()}));
    kt::response_release_guard release_host{body_ctl};
    ASSERT_TRUE(body_ctl->wait_for_holds(1U, 5s));

    // Enqueue a pure-device read while the single slot is held by the HOST op, then sleep well
    // past the 30 ms idle-reclaim deadline and verify the reactor does NOT busy-spin.
    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_64k};
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;
    auto dev_op =
      kt::start(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev.data()}, ropts));

    auto const passes_before = ctx.http_stats().passes;
    std::this_thread::sleep_for(std::chrono::milliseconds{120});
    auto const passes_after = ctx.http_stats().passes;
    EXPECT_LT(passes_after - passes_before, 64U);

    body_ctl->release_all();
    ASSERT_TRUE(host_op.wait(5s).succeeded());
    ASSERT_TRUE(dev_op.wait(5s).succeeded());
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), k_64k),
              std::vector<std::uint8_t>(payload.begin(), payload.begin() + k_64k));
    ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
    EXPECT_EQ(alloc->held_bytes(), 0U);
  }

  // 4. Explicit `reclaim_idle_staging()` immediately reclaims idle HTTP staging (even with a long
  //    idle timeout) while preserving warm keep-alive connections and device-read capability.
  {
    auto alloc = std::make_shared<HttpTestDynamicAllocator>(
      /*total_blocks=*/4U, k_64k, /*initial_per_reactor=*/2U, std::chrono::seconds{60});
    alloc->set_pressure_timeout(std::chrono::seconds{60});
    kx::IoContextOptions opts{};
    opts.enable_local           = false;
    opts.host_staging_allocator = alloc;
    opts.http.emplace();
    opts.http->num_reactors          = 1U;
    opts.http->max_connections       = 4U;
    opts.http->queue_depth           = 16U;
    opts.http->min_segment_bytes     = k_64k;
    opts.http->max_segment_bytes     = k_64k;
    opts.http->hold_slot_during_copy = true;
    opts.http->copy_poll_interval    = std::chrono::microseconds{250};

    kx::IoContext ctx{opts};
    auto const obj = ctx.open(obj_url(server, "/dyn-explicit-reclaim.bin"));

    kt::ScopedStream stream;
    kt::ScopedDeviceBuffer dev{k_64k};
    kx::ReadOptions ropts{};
    ropts.device_id = 0;
    ropts.stream    = stream.stream;

    ASSERT_TRUE(
      kt::wait_for(ctx.read(obj, kx::ReadSlice{{0U, k_64k}, nullptr, {}, dev.data()}, ropts))
        .succeeded());
    EXPECT_EQ(ctx.host_staging_bytes(), 2U * k_64k);

    ctx.reclaim_idle_staging();
    ASSERT_TRUE(kt::wait_until(
      [&] { return !ctx.has_pending_staging_reclaim() && ctx.host_staging_bytes() == 0U; }, 3s));
    EXPECT_EQ(alloc->borrowed_count(), 0U);
    auto const st = ctx.host_staging_stats();
    EXPECT_EQ(st.held_bytes, 0U);
    EXPECT_EQ(st.peak_held_bytes, 2U * k_64k);
    EXPECT_GE(st.pressure_reclaim_events, 1U);
    EXPECT_EQ(st.reclaimed_bytes, 2U * k_64k);

    // Second device read must still reuse the warm HTTP connection and re-borrow exact deficit.
    auto const reused_before = ctx.http_stats().reused;
    ASSERT_TRUE(
      kt::wait_for(ctx.read(obj, kx::ReadSlice{{k_64k, k_64k}, nullptr, {}, dev.data()}, ropts))
        .succeeded());
    EXPECT_EQ(kt::copy_device_elsewhere(dev.data(), k_64k),
              std::vector<std::uint8_t>(payload.begin() + k_64k, payload.begin() + 2U * k_64k));
    EXPECT_GT(ctx.http_stats().reused, reused_before);
    EXPECT_EQ(ctx.host_staging_bytes(), k_64k);

    ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
    // Calling reclaim on a closed context is a safe no-op.
    ctx.reclaim_idle_staging();
    EXPECT_FALSE(ctx.has_pending_staging_reclaim());
    EXPECT_EQ(alloc->held_bytes(), 0U);
  }
}

}  // namespace
