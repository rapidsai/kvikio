/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_http_control_oom.cpp
 * @brief Isolated global `operator new` OOM-injection sweep for HTTP control-plane APIs
 * (`resolve_footer_objects()`, single `open(PARQUET_FOOTER_PROBE)`, `list_objects()`).
 *
 * Verifies:
 * 1. Setup-phase `std::bad_alloc` leaves 0 callbacks delivered and 0 budget reserved.
 * 2. Mid-batch single-shot and sustained `std::bad_alloc` still delivers every entry in `paths`
 *    exactly once (allocation-free cancel/error sweep), leaks 0 stash reservations, never hangs,
 *    and leaves the `IoContext` completely healthy for subsequent operations.
 */

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "../utils/io_test_utils.hpp"
#include "loopback_range_server.hpp"

#if defined(__has_feature)
#define KVIKIO_HAS_ASAN __has_feature(address_sanitizer)
#define KVIKIO_HAS_TSAN __has_feature(thread_sanitizer)
#else
#define KVIKIO_HAS_ASAN 0
#define KVIKIO_HAS_TSAN 0
#endif

// Global operator new/delete replacement conflicts with ASan/TSan allocator interceptors, and
// unoptimized Debug builds can introduce incidental stdlib allocations.
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && \
  !KVIKIO_HAS_ASAN && !KVIKIO_HAS_TSAN
#define KVIKIO_ENABLE_ALLOC_HOOK 1
#else
#define KVIKIO_ENABLE_ALLOC_HOOK 0
#endif

namespace {

#if KVIKIO_ENABLE_ALLOC_HOOK
struct ThreadAllocFault {
  std::size_t count{0};
  std::size_t fail_from{0};
  bool sustained{false};
  bool triggered{false};
};

thread_local ThreadAllocFault* g_thread_fault = nullptr;

void* checked_alloc(std::size_t size, std::size_t alignment = 0)
{
  if (g_thread_fault != nullptr) {
    ++g_thread_fault->count;
    if (g_thread_fault->fail_from != 0U) {
      bool const should_fail = g_thread_fault->sustained
                                 ? (g_thread_fault->count >= g_thread_fault->fail_from)
                                 : (g_thread_fault->count == g_thread_fault->fail_from);
      if (should_fail) {
        g_thread_fault->triggered = true;
        throw std::bad_alloc{};
      }
    }
  }
  if (size == 0U) { size = 1U; }
  void* ptr = alignment > alignof(std::max_align_t)
                ? std::aligned_alloc(alignment, (size + alignment - 1U) / alignment * alignment)
                : std::malloc(size);
  if (ptr == nullptr) { throw std::bad_alloc{}; }
  return ptr;
}

struct ScopedFaultGuard {
  ThreadAllocFault fault{};
  ThreadAllocFault* previous{nullptr};

  ScopedFaultGuard(std::size_t fail_from, bool sustained) noexcept
    : fault{0U, fail_from, sustained, false}, previous{g_thread_fault}
  {
    g_thread_fault = &fault;
  }

  ~ScopedFaultGuard() noexcept { g_thread_fault = previous; }

  ScopedFaultGuard(ScopedFaultGuard const&)            = delete;
  ScopedFaultGuard& operator=(ScopedFaultGuard const&) = delete;
};

namespace kx = kvikio::experimental;
namespace kt = kvikio::test;
using namespace std::chrono_literals;

[[nodiscard]] std::vector<std::uint8_t> make_pattern(std::size_t size)
{
  std::vector<std::uint8_t> data(size);
  for (std::size_t i = 0; i < size; ++i) {
    data[i] = static_cast<std::uint8_t>((i * 73U + 17U) & 0xFFU);
  }
  return data;
}

class OomLoopbackS3Authorizer final : public kx::RequestAuthorizer {
 public:
  explicit OomLoopbackS3Authorizer(std::string endpoint) : _endpoint{std::move(endpoint)} {}

  [[nodiscard]] kx::AuthorizedRequest authorize(kx::ObjectRef const& object,
                                                kx::HttpMethod /*method*/,
                                                std::chrono::seconds /*ttl*/) override
  {
    kx::AuthorizedRequest out;
    out.url = _endpoint + "/" + object.bucket + "/" + object.key;
    return out;
  }

  [[nodiscard]] kx::AuthorizedRequest authorize_list(std::string_view bucket,
                                                     std::string_view query,
                                                     std::chrono::seconds /*ttl*/) override
  {
    kx::AuthorizedRequest out;
    out.url = _endpoint + "/" + std::string{bucket} + "/?" + std::string{query};
    return out;
  }

 private:
  std::string _endpoint;
};
#endif

}  // namespace

#if KVIKIO_ENABLE_ALLOC_HOOK
void* operator new(std::size_t size) { return checked_alloc(size); }
void* operator new[](std::size_t size) { return checked_alloc(size); }
void* operator new(std::size_t size, std::align_val_t align)
{
  return checked_alloc(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align)
{
  return checked_alloc(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return checked_alloc(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return checked_alloc(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new(std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return checked_alloc(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return checked_alloc(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::nothrow_t const&) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::nothrow_t const&) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  std::free(ptr);
}
void operator delete[](void* ptr, std::align_val_t, std::nothrow_t const&) noexcept
{
  std::free(ptr);
}
#endif

class HttpControlOomTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

TEST_F(HttpControlOomTest, resolve_footer_objects_single_shot_and_sustained_oom_sweep)
{
#if !KVIKIO_ENABLE_ALLOC_HOOK
  GTEST_SKIP() << "Global operator new OOM hook disabled under sanitizers or Debug build";
#else
  auto const data = make_pattern(4096);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  scripts["fallback.parquet"].gets.push_back(kt::scripted_response{.ignore_range = true});
  kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

  kx::HttpOptions http_opts;
  http_opts.num_reactors                = 1;
  http_opts.max_connections             = 4;
  http_opts.pin_to_irq_cpus             = false;
  http_opts.footer_probe_bytes          = 512U;
  http_opts.footer_resolve_max_inflight = 2U;
  http_opts.footer_resolve_stash_budget = 1024U;
  http_opts.authorizer = std::make_shared<OomLoopbackS3Authorizer>(server.endpoint());

  kx::IoContextOptions ctx_opts;
  ctx_opts.enable_local = false;
  ctx_opts.http         = http_opts;
  kx::IoContext ctx{ctx_opts};

  std::vector<std::string> const paths{
    "s3://bkt/a.parquet",
    server.endpoint() + "/bkt/fallback.parquet",
    "/local/bad-scheme.parquet",
    server.endpoint() + "/bkt/d.parquet",
  };

  // Measure baseline caller-thread allocations for one healthy run.
  std::size_t baseline_allocs = 0U;
  {
    ScopedFaultGuard measure{/*fail_from=*/0U, /*sustained=*/false};
    std::size_t ok_count = 0U;
    ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult) noexcept { ++ok_count; });
    ASSERT_EQ(ok_count, paths.size());
    baseline_allocs = measure.fault.count;
  }
  ASSERT_GT(baseline_allocs, 0U);
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);

  // Sweep BOTH single-shot (`sustained = false`) and sustained (`sustained = true`) OOM at every
  // allocation point `k = 1 .. baseline_allocs + 4`.
  for (bool const sustained : {false, true}) {
    for (std::size_t k = 1U; k <= baseline_allocs + 4U; ++k) {
      std::vector<std::size_t> delivered(paths.size(), 0U);
      std::size_t total_delivered = 0U;
      bool threw_bad_alloc        = false;
      bool fault_triggered        = false;
      {
        ScopedFaultGuard guard{k, sustained};
        try {
          ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) noexcept {
            if (r.index < delivered.size()) { ++delivered[r.index]; }
            ++total_delivered;
          });
        } catch (std::bad_alloc const&) {
          threw_bad_alloc = true;
        }
        fault_triggered = guard.fault.triggered;
      }

      if (threw_bad_alloc) {
        // Setup-phase bad_alloc must deliver ZERO callbacks and leak ZERO budget.
        EXPECT_EQ(total_delivered, 0U) << "sustained=" << sustained << " k=" << k;
      } else {
        // Once past setup, EVERY entry must be delivered EXACTLY ONCE even under sustained OOM!
        EXPECT_EQ(total_delivered, paths.size()) << "sustained=" << sustained << " k=" << k;
        for (std::size_t i = 0; i < paths.size(); ++i) {
          EXPECT_EQ(delivered[i], 1U) << "sustained=" << sustained << " k=" << k << " index=" << i;
        }
      }
      EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U) << "sustained=" << sustained << " k=" << k;
      if (!fault_triggered) { break; }
    }
  }

  // Context must remain completely healthy after the entire OOM sweep!
  std::size_t post_ok = 0U;
  ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    if (r.index != 2U) {
      ASSERT_EQ(r.error, nullptr);
      EXPECT_EQ(r.object.size(), data.size());
      ++post_ok;
    }
  });
  EXPECT_EQ(post_ok, 3U);
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
  ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
#endif
}

TEST_F(HttpControlOomTest, single_open_probe_and_list_objects_oom_sweep_leaves_context_healthy)
{
#if !KVIKIO_ENABLE_ALLOC_HOOK
  GTEST_SKIP() << "Global operator new OOM hook disabled under sanitizers or Debug build";
#else
  auto const data = make_pattern(2048);
  std::vector<kt::listed_object> listed{{"k0.parquet", 100}, {"k1.parquet", 200}};
  kt::loopback_range_server server{data, {}, listed};

  kx::HttpOptions http_opts;
  http_opts.num_reactors       = 1;
  http_opts.max_connections    = 4;
  http_opts.pin_to_irq_cpus    = false;
  http_opts.footer_probe_bytes = 512U;
  http_opts.authorizer         = std::make_shared<OomLoopbackS3Authorizer>(server.endpoint());

  kx::IoContextOptions ctx_opts;
  ctx_opts.enable_local = false;
  ctx_opts.http         = http_opts;
  kx::IoContext ctx{ctx_opts};

  kx::OpenOptions probe_opts;
  probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;

  std::size_t probe_baseline_allocs = 0U;
  {
    ScopedFaultGuard measure{/*fail_from=*/0U, /*sustained=*/false};
    auto const obj = ctx.open("s3://bkt/probe.parquet", probe_opts);
    ASSERT_EQ(obj.size(), data.size());
    probe_baseline_allocs = measure.fault.count;
  }
  ASSERT_GT(probe_baseline_allocs, 0U);

  for (std::size_t k = 1U; k <= probe_baseline_allocs + 4U; ++k) {
    bool triggered = false;
    {
      ScopedFaultGuard guard{k, /*sustained=*/false};
      try {
        auto const obj = ctx.open("s3://bkt/probe.parquet", probe_opts);
        EXPECT_EQ(obj.size(), data.size());
      } catch (std::bad_alloc const&) {
      }
      triggered = guard.fault.triggered;
    }
    if (!triggered) { break; }
  }

  std::size_t list_baseline_allocs = 0U;
  {
    ScopedFaultGuard measure{/*fail_from=*/0U, /*sustained=*/false};
    auto const items = ctx.list_objects("bkt", "");
    ASSERT_EQ(items.size(), 2U);
    list_baseline_allocs = measure.fault.count;
  }
  ASSERT_GT(list_baseline_allocs, 0U);

  for (std::size_t k = 1U; k <= list_baseline_allocs + 4U; ++k) {
    bool triggered = false;
    {
      ScopedFaultGuard guard{k, /*sustained=*/false};
      try {
        auto const items = ctx.list_objects("bkt", "");
        EXPECT_EQ(items.size(), 2U);
      } catch (std::bad_alloc const&) {
      }
      triggered = guard.fault.triggered;
    }
    if (!triggered) { break; }
  }

  // Healthy verification after sweeps.
  auto const obj = ctx.open("s3://bkt/probe.parquet", probe_opts);
  EXPECT_EQ(obj.size(), data.size());
  EXPECT_EQ(obj.retained_bytes(), 512U);
  auto const items = ctx.list_objects("bkt", "");
  EXPECT_EQ(items.size(), 2U);
  ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
#endif
}
