/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Heap allocations of the low-level I/O API's lazy senders and io_uring reactor hot path.
// Global operator new is replaced to count allocations across every thread while counting is on.

#include <sys/uio.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <stdexec/execution.hpp>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/local_file.hpp"
#include "experimental/object.hpp"
#include "experimental/read_request.hpp"
#include "experimental/transport.hpp"
#include "utils/io_test_utils.hpp"
#include "utils/io_uring_test_utils.hpp"

#if defined(__has_feature)
#define KVIKIO_HAS_ASAN __has_feature(address_sanitizer)
#define KVIKIO_HAS_TSAN __has_feature(thread_sanitizer)
#else
#define KVIKIO_HAS_ASAN 0
#define KVIKIO_HAS_TSAN 0
#endif

// Global operator new/delete replacement conflicts with ASan/TSan allocator interceptors, and
// unoptimized Debug builds can introduce incidental stdlib/stdexec helper allocations.
#if defined(NDEBUG) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && \
  !KVIKIO_HAS_ASAN && !KVIKIO_HAS_TSAN
#define KVIKIO_ENABLE_ALLOC_HOOK 1
#else
#define KVIKIO_ENABLE_ALLOC_HOOK 0
#endif

namespace {
std::atomic<bool> counting{false};
std::atomic<std::size_t> allocations{0};
std::atomic<bool> fail_once_armed{false};
std::atomic<std::size_t> fail_min_size{0};
std::atomic<std::thread::id> fail_target_tid{};

#if KVIKIO_ENABLE_ALLOC_HOOK
void* counted(std::size_t size, std::size_t alignment = 0)
{
  if (counting.load(std::memory_order_relaxed)) {
    allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (fail_once_armed.load(std::memory_order_acquire) &&
      size >= fail_min_size.load(std::memory_order_relaxed)) {
    auto const target = fail_target_tid.load(std::memory_order_relaxed);
    if ((target == std::thread::id{} || target == std::this_thread::get_id()) &&
        fail_once_armed.exchange(false, std::memory_order_acq_rel)) {
      throw std::bad_alloc{};
    }
  }
  if (size == 0) size = 1;
  void* ptr = alignment > alignof(std::max_align_t)
                ? std::aligned_alloc(alignment, (size + alignment - 1) / alignment * alignment)
                : std::malloc(size);
  if (ptr == nullptr) throw std::bad_alloc{};
  return ptr;
}
#endif
}  // namespace

#if KVIKIO_ENABLE_ALLOC_HOOK
void* operator new(std::size_t size) { return counted(size); }
void* operator new[](std::size_t size) { return counted(size); }
void* operator new(std::size_t size, std::align_val_t align)
{
  return counted(size, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t size, std::align_val_t align)
{
  return counted(size, static_cast<std::size_t>(align));
}
void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return counted(size);
  } catch (...) {
    return nullptr;
  }
}
void* operator new(std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return counted(size, static_cast<std::size_t>(align));
  } catch (...) {
    return nullptr;
  }
}
void* operator new[](std::size_t size, std::align_val_t align, std::nothrow_t const&) noexcept
{
  try {
    return counted(size, static_cast<std::size_t>(align));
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

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

namespace {

struct FlagReceiver {
  using receiver_concept = stdexec::receiver_t;
  std::atomic<int>* done;
  std::size_t* bytes{nullptr};
  std::exception_ptr* error{nullptr};
  void set_value(std::size_t n) && noexcept
  {
    if (bytes != nullptr) *bytes = n;
    done->store(1, std::memory_order_release);
  }
  void set_error(std::exception_ptr e) && noexcept
  {
    if (error != nullptr) *error = std::move(e);
    done->store(2, std::memory_order_release);
  }
  void set_stopped() && noexcept { done->store(3, std::memory_order_release); }
};

struct StoppableFlagReceiver : FlagReceiver {
  stdexec::inplace_stop_token token;
  StoppableFlagReceiver(std::atomic<int>* flag,
                        stdexec::inplace_stop_token stop_token,
                        std::size_t* out_bytes = nullptr) noexcept
    : FlagReceiver{flag, out_bytes}, token{stop_token}
  {
  }
  auto get_env() const noexcept { return stdexec::prop{stdexec::get_stop_token, token}; }
};

struct DirectRequest final : kd::RequestCore {
  std::atomic<int> done{0};
  void reset(std::size_t bytes) noexcept
  {
    done.store(0, std::memory_order_relaxed);
    reset_core(bytes, 1);
  }
  void resolved(std::exception_ptr error, bool stopped) noexcept override
  {
    done.store(stopped ? 3 : (error != nullptr ? 2 : 1), std::memory_order_release);
  }
};

void wait_flag(std::atomic<int> const& flag)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
  while (flag.load(std::memory_order_acquire) == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  // Never unwind and destroy an operation still borrowed by the worker. GTest diagnostics
  // may allocate while the allocation counter or failure injector is active.
  if (flag.load(std::memory_order_acquire) == 0) std::abort();
}

std::vector<kx::HostChunk> make_chunks(std::uint8_t* base,
                                       std::size_t count,
                                       std::size_t chunk_bytes)
{
  std::vector<kx::HostChunk> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    out.push_back(kx::HostChunk{{i * chunk_bytes, chunk_bytes}, base + i * chunk_bytes, i});
  }
  return out;
}

class IoAllocTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
#if !KVIKIO_ENABLE_ALLOC_HOOK
    GTEST_SKIP() << "Allocation-counting test requires an optimized (NDEBUG) non-sanitizer build";
#endif
    KVIKIO_SKIP_WITHOUT_IO_URING();
  }
};

}  // namespace

TEST_F(IoAllocTest, single_read_and_64_slice_scatter_batch_read_perform_zero_heap_allocations)
{
  constexpr std::size_t num_slices       = 64;
  constexpr std::size_t chunks_per_slice = 4;
  constexpr std::size_t chunk_bytes      = 4096;
  constexpr std::size_t slice_bytes      = chunks_per_slice * chunk_bytes;
  constexpr std::size_t total_bytes      = num_slices * slice_bytes;

  kvikio::test::PatternFile const file{total_bytes};
  kvikio::test::AlignedBuffer single_buf{chunk_bytes};
  kvikio::test::AlignedBuffer batch_buf{total_bytes};
  auto const chunks = make_chunks(batch_buf.data(), num_slices * chunks_per_slice, chunk_bytes);
  std::vector<kx::ReadSlice> slices;
  slices.reserve(num_slices);
  for (std::size_t s = 0; s < num_slices; ++s) {
    slices.push_back(kx::ReadSlice{
      {s * slice_bytes, slice_bytes},
      nullptr,
      std::span<kx::HostChunk const>{chunks.data() + s * chunks_per_slice, chunks_per_slice}});
  }

  kx::IoContext context;
  auto const object = context.open(file.path());

  // 0. Brand-new thread cold start (zero warmup): first HIGH and first LOW read allocate 0.
  {
    std::atomic<bool> ready{false};
    std::atomic<bool> go{false};
    std::atomic<bool> done_all{false};
    std::array<int, 2> statuses{};
    std::array<std::size_t, 2> got{};
    std::thread cold([&] {
      ready.store(true, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (std::size_t idx = 0; idx < 2; ++idx) {
        kx::ReadOptions opts;
        opts.priority = idx == 0 ? kx::IoPriority::HIGH : kx::IoPriority::LOW;
        std::atomic<int> done{0};
        auto op =
          stdexec::connect(context.read(object, {{0, chunk_bytes}, single_buf.data()}, opts),
                           FlagReceiver{&done, &got[idx]});
        stdexec::start(op);
        wait_flag(done);
        statuses[idx] = done.load(std::memory_order_acquire);
      }
      done_all.store(true, std::memory_order_release);
    });
    while (!ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    allocations = 0;
    counting    = true;
    go.store(true, std::memory_order_release);
    while (!done_all.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    counting = false;
    cold.join();
    EXPECT_EQ(statuses, (std::array<int, 2>{1, 1}));
    EXPECT_EQ(got, (std::array<std::size_t, 2>{chunk_bytes, chunk_bytes}));
    EXPECT_EQ(allocations.load(), 0);
  }

  // 1. Empty read & pre-stopped stoppable receiver: 0 allocations.
  {
    std::atomic<int> empty_done{0};
    std::atomic<int> stop_done{0};
    stdexec::inplace_stop_source stop_source;
    stop_source.request_stop();
    allocations = 0;
    counting    = true;
    {
      auto op1 =
        stdexec::connect(context.read(object, {{0, 0}, nullptr}), FlagReceiver{&empty_done});
      stdexec::start(op1);
      auto op2 =
        stdexec::connect(context.read(object, {{chunk_bytes, chunk_bytes}, single_buf.data()}),
                         StoppableFlagReceiver{&stop_done, stop_source.get_token()});
      stdexec::start(op2);
    }
    counting = false;
    EXPECT_EQ(empty_done.load(), 1);
    EXPECT_EQ(stop_done.load(), 3);
    EXPECT_EQ(allocations.load(), 0);
  }

  // 2. Single-slice contiguous read (unstoppable & stoppable): 0 allocations.
  for (bool const stoppable : {false, true}) {
    bool all_ok = true;
    allocations = 0;
    {
      kvikio::detail::ScopeExit stop_counting([] { counting = false; });
      counting = true;
      for (int i = 0; i < 16; ++i) {
        std::atomic<int> done{0};
        std::size_t got = 0;
        if (stoppable) {
          stdexec::inplace_stop_source stop_source;
          auto op = stdexec::connect(context.read(object, {{8192, chunk_bytes}, single_buf.data()}),
                                     StoppableFlagReceiver{&done, stop_source.get_token(), &got});
          stdexec::start(op);
          wait_flag(done);
        } else {
          auto op = stdexec::connect(context.read(object, {{8192, chunk_bytes}, single_buf.data()}),
                                     FlagReceiver{&done, &got});
          stdexec::start(op);
          wait_flag(done);
        }
        if (done.load() != 1 || got != chunk_bytes) {
          all_ok = false;
          break;
        }
      }
    }
    EXPECT_TRUE(all_ok);
    EXPECT_EQ(allocations.load(), 0);
  }

  // 3. 64-slice scatter batch_read with ReadyChunkCallback: 0 allocations.
  {
    std::atomic<std::size_t> ready_chunks{0};
    auto const on_ready =
      kx::ReadyChunkCallback{[](std::span<kx::ReadyChunk const> batch, void* user) noexcept {
                               static_cast<std::atomic<std::size_t>*>(user)->fetch_add(
                                 batch.size(), std::memory_order_relaxed);
                             },
                             &ready_chunks};
    std::atomic<int> done{0};
    std::size_t got = 0;
    stdexec::inplace_stop_source stop_source;
    allocations = 0;
    counting    = true;
    {
      auto op = stdexec::connect(context.batch_read(object, slices, {}, on_ready),
                                 StoppableFlagReceiver{&done, stop_source.get_token(), &got});
      stdexec::start(op);
      wait_flag(done);
    }
    counting = false;
    EXPECT_EQ(done.load(), 1);
    EXPECT_EQ(got, total_bytes);
    EXPECT_EQ(ready_chunks.load(), num_slices * chunks_per_slice);
    EXPECT_EQ(allocations.load(), 0);
    EXPECT_TRUE(kvikio::test::holds_pattern(batch_buf.data(), 0, total_bytes));
  }
}

TEST_F(IoAllocTest, short_read_and_wide_scatter_allocation_budgets)
{
  constexpr std::size_t chunk_bytes = 4096;
  constexpr std::size_t max_chunks  = 65;
  kvikio::test::PatternFile const file{max_chunks * chunk_bytes};
  kvikio::test::AlignedBuffer dst{max_chunks * chunk_bytes};
  auto const chunks = make_chunks(dst.data(), max_chunks, chunk_bytes);

  // 1. Short-read resumption within inline cap (<= 16): 0 allocations.
  {
    auto const object = kd::LocalFile::open_read(file.path(), true);
    kx::ReadSlice const slice{{0, 8 * chunk_bytes}, dst.data()};
    DirectRequest req;
    kd::RequestNode node;
    kd::IoUringReactor reactor{kd::ReactorConfig{true, 4, 4, /*submission_cap=*/3000}, "alloc-sr"};
    reactor.start();
    bool all_ok = true;
    allocations = 0;
    {
      kvikio::detail::ScopeExit stop_counting([] { counting = false; });
      counting = true;
      for (int i = 0; i < 4; ++i) {
        req.reset(8 * chunk_bytes);
        node.init(req, *object, nullptr, &slice, 0, 1, 8 * chunk_bytes, 1, kx::IoPriority::HIGH);
        reactor.enqueue(&node);
        wait_flag(req.done);
        if (req.done.load() != 1) {
          all_ok = false;
          break;
        }
      }
    }
    ASSERT_TRUE(all_ok);
    EXPECT_EQ(allocations.load(), 0);
    EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, 8 * chunk_bytes));
    reactor.shutdown();
  }

  // 2. Single-reactor wide scatter (16/65/65 and growing 16/17/65/65): 0 / <=1 / 0 (chunk indices
  //    stay inline; first overflow grows the slot's iovec storage once to IOV_MAX).
  {
    auto check_sequence = [&](std::span<std::size_t const> counts,
                              std::span<std::size_t const> max_allocs) {
      kx::IoContextOptions opts;
      opts.io_uring.num_reactors  = 1;
      opts.io_uring.use_direct_io = false;
      kx::IoContext context{opts};
      auto const object = context.open(file.path());
      for (std::size_t i = 0; i < counts.size(); ++i) {
        auto const count = counts[i];
        std::array<kx::ReadSlice, 1> const slices{
          kx::ReadSlice{{0, count * chunk_bytes}, nullptr, std::span{chunks.data(), count}}};
        std::atomic<int> done{0};
        std::size_t got = 0;
        allocations     = 0;
        counting        = true;
        auto op = stdexec::connect(context.batch_read(object, slices), FlagReceiver{&done, &got});
        stdexec::start(op);
        wait_flag(done);
        counting = false;
        EXPECT_EQ(done.load(), 1);
        EXPECT_EQ(got, count * chunk_bytes);
        EXPECT_LE(allocations.load(), max_allocs[i]) << "step " << i << " count " << count;
        EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, count * chunk_bytes));
      }
    };
    constexpr std::array<std::size_t, 3> direct_wide{16, 65, 65};
    constexpr std::array<std::size_t, 3> direct_budget{0, 1, 0};
    check_sequence(direct_wide, direct_budget);

    constexpr std::array<std::size_t, 4> growing_wide{16, 17, 65, 65};
    constexpr std::array<std::size_t, 4> growing_budget{0, 1, 0, 0};
    check_sequence(growing_wide, growing_budget);
  }

  // 3. `fill_remaining_iovecs` stays inline when <= 16 remain and grows once up to IOV_MAX.
  {
    std::array<iovec, max_chunks> source{};
    for (std::size_t i = 0; i < source.size(); ++i) {
      source[i] = iovec{dst.data() + i * chunk_bytes, chunk_bytes};
    }
    kd::IovecVec resumed;
    allocations = 0;
    counting    = true;
    kd::fill_remaining_iovecs(source, (max_chunks - 16) * chunk_bytes, resumed);
    counting = false;
    EXPECT_EQ(resumed.size(), 16);
    EXPECT_EQ(allocations.load(), 0);

    allocations = 0;
    counting    = true;
    kd::fill_remaining_iovecs(source, (max_chunks - 17) * chunk_bytes, resumed);
    counting = false;
    EXPECT_EQ(resumed.size(), 17);
    EXPECT_EQ(allocations.load(), 1);

    allocations = 0;
    counting    = true;
    kd::fill_remaining_iovecs(source, 0, resumed);
    counting = false;
    EXPECT_EQ(resumed.size(), max_chunks);
    EXPECT_EQ(allocations.load(), 0);
  }

  // 4. Wide short-read resumption on a fresh slot: <= 2 vector growths once, 0 on reuse.
  {
    auto const object = kd::LocalFile::open_read(file.path(), false);
    kx::ReadSlice const slice{{0, max_chunks * chunk_bytes}, nullptr, chunks};
    DirectRequest req;
    kd::RequestNode node;
    kd::IoUringReactor reactor{kd::ReactorConfig{false, 4, 4, /*submission_cap=*/chunk_bytes},
                               "alloc-wide"};
    reactor.start();
    for (int round = 0; round < 2; ++round) {
      req.reset(max_chunks * chunk_bytes);
      node.init(
        req, *object, nullptr, &slice, 0, 1, max_chunks * chunk_bytes, 1, kx::IoPriority::HIGH);
      allocations = 0;
      {
        kvikio::detail::ScopeExit stop_counting([] { counting = false; });
        counting = true;
        reactor.enqueue(&node);
        wait_flag(req.done);
      }
      ASSERT_EQ(req.done.load(), 1);
      EXPECT_LE(allocations.load(), round == 0 ? 2U : 0U);
    }
    reactor.shutdown();
  }

  // 5. Multi-op contiguous callback counter budget (0 <= limit, 0 without cb, 1 with cb + sync
  // OOM).
  {
    struct DummyObj final : kd::ObjectImpl {
      DummyObj() : ObjectImpl{Kind::LOCAL_FILE, "d"} {}
      std::size_t size() const noexcept override { return 8192; }
      bool writable() const noexcept override { return false; }
      std::string_view identity() const noexcept override { return {}; }
    };
    struct CapTransport final : kd::Transport {
      bool accepts(kd::ObjectImpl const&) const noexcept override { return true; }
      std::size_t max_contiguous_read_op_bytes() const noexcept override { return 4096; }
      std::shared_ptr<kd::ObjectImpl const> open(std::string_view, kx::OpenOptions const&) override
      {
        return {};
      }
      void submit(kd::RequestCore&,
                  kd::ObjectImpl const&,
                  kd::SliceObserver*,
                  std::span<kx::ReadSlice const>,
                  std::size_t,
                  std::size_t,
                  kx::IoPriority,
                  std::span<kd::RequestNode>) override
      {
      }
      void request_stop() noexcept override {}
      void join() noexcept override {}
      bool on_worker_thread() const noexcept override { return false; }
    } transport;
    auto const obj = std::make_shared<DummyObj>();
    kx::ReadyChunkCallback const cb{[](std::span<kx::ReadyChunk const>, void*) noexcept {},
                                    nullptr};
    auto measure = [&](std::size_t sz, kx::ReadyChunkCallback c) {
      std::array<kx::ReadSlice, 1> const s{kx::ReadSlice{{0, sz}, dst.data()}};
      allocations = 0;
      counting    = true;
      auto desc = kd::prepare_read_desc(transport, nullptr, obj, s, false, kx::IoPriority::HIGH, c);
      counting  = false;
      return std::pair{allocations.load(), desc.slice_delivered != nullptr};
    };
    EXPECT_EQ(measure(4096, cb), (std::pair<std::size_t, bool>{0, false}));
    EXPECT_EQ(measure(8192, {}), (std::pair<std::size_t, bool>{0, false}));
    EXPECT_EQ(measure(8192, cb), (std::pair<std::size_t, bool>{1, true}));

    std::array<kx::ReadSlice, 1> const s{kx::ReadSlice{{0, 8192}, dst.data()}};
    bool threw_bad_alloc = false;
    {
      kvikio::detail::ScopeExit disarm([] {
        fail_once_armed.store(false, std::memory_order_release);
        fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
      });
      fail_target_tid.store(std::this_thread::get_id(), std::memory_order_relaxed);
      fail_min_size.store(1, std::memory_order_relaxed);
      fail_once_armed.store(true, std::memory_order_release);
      try {
        (void)kd::prepare_read_desc(transport, nullptr, obj, s, false, kx::IoPriority::HIGH, cb);
      } catch (std::bad_alloc const&) {
        threw_bad_alloc = true;
      }
    }
    EXPECT_TRUE(threw_bad_alloc);
  }
}

TEST_F(IoAllocTest, bad_alloc_in_plan_and_direct_short_read_resumption_is_isolated)
{
  constexpr std::size_t chunk_bytes = 4096;
  constexpr std::size_t num_chunks  = 20;
  constexpr std::size_t total_bytes = num_chunks * chunk_bytes;

  // 1. OOM in `plan_next_op_into()` fails only that batch; subsequent read succeeds.
  {
    kvikio::test::PatternFile const file{total_bytes};
    kvikio::test::AlignedBuffer wide_buf{total_bytes};
    kvikio::test::AlignedBuffer ok_buf{chunk_bytes};
    auto const chunks = make_chunks(wide_buf.data(), num_chunks, chunk_bytes);
    std::array<kx::ReadSlice, 1> const wide_slices{
      kx::ReadSlice{{0, total_bytes}, nullptr, chunks}};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors  = 1;
    opts.io_uring.use_direct_io = false;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());

    std::atomic<int> done{0};
    std::exception_ptr err;
    auto op =
      stdexec::connect(context.batch_read(object, wide_slices), FlagReceiver{&done, nullptr, &err});
    kvikio::detail::ScopeExit close_before_op_dtor([&] {
      fail_once_armed.store(false, std::memory_order_release);
      fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
      (void)kvikio::test::wait_for(context.close());
    });
    fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
    fail_min_size.store(17 * sizeof(iovec), std::memory_order_relaxed);
    fail_once_armed.store(true, std::memory_order_release);
    stdexec::start(op);
    wait_flag(done);
    fail_once_armed.store(false, std::memory_order_release);
    ASSERT_EQ(done.load(), 2);
    EXPECT_THROW(std::rethrow_exception(err), std::bad_alloc);

    auto next = kvikio::test::wait_for(context.read(object, {{0, chunk_bytes}, ok_buf.data()}));
    ASSERT_TRUE(next.succeeded()) << next.what();
    EXPECT_TRUE(kvikio::test::holds_pattern(ok_buf.data(), 0, chunk_bytes));
  }

  // 2. OOM growing `resume_iovecs` after a direct positive short read isolates to the failing
  // batch.
  {
    kvikio::test::PatternFile const file{total_bytes};
    kvikio::test::AlignedBuffer wide_buf{total_bytes, 0xEE};
    kvikio::test::AlignedBuffer peer_buf{chunk_bytes, 0xEE};
    kvikio::test::AlignedBuffer next_buf{chunk_bytes, 0xEE};
    auto const chunks = make_chunks(wide_buf.data(), num_chunks, chunk_bytes);
    std::array<kx::ReadSlice, 1> const wide_slices{
      kx::ReadSlice{{0, total_bytes}, nullptr, chunks}};

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors  = 1;
    opts.io_uring.use_direct_io = true;
    kx::IoContext context{opts};
    auto const object = context.open(file.path());
    auto const& local =
      static_cast<kd::LocalFile const&>(*kd::IoContextAccess::impl(context).object_of(object));
    auto const alignment = local.alignment();
    bool const expect_direct =
      kvikio::test::file_supports_odirect_open(file.path()) && alignment.supported &&
      alignment.mem_align != 0 && alignment.offset_align != 0 &&
      chunk_bytes % alignment.mem_align == 0 && chunk_bytes % alignment.offset_align == 0;
    if (expect_direct) { ASSERT_GE(local.direct_io_fd(), 0); }
    ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(chunk_bytes)), 0);

    std::atomic<int> peer_done{0};
    std::size_t peer_bytes = 0;
    auto peer_op = stdexec::connect(context.read(object, {{0, chunk_bytes}, peer_buf.data()}),
                                    FlagReceiver{&peer_done, &peer_bytes});
    struct State {
      decltype(peer_op)* peer;
      std::atomic<int> ready_count{0};
      bool first_ok{false};
      bool started{false};
    } state{&peer_op};
    kvikio::detail::ScopeExit close_before_peer_dtor([&] {
      fail_once_armed.store(false, std::memory_order_release);
      fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
      (void)kvikio::test::wait_for(context.close());
    });
    kx::ReadyChunkCallback const cb{
      [](std::span<kx::ReadyChunk const> ready, void* user) noexcept {
        auto& s = *static_cast<State*>(user);
        for (auto const& c : ready) {
          s.ready_count.fetch_add(1, std::memory_order_relaxed);
          if (c.id == 0) {
            s.first_ok = kvikio::test::holds_pattern(
              static_cast<std::uint8_t const*>(c.data), c.range.offset, c.range.size);
          }
        }
        if (!s.started) {
          s.started = true;
          stdexec::start(*s.peer);
          fail_target_tid.store(std::this_thread::get_id(), std::memory_order_relaxed);
          fail_min_size.store(17 * sizeof(iovec), std::memory_order_relaxed);
          fail_once_armed.store(true, std::memory_order_release);
        }
      },
      &state};

    auto failed = kvikio::test::wait_for(context.batch_read(object, wide_slices, {}, cb));
    fail_once_armed.store(false, std::memory_order_release);
    fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
    ASSERT_EQ(failed.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR) << failed.what();
    EXPECT_THROW(std::rethrow_exception(failed.error), std::bad_alloc);
    EXPECT_EQ(state.ready_count.load(), 1);
    EXPECT_TRUE(state.first_ok);

    wait_flag(peer_done);
    EXPECT_EQ(peer_done.load(), 1);
    EXPECT_TRUE(kvikio::test::holds_pattern(peer_buf.data(), 0, chunk_bytes));
    auto next = kvikio::test::wait_for(context.read(object, {{0, chunk_bytes}, next_buf.data()}));
    ASSERT_TRUE(next.succeeded()) << next.what();
    EXPECT_TRUE(kvikio::test::holds_pattern(next_buf.data(), 0, chunk_bytes));
    ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
    if (expect_direct) {
      auto const gauges = kvikio::test::io_uring_of(context).reactors().front()->take_gauges();
      EXPECT_EQ(gauges.requests_started, 3U);
      EXPECT_EQ(gauges.direct_ops_submitted, 3U);
      EXPECT_EQ(gauges.direct_fallbacks, 0U);
    }
  }
}
