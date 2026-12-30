/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Heap allocations of the low-level I/O API's lazy senders and io_uring reactor hot path.
// Global operator new is replaced to count allocations across every thread while counting is on.

#include <dirent.h>
#include <spawn.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <stdexec/execution.hpp>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/local_file.hpp"
#include "experimental/object.hpp"
#include "experimental/read_request.hpp"
#include "experimental/transport.hpp"
#ifdef KVIKIO_IO_URING_HTTP_FOUND
#include "experimental/http/net/uring_transport.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#endif
#include "utils/io_test_utils.hpp"
#include "utils/io_uring_test_utils.hpp"
#include "utils/utils.hpp"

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
// Startup must unwind even when subsequent allocations on the launching thread fail too.
struct StartupFault {
  std::size_t skip;
  bool hit{false};
};
thread_local StartupFault* startup_fault = nullptr;
#ifdef KVIKIO_IO_URING_HTTP_FOUND
// Per-thread 1-based allocation fault injector supporting single-shot (`sustained == false`)
// and sustained (`sustained == true`) OOM sweeps.
struct ThreadAllocFault {
  std::size_t count{0};
  std::size_t fail_from{0};
  bool sustained{false};
};
thread_local ThreadAllocFault* thread_alloc_fault = nullptr;
#endif
std::atomic<std::thread::id> fail_target_tid{};

#if KVIKIO_ENABLE_ALLOC_HOOK
void* counted(std::size_t size, std::size_t alignment = 0)
{
  if (counting.load(std::memory_order_relaxed)) {
    allocations.fetch_add(1, std::memory_order_relaxed);
  }
  if (startup_fault != nullptr) {
    if (startup_fault->skip == 0) {
      startup_fault->hit = true;
      throw std::bad_alloc{};
    }
    --startup_fault->skip;
  }
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (thread_alloc_fault != nullptr) {
    ++thread_alloc_fault->count;
    if (thread_alloc_fault->fail_from != 0) {
      bool const should_fail = thread_alloc_fault->sustained
                                 ? (thread_alloc_fault->count >= thread_alloc_fault->fail_from)
                                 : (thread_alloc_fault->count == thread_alloc_fault->fail_from);
      if (should_fail) { throw std::bad_alloc{}; }
    }
  }
#endif
  if (fail_once_armed.load(std::memory_order_acquire) &&
      size >= fail_min_size.load(std::memory_order_relaxed)) {
    auto const target = fail_target_tid.load(std::memory_order_relaxed);
    if (target == std::thread::id{} || target == std::this_thread::get_id()) {
      if (fail_once_armed.exchange(false, std::memory_order_acq_rel)) { throw std::bad_alloc{}; }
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

struct VoidFlagReceiver {
  using receiver_concept = stdexec::receiver_t;
  std::atomic<int>* done;
  std::exception_ptr* error{nullptr};
  void set_value() && noexcept { done->store(1, std::memory_order_release); }
  void set_error(std::exception_ptr e) && noexcept
  {
    if (error != nullptr) *error = std::move(e);
    done->store(2, std::memory_order_release);
  }
  void set_stopped() && noexcept { done->store(3, std::memory_order_release); }
};

std::optional<std::size_t> count_open_fds() noexcept
{
  DIR* dir = ::opendir("/proc/self/fd");
  if (dir == nullptr) return std::nullopt;
  std::size_t count = 0;
  while (dirent const* entry = ::readdir(dir)) {
    if (entry->d_name[0] != '.') ++count;
  }
  ::closedir(dir);
  return count;
}

bool probe_direct_preadv(int fd, std::span<iovec const> iovs, off_t offset, ssize_t expected)
{
  ssize_t rc = 0;
  do {
    rc = ::preadv(fd, iovs.data(), static_cast<int>(iovs.size()), offset);
  } while (rc == -1 && errno == EINTR);
  return rc == expected;
}

bool probe_direct_pread(int fd, void* buf, std::size_t size, off_t offset, ssize_t expected)
{
  ssize_t rc = 0;
  do {
    rc = ::pread(fd, buf, size, offset);
  } while (rc == -1 && errno == EINTR);
  return rc == expected;
}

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

// When compile-time DEBUG logging is enabled, a failed `io_uring_register_buffers` syscall
// paired with `std::bad_alloc` inside `default_logger()` (first-touch sink allocation even when
// runtime level is OFF, AND debug formatting allocation when runtime level is DEBUG) must NEVER
// escape `noexcept` `register_buffers` / `std::terminate()`. Registration returns false and
// normal reads on both the same ring and `IoContext` succeed afterward.
TEST_F(IoAllocTest, register_buffers_debug_log_bad_alloc_does_not_terminate)
{
#if KVIKIO_LOG_ACTIVE_LEVEL > RAPIDS_LOGGER_LOG_LEVEL_DEBUG
  GTEST_SKIP() << "debug-log OOM regression requires compile-time DEBUG logging enabled";
#else
  kd::IoUringRing ring{8};
  // Unmapped address guarantees kernel `io_uring_register_buffers` returns -EFAULT.
  std::array<::iovec, 1> const bad_iovs{
    ::iovec{reinterpret_cast<void*>(std::uintptr_t{0x1000}), 4096}};

  auto arm_oom = [&]() noexcept {
    fail_target_tid.store(std::this_thread::get_id(), std::memory_order_relaxed);
    fail_min_size.store(1, std::memory_order_relaxed);
    fail_once_armed.store(true, std::memory_order_release);
  };
  auto disarm_and_check_triggered = [&]() noexcept {
    bool const triggered = !fail_once_armed.exchange(false, std::memory_order_acq_rel);
    fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
    return triggered;
  };
  kvikio::detail::ScopeExit reset_oom([&]() noexcept { (void)disarm_and_check_triggered(); });

  if (char const* const child_mode = std::getenv("KVIKIO_REG_BUF_FIRST_TOUCH_CHILD");
      child_mode != nullptr && std::string_view{child_mode} == "1") {
    // Clean subprocess: default runtime log level (OFF), first-touch `default_logger()` init
    // allocates its sink via `std::make_shared`; injecting `bad_alloc` must be caught inside
    // `register_buffers()`.
    arm_oom();
    bool const reg_first_touch = ring.register_buffers(bad_iovs);
    bool const first_touch_oom = disarm_and_check_triggered();
    EXPECT_FALSE(reg_first_touch);
    EXPECT_FALSE(ring.has_registered_buffers());
    EXPECT_TRUE(first_touch_oom)
      << "expected first-touch default_logger() allocation to trigger injected bad_alloc";
    return;
  }

  // 1. Default runtime log level (OFF): run first-touch `default_logger()` Meyers singleton OOM
  //    in a fresh `/proc/self/exe` subprocess so this test is order-independent and safe under
  //    `--gtest_repeat` and `--gtest_shuffle`.
  {
    std::vector<std::string> env_storage;
    auto const should_skip_env = [](std::string_view entry) noexcept {
      for (std::string_view const prefix : {"KVIKIO_REG_BUF_FIRST_TOUCH_CHILD=",
                                            "KVIKIO_LOG_LEVEL=",
                                            "GTEST_OUTPUT=",
                                            "GTEST_FILTER=",
                                            "GTEST_REPEAT=",
                                            "GTEST_SHUFFLE=",
                                            "GTEST_TOTAL_SHARDS=",
                                            "GTEST_SHARD_INDEX="}) {
        if (entry.starts_with(prefix)) { return true; }
      }
      return false;
    };
    if (::environ != nullptr) {
      for (char** it = ::environ; *it != nullptr; ++it) {
        if (!should_skip_env(*it)) { env_storage.emplace_back(*it); }
      }
    }
    env_storage.emplace_back("KVIKIO_REG_BUF_FIRST_TOUCH_CHILD=1");
    std::vector<char*> child_envp;
    child_envp.reserve(env_storage.size() + 1);
    for (auto& entry : env_storage) {
      child_envp.push_back(entry.data());
    }
    child_envp.push_back(nullptr);

    char exe_path[] = "/proc/self/exe";
    char filter_arg[] =
      "--gtest_filter=IoAllocTest.register_buffers_debug_log_bad_alloc_does_not_terminate";
    char repeat_arg[]  = "--gtest_repeat=1";
    char* child_argv[] = {exe_path, filter_arg, repeat_arg, nullptr};

    pid_t child_pid = -1;
    int const spawn_rc =
      ::posix_spawn(&child_pid, exe_path, nullptr, nullptr, child_argv, child_envp.data());
    ASSERT_EQ(spawn_rc, 0) << "posix_spawn(/proc/self/exe) failed: errno=" << spawn_rc;
    int status   = 0;
    pid_t waited = -1;
    do {
      waited = ::waitpid(child_pid, &status, 0);
    } while (waited == -1 && errno == EINTR);
    ASSERT_EQ(waited, child_pid) << "waitpid failed: errno=" << errno;
    ASSERT_TRUE(WIFEXITED(status))
      << "first-touch child terminated abnormally (signal=" << WTERMSIG(status) << ")";
    EXPECT_EQ(WEXITSTATUS(status), 0) << "first-touch default_logger() OOM child test failed";
  }

  // 2. Runtime log level = DEBUG: guarantees `KVIKIO_LOG_DEBUG` formats and allocates even if
  //    `default_logger()` was already initialized before this test.
  auto& logger           = kvikio::default_logger();
  auto const saved_level = logger.level();
  kvikio::detail::ScopeExit restore_level([&]() noexcept { logger.set_level(saved_level); });
  logger.set_level(rapids_logger::level_enum::debug);

  arm_oom();
  bool const reg_debug = ring.register_buffers(bad_iovs);
  bool const debug_oom = disarm_and_check_triggered();
  EXPECT_FALSE(reg_debug);
  EXPECT_FALSE(ring.has_registered_buffers());
  EXPECT_TRUE(debug_oom)
    << "expected KVIKIO_LOG_DEBUG formatting allocation to trigger injected bad_alloc";

  // 3. Normal read on the SAME `IoUringRing` AND via `IoContext` succeeds cleanly afterward.
  constexpr std::size_t read_bytes = 4096;
  kvikio::test::PatternFile const file{read_bytes};
  kvikio::test::AlignedBuffer ring_buf{read_bytes};
  auto const local_file = kd::LocalFile::open_read(file.path(), false);
  auto* const sqe       = ring.get_sqe();
  ASSERT_NE(sqe, nullptr);
  io_uring_prep_read(sqe, local_file->buffered_fd(), ring_buf.data(), read_bytes, 0);
  io_uring_sqe_set_data64(sqe, 42);
  std::size_t inflight = 0;
  std::stop_source stop_src;
  ASSERT_EQ(ring.submit(1, inflight, stop_src.get_token()), 0);
  ASSERT_EQ(inflight, 1U);
  ASSERT_EQ(ring.wait_without_submit(), 0);
  std::array<io_uring_cqe*, 4> cqes{};
  unsigned const got = ring.peek(cqes);
  ASSERT_EQ(got, 1U);
  EXPECT_EQ(cqes[0]->user_data, 42U);
  EXPECT_EQ(cqes[0]->res, static_cast<int>(read_bytes));
  ring.seen(cqes[0]);
  EXPECT_TRUE(kvikio::test::holds_pattern(ring_buf.data(), 0, read_bytes));

  kx::IoContext context;
  auto const object = context.open(file.path());
  kvikio::test::AlignedBuffer ctx_buf{read_bytes};
  auto const res = kvikio::test::wait_for(context.read(object, {{0, read_bytes}, ctx_buf.data()}));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(res.value, read_bytes);
  EXPECT_TRUE(kvikio::test::holds_pattern(ctx_buf.data(), 0, read_bytes));
#endif
}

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
                  std::span<kd::RequestNode>,
                  int,
                  CUstream,
                  bool) override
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
    ASSERT_NE(err, nullptr);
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
    bool direct_reads_ok = false;
    if (expect_direct) {
      std::array<iovec, num_chunks> probe_iovs{};
      for (std::size_t i = 0; i < num_chunks; ++i) {
        probe_iovs[i] = iovec{wide_buf.data() + i * chunk_bytes, chunk_bytes};
      }
      direct_reads_ok =
        probe_direct_preadv(
          local.direct_io_fd(), probe_iovs, 0, static_cast<ssize_t>(chunk_bytes)) &&
        probe_direct_pread(local.direct_io_fd(),
                           peer_buf.data(),
                           chunk_bytes,
                           0,
                           static_cast<ssize_t>(chunk_bytes)) &&
        probe_direct_pread(
          local.direct_io_fd(), next_buf.data(), chunk_bytes, 0, static_cast<ssize_t>(chunk_bytes));
      std::memset(wide_buf.data(), 0xEE, wide_buf.size());
      std::memset(peer_buf.data(), 0xEE, peer_buf.size());
      std::memset(next_buf.data(), 0xEE, next_buf.size());
    }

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
    ASSERT_NE(failed.error, nullptr);
    EXPECT_THROW(std::rethrow_exception(failed.error), std::bad_alloc);
    EXPECT_EQ(state.ready_count.load(), 1);
    EXPECT_TRUE(state.first_ok);
    ASSERT_TRUE(state.started);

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
      if (direct_reads_ok) {
        EXPECT_EQ(gauges.direct_ops_submitted, 3U);
        EXPECT_EQ(gauges.direct_fallbacks, 0U);
      }
    }
  }
}

TEST_F(IoAllocTest, moved_from_senders_deliver_error_under_oom_without_terminating)
{
  constexpr std::size_t bytes = 4096;
  kvikio::test::PatternFile const file{bytes};
  kvikio::test::AlignedBuffer dst{bytes};
  kx::IoContextOptions opts;
  opts.io_uring.num_reactors = 1;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());

  kvikio::detail::ScopeExit disarm([&] {
    fail_once_armed.store(false, std::memory_order_release);
    fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
    (void)kvikio::test::wait_for(context.close());
  });

  // 1. Moved-from BytesSender::Operation::start() catches bad_alloc while building logic_error.
  {
    auto original = context.read(object, {{0, bytes}, dst.data()});
    auto moved    = std::move(original);
    std::atomic<int> done{0};
    std::exception_ptr err;
    auto op = stdexec::connect(std::move(original), FlagReceiver{&done, nullptr, &err});
    fail_target_tid.store(std::this_thread::get_id(), std::memory_order_relaxed);
    fail_min_size.store(1, std::memory_order_relaxed);
    fail_once_armed.store(true, std::memory_order_release);
    stdexec::start(op);
    bool const injected = !fail_once_armed.exchange(false, std::memory_order_acq_rel);
    EXPECT_TRUE(injected);
    ASSERT_EQ(done.load(std::memory_order_acquire), 2);
    ASSERT_NE(err, nullptr);
    EXPECT_THROW(std::rethrow_exception(err), std::bad_alloc);
    (void)moved;
  }

  // 2. Moved-from DoneSender::Operation::start() catches bad_alloc while building logic_error.
  {
    auto original = context.close();
    auto moved    = std::move(original);
    std::atomic<int> done{0};
    std::exception_ptr err;
    auto op = stdexec::connect(std::move(original), VoidFlagReceiver{&done, &err});
    fail_target_tid.store(std::this_thread::get_id(), std::memory_order_relaxed);
    fail_min_size.store(1, std::memory_order_relaxed);
    fail_once_armed.store(true, std::memory_order_release);
    stdexec::start(op);
    bool const injected = !fail_once_armed.exchange(false, std::memory_order_acq_rel);
    EXPECT_TRUE(injected);
    ASSERT_EQ(done.load(std::memory_order_acquire), 2);
    ASSERT_NE(err, nullptr);
    EXPECT_THROW(std::rethrow_exception(err), std::bad_alloc);
    ASSERT_TRUE(kvikio::test::wait_for(std::move(moved)).succeeded());
  }
}

TEST_F(IoAllocTest, reactor_start_oom_rolls_back_without_leaking_fds_and_allows_retry)
{
  constexpr std::size_t bytes = 4096;
  kvikio::test::PatternFile const file{bytes};
  kvikio::test::AlignedBuffer dst{bytes};
  auto const object        = kd::LocalFile::open_read(file.path(), false);
  auto const baseline_fds  = count_open_fds();
  std::size_t oom_failures = 0;

  bool finished = false;
  for (std::size_t skip = 0; skip < 32; ++skip) {
    {
      kd::IoUringReactor reactor{kd::ReactorConfig{false, 4, 4}, "oom-start"};
      bool threw_bad_alloc = false;
      StartupFault fault{skip};
      {
        kvikio::detail::ScopeExit disarm([] { startup_fault = nullptr; });
        startup_fault = &fault;
        try {
          reactor.start();
        } catch (std::bad_alloc const&) {
          threw_bad_alloc = true;
        }
      }
      ASSERT_EQ(threw_bad_alloc, fault.hit);
      if (!threw_bad_alloc) {
        reactor.shutdown();
        finished = true;
      } else {
        ++oom_failures;
        EXPECT_FALSE(reactor.is_accepting());
        if (baseline_fds.has_value()) { EXPECT_EQ(count_open_fds(), baseline_fds); }

        // Rollback must leave the reactor cleanly restartable.
        reactor.start();
        EXPECT_TRUE(reactor.is_accepting());
        kx::ReadSlice const slice{{0, bytes}, dst.data()};
        DirectRequest req;
        kd::RequestNode node;
        req.reset(bytes);
        node.init(req, *object, nullptr, &slice, 0, 1, bytes, 1, kx::IoPriority::HIGH);
        reactor.enqueue(&node);
        wait_flag(req.done);
        ASSERT_EQ(req.done.load(), 1);
        EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, bytes));
        reactor.shutdown();
      }
    }
    if (baseline_fds.has_value()) { EXPECT_EQ(count_open_fds(), baseline_fds); }
    if (finished) break;
  }
  EXPECT_TRUE(finished);
  EXPECT_GE(oom_failures, 3U);
}

TEST_F(IoAllocTest, odirect_fallback_warning_oom_still_returns_buffered_file)
{
  constexpr std::size_t bytes = 4096;
  auto& logger                = kvikio::default_logger();
  auto const baseline_fds     = count_open_fds();
  auto const prev_level       = logger.level();
  kvikio::detail::ScopeExit restore([&] {
    fail_once_armed.store(false, std::memory_order_release);
    fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);
    logger.set_level(prev_level);
  });

  auto verify_fallback = [&](bool inject_warn_oom) {
    kvikio::test::PatternFile const file{bytes};
    auto const path      = file.path();
    auto const ref       = kd::LocalFile::open_read(path, false);
    std::string const id = std::string{ref->identity()};
    std::size_t const sz = ref->size();
    struct UnlinkState {
      std::filesystem::path path;
      bool arm_oom{false};
      bool unlinked{false};
    } state{path, inject_warn_oom, false};

    auto const object = kd::LocalFile::open_read_for_testing(
      path,
      /*use_direct_io=*/true,
      kd::DirectIoAlignment{4096, 4096, true},
      [](void* arg) {
        auto* st = static_cast<UnlinkState*>(arg);
        std::error_code ec;
        st->unlinked = std::filesystem::remove(st->path, ec) && !ec;
        if (st->arm_oom) {
          fail_target_tid.store(std::this_thread::get_id(), std::memory_order_relaxed);
          fail_min_size.store(1, std::memory_order_relaxed);
          fail_once_armed.store(true, std::memory_order_release);
        }
      },
      &state,
      /*bypass_procfs=*/true);
    bool const injected = !fail_once_armed.exchange(false, std::memory_order_acq_rel);
    fail_target_tid.store(std::thread::id{}, std::memory_order_relaxed);

    ASSERT_TRUE(state.unlinked);
    if (inject_warn_oom) { EXPECT_TRUE(injected); }
    ASSERT_NE(object, nullptr);
    EXPECT_EQ(object->direct_io_fd(), -1);
    EXPECT_GE(object->buffered_fd(), 0);
    EXPECT_EQ(object->size(), sz);
    EXPECT_EQ(object->identity(), id);
    kvikio::test::AlignedBuffer dst{bytes, 0xEE};
    ASSERT_TRUE(
      probe_direct_pread(object->buffered_fd(), dst.data(), bytes, 0, static_cast<ssize_t>(bytes)));
    EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, bytes));
  };

#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
  logger.set_level(rapids_logger::level_enum::warn);
  verify_fallback(/*inject_warn_oom=*/true);
#endif
  // Verify normal fallback with runtime logging disabled (never arm OOM when WARN is inactive).
  logger.set_level(rapids_logger::level_enum::off);
  verify_fallback(/*inject_warn_oom=*/false);
  if (baseline_fds.has_value()) { EXPECT_EQ(count_open_fds(), baseline_fds); }
}

TEST_F(IoAllocTest, slice_device_tracker_and_device_prepare_desc_are_zero_allocation)
{
  // 1. SliceDeviceTracker with pre-allocated SliceDeviceStatePool performs zero hot-path allocs.
  kd::SliceDeviceStatePool pool{8};
  kd::SliceDeviceTracker tracker;
  allocations = 0;
  counting    = true;
  EXPECT_FALSE(tracker.record_device_bytes_copied(0, 8192, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(1, 8192, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(2, 8192, 4096, &pool));
  EXPECT_TRUE(tracker.record_device_bytes_copied(1, 8192, 4096, &pool));
  tracker.suppress_device_slice(2, 8192, 4096, &pool);
  EXPECT_TRUE(tracker.record_device_bytes_copied(0, 8192, 4096, &pool));
  tracker.release_all(&pool);
  counting = false;
  EXPECT_EQ(allocations.load(), 0U);
  EXPECT_EQ(pool.free_count(), pool.capacity());
  EXPECT_EQ(tracker.active_count(), 0U);

  // 2. prepare_read_desc + inline ReadOp construction for pure-device & dual-target slices with
  //    explicit device_id and named stream perform zero heap allocations.
  struct DummyObj final : kd::ObjectImpl {
    DummyObj() : ObjectImpl{Kind::LOCAL_FILE, "d"} {}
    std::size_t size() const noexcept override { return 65536; }
    bool writable() const noexcept override { return false; }
    std::string_view identity() const noexcept override { return {}; }
  };
  struct StagedTransport final : kd::Transport {
    bool accepts(kd::ObjectImpl const&) const noexcept override { return true; }
    bool supports_device_reads(int) const noexcept override { return true; }
    std::shared_ptr<kd::ObjectImpl const> open(std::string_view, kx::OpenOptions const&) override
    {
      return {};
    }
    void submit(kd::RequestCore& owner,
                kd::ObjectImpl const&,
                kd::SliceObserver*,
                std::span<kx::ReadSlice const>,
                std::size_t,
                std::size_t,
                kx::IoPriority,
                std::span<kd::RequestNode>,
                int,
                CUstream,
                bool) override
    {
      owner.set_initial_tasks(1);
      owner.on_complete();
    }
    void request_stop() noexcept override {}
    void join() noexcept override {}
    bool on_worker_thread() const noexcept override { return false; }
  } transport;

  auto const obj = std::make_shared<DummyObj>();
  std::array<std::byte, 8192> host_buf{};
  std::array<std::byte, 4096> fake_dev{};
  std::array<kx::ReadSlice, 2> const slices{
    kx::ReadSlice{{0, 8192}, host_buf.data(), {}, fake_dev.data(), 1, kx::ByteRange{1024, 4096}},
    kx::ReadSlice{{8192, 4096}, nullptr, {}, fake_dev.data(), 2},
  };
  auto const fake_stream = reinterpret_cast<CUstream>(std::uintptr_t{0x1234});

  allocations = 0;
  counting    = true;
  auto desc   = kd::prepare_read_desc(transport,
                                    nullptr,
                                    obj,
                                    slices,
                                    false,
                                    kx::IoPriority::HIGH,
                                      {},
                                    kx::DirectIoPolicy::AUTO,
                                    kx::GdsPolicy::AUTO,
                                    fake_stream,
                                    0);
  alignas(std::max_align_t) std::byte storage[kd::bytes_inline_op_size];
  auto* op = desc.emplace.value(std::move(desc), storage, sizeof(storage));
  struct LocalWaiter final : kd::Waiter<std::size_t> {
    bool done{false};
    LocalWaiter() noexcept { notify = &on_done; }
    static void on_done(kd::WaiterBase* b) noexcept
    {
      static_cast<LocalWaiter&>(static_cast<kd::Waiter<std::size_t>&>(*b)).done = true;
    }
  } waiter;
  op->start_bytes(waiter);
  op->destroy();
  counting = false;

  EXPECT_EQ(allocations.load(), 0U);
  EXPECT_TRUE(waiter.done);
  EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
  ASSERT_TRUE(waiter.value.has_value());
  EXPECT_EQ(*waiter.value, 12288U);
}

#ifdef KVIKIO_IO_URING_HTTP_FOUND
TEST_F(IoAllocTest, http_url_allocation_failure_completes_once)
{
  kd::net::transport_options opts{};
  opts.max_connections = 1;
  kd::net::uring_transport transport{opts, {}};
  kd::net::exchange request{};
  request.url = "http://127.0.0.1/" + std::string(256, 'x');
  ThreadAllocFault fault{0, 1, true};
  {
    kvikio::detail::ScopeExit disarm([]() noexcept { thread_alloc_fault = nullptr; });
    thread_alloc_fault = &fault;
    transport.submit(0, std::move(request));
  }
  ASSERT_GT(fault.count, 0U);
  auto const& done = transport.poll();
  ASSERT_EQ(done.size(), 1U);
  EXPECT_EQ(done.front().result.ec, std::errc::not_enough_memory);
  EXPECT_FALSE(transport.busy(0));
  EXPECT_TRUE(transport.poll().empty());
}

TEST_F(IoAllocTest, http_placement_and_iowq_result_oom_noexcept)
{
  namespace http = kvikio::experimental::detail::http;

  // Enable runtime DEBUG logging so WARN/DEBUG log formatting allocations inside noexcept
  // placement helpers are also exercised under injected bad_alloc.
  auto& logger           = kvikio::default_logger();
  auto const saved_level = logger.level();
  kvikio::detail::ScopeExit restore_level([&]() noexcept { logger.set_level(saved_level); });
  logger.set_level(rapids_logger::level_enum::debug);

  auto const mine = http::get_current_thread_affinity();
  ASSERT_FALSE(mine.empty());

  http::http_pool_plan plan;
  plan.num_reactors        = 1;
  plan.pin_cpus            = {mine.front()};
  auto const expected_iowq = http::compute_iowq_cpus(mine, plan.pin_cpus);

  // 1. apply_reactor_thread_placement under single-shot (fail_at) and sustained (fail_from) OOM.
  for (bool const sustained : {false, true}) {
    for (bool const raise : {false, true}) {
      bool clean                = false;
      std::size_t injected_runs = 0;
      for (std::size_t n = 1; n < 1000 && !clean; ++n) {
        http::reset_placement_warnings_for_testing();
        http::reactor_placement placed;
        std::vector<int> before;
        std::vector<int> after;
        std::size_t made = 0;
        std::thread([&] {
          before = http::get_current_thread_affinity();
          {
            ThreadAllocFault fault{0, n, sustained};
            kvikio::detail::ScopeExit disarm([]() noexcept { thread_alloc_fault = nullptr; });
            thread_alloc_fault = &fault;
            placed             = http::apply_reactor_thread_placement(plan, 0, raise);
            made               = fault.count;
          }
          after = http::get_current_thread_affinity();
        }).join();
        clean = made < n;
        if (!clean) { ++injected_runs; }
        SCOPED_TRACE(::testing::Message()
                     << "fail " << (sustained ? "from" : "at") << " allocation " << n << " of "
                     << made << (raise ? ", raise priority" : ""));
        if (placed.pinned) {
          EXPECT_EQ(placed.cpu, mine.front());
          EXPECT_EQ(after, (std::vector<int>{mine.front()}));
          EXPECT_TRUE(placed.iowq_cpus.empty() || placed.iowq_cpus == expected_iowq);
          if (placed.priority.achieved == http::reactor_priority::kind::realtime_fifo) {
            EXPECT_EQ(placed.priority.description,
                      "SCHED_FIFO " + std::to_string(placed.priority.value));
          } else if (placed.priority.achieved == http::reactor_priority::kind::nice) {
            EXPECT_EQ(placed.priority.description, "nice " + std::to_string(placed.priority.value));
          } else {
            EXPECT_EQ(placed.priority.value, 0);
          }
        } else {
          EXPECT_EQ(placed.cpu, -1);
          EXPECT_EQ(after, before);
          EXPECT_TRUE(placed.iowq_cpus.empty());
        }
        if (clean) {
          EXPECT_TRUE(placed.pinned);
          EXPECT_EQ(placed.iowq_cpus, expected_iowq);
          EXPECT_FALSE(placed.priority.description.empty());
        }
      }
      EXPECT_TRUE(clean);
      EXPECT_GT(injected_runs, 0U);
    }
  }

  // 2. handle_iowq_affinity_result under single-shot (fail_at) and sustained (fail_from) OOM.
  {
    ThreadAllocFault fault{0, 1, /*sustained=*/true};
    bool ok = false;
    {
      kvikio::detail::ScopeExit disarm([]() noexcept { thread_alloc_fault = nullptr; });
      thread_alloc_fault = &fault;
      ok                 = http::handle_iowq_affinity_result(0);
    }
    EXPECT_TRUE(ok);
    EXPECT_EQ(fault.count, 0U);
  }

  for (int const rc : {-EINVAL, -ENOSYS, -EPERM}) {
    for (bool const sustained : {false, true}) {
      bool clean                                 = false;
      [[maybe_unused]] std::size_t injected_runs = 0;
      for (std::size_t n = 1; n < 1000 && !clean; ++n) {
        http::reset_placement_warnings_for_testing();
        bool ok          = true;
        std::size_t made = 0;
        {
          ThreadAllocFault fault{0, n, sustained};
          kvikio::detail::ScopeExit disarm([]() noexcept { thread_alloc_fault = nullptr; });
          thread_alloc_fault = &fault;
          ok                 = http::handle_iowq_affinity_result(rc);
          made               = fault.count;
        }
        EXPECT_FALSE(ok);
        clean = made < n;
        if (!clean) { ++injected_runs; }
      }
      EXPECT_TRUE(clean);
      if (rc == -EINVAL || rc == -ENOSYS) {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
        EXPECT_GT(injected_runs, 0U);
#endif
      } else {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_DEBUG
        EXPECT_GT(injected_runs, 0U);
#endif
      }
    }
  }
}
#endif
