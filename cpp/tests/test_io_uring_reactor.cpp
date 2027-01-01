/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box tests for the io_uring reactor (planning, scheduling, priority, and direct I/O
// alignment).

#include <fcntl.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stop_token>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger_macros.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/local_file.hpp"
#include "experimental/request.hpp"
#include "utils/child_process.hpp"
#include "utils/io_test_utils.hpp"
#include "utils/io_uring_test_utils.hpp"
#include "utils/utils.hpp"

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;
using kvikio::test::AlignedBuffer;
using kvikio::test::pattern_byte;
using kvikio::test::PatternFile;

namespace {

constexpr std::size_t block = 4096;

/// How a test request settled.
struct Settled {
  bool ok{false};
  bool stopped{false};
  std::size_t bytes{0};
  std::error_code code{};
  bool other_error{false};
};

/**
 * @brief A request enqueued directly on a reactor: one node of contiguous host slices.
 *
 * It must outlive the reactor's use of it: declare it before the reactor, or keep it until the
 * reactor shut down (the destructor waits a bounded time for the reactor to drop its node).
 */
class TestRequest final : public kd::RequestCore {
 public:
  using Callback = std::function<void(Settled const&)>;

  /// Slices of @p ranges read into @p destination at the same offsets.
  TestRequest(std::shared_ptr<kd::ObjectImpl const> object,
              std::vector<kx::ByteRange> const& ranges,
              std::uint8_t* destination,
              kx::IoPriority priority     = kx::IoPriority::HIGH,
              kd::SliceObserver* observer = nullptr)
    : _object{std::move(object)}
  {
    std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
    for (auto const& r : ranges) {
      targets.emplace_back(r, destination + r.offset);
    }
    init(targets, priority, observer);
  }

  /// Slices of @p targets (range, destination).
  TestRequest(std::shared_ptr<kd::ObjectImpl const> object,
              std::vector<std::pair<kx::ByteRange, std::uint8_t*>> const& targets,
              kx::IoPriority priority     = kx::IoPriority::HIGH,
              kd::SliceObserver* observer = nullptr)
    : _object{std::move(object)}
  {
    init(targets, priority, observer);
  }

  /// One slice of chunks.
  TestRequest(std::shared_ptr<kd::ObjectImpl const> object,
              kx::ByteRange slice,
              std::span<kx::HostChunk const> chunks,
              kx::IoPriority priority     = kx::IoPriority::HIGH,
              kd::SliceObserver* observer = nullptr)
    : _object{std::move(object)}
  {
    _slices.push_back(kx::ReadSlice{slice, nullptr, chunks});
    finish_init(priority, observer);
  }

  ~TestRequest()
  {
    if (_enqueued && _future.valid() &&
        _future.wait_for(std::chrono::seconds{30}) != std::future_status::ready) {
      // A timed-out test must not free a node still owned by the worker.
      ADD_FAILURE() << "destroying an outstanding reactor request";
      std::terminate();
    }
  }

  void on_settled(Callback cb) { _callback = std::move(cb); }

  void enqueue_on(kd::IoUringReactor& reactor)
  {
    _enqueued = true;
    _reactor.store(&reactor, std::memory_order_seq_cst);
    reactor.enqueue(&_node);
  }

  void set_wake_on_stop(bool enabled) noexcept { _wake_on_stop = enabled; }

  [[nodiscard]] std::optional<Settled> wait(std::chrono::seconds timeout = std::chrono::seconds{30})
  {
    if (_settled.has_value()) return _settled;
    if (_future.wait_for(timeout) != std::future_status::ready) return std::nullopt;
    _settled = _future.get();
    return _settled;
  }

  void stop() noexcept { request_stop(); }

 protected:
  void on_stop() noexcept override
  {
    if (!_wake_on_stop) return;
    if (auto* const r = _reactor.load(std::memory_order_seq_cst); r != nullptr) { r->wake(); }
  }

  void resolved(std::exception_ptr error, bool stopped) noexcept override
  {
    Settled result;
    result.stopped = stopped;
    if (!stopped && error == nullptr) {
      result.ok    = true;
      result.bytes = bytes_requested();
    } else if (error != nullptr) {
      try {
        std::rethrow_exception(error);
      } catch (std::system_error const& e) {
        result.code = e.code();
      } catch (...) {
        result.other_error = true;
      }
    }
    if (_callback) _callback(result);
    // The waiter can destroy this request as soon as the result becomes ready.
    auto promise = std::move(_promise);
    promise.set_value(result);
  }

 private:
  void init(std::vector<std::pair<kx::ByteRange, std::uint8_t*>> const& targets,
            kx::IoPriority priority,
            kd::SliceObserver* observer)
  {
    for (auto const& [r, destination] : targets) {
      _slices.push_back(kx::ReadSlice{r, destination});
    }
    finish_init(priority, observer);
  }

  void finish_init(kx::IoPriority priority, kd::SliceObserver* observer)
  {
    std::size_t bytes     = 0;
    std::size_t non_empty = 0;
    for (auto const& slice : _slices) {
      if (slice.range.size == 0) continue;
      bytes += slice.range.size;
      ++non_empty;
    }
    reset_core(bytes, 1);
    _node.init(*this,
               *_object,
               observer,
               _slices.data(),
               0,
               _slices.size(),
               bytes,
               non_empty,
               priority == kx::IoPriority::AUTO ? kx::IoPriority::HIGH : priority);
    _future = _promise.get_future();
  }

  std::shared_ptr<kd::ObjectImpl const> _object;
  std::vector<kx::ReadSlice> _slices;
  kd::RequestNode _node;
  std::atomic<kd::IoUringReactor*> _reactor{nullptr};
  bool _wake_on_stop{true};
  bool _enqueued{false};
  std::promise<Settled> _promise;
  std::future<Settled> _future;
  std::optional<Settled> _settled;
  Callback _callback;
};

/// Request whose `resolved()` invokes a callback and immediately deletes itself, exercising
/// production `ReadOp` lifetime where settling the last credit frees the node inline.
class SelfDestroyingRequest final : public kd::RequestCore {
 public:
  SelfDestroyingRequest(std::shared_ptr<kd::ObjectImpl const> object,
                        std::vector<std::pair<kx::ByteRange, std::uint8_t*>> const& targets,
                        kx::IoPriority priority,
                        std::function<void(Settled const&)> on_done)
    : _object{std::move(object)}, _on_done{std::move(on_done)}
  {
    std::size_t bytes     = 0;
    std::size_t non_empty = 0;
    for (auto const& [r, destination] : targets) {
      _slices.push_back(kx::ReadSlice{r, destination});
      if (r.size == 0) continue;
      bytes += r.size;
      ++non_empty;
    }
    reset_core(bytes, 1);
    _node.init(*this,
               *_object,
               nullptr,
               _slices.data(),
               0,
               _slices.size(),
               bytes,
               non_empty,
               priority == kx::IoPriority::AUTO ? kx::IoPriority::HIGH : priority);
  }

  void enqueue_on(kd::IoUringReactor& reactor)
  {
    _reactor.store(&reactor, std::memory_order_seq_cst);
    reactor.enqueue(&_node);
  }

  void stop() noexcept { request_stop(); }

 protected:
  void on_stop() noexcept override
  {
    if (auto* const r = _reactor.load(std::memory_order_seq_cst); r != nullptr) { r->wake(); }
  }

  void resolved(std::exception_ptr error, bool stopped) noexcept override
  {
    Settled result;
    result.stopped = stopped;
    if (!stopped && error == nullptr) {
      result.ok    = true;
      result.bytes = bytes_requested();
    } else if (error != nullptr) {
      try {
        std::rethrow_exception(error);
      } catch (std::system_error const& e) {
        result.code = e.code();
      } catch (...) {
        result.other_error = true;
      }
    }
    auto cb = std::move(_on_done);
    delete this;
    if (cb) cb(result);
  }

 private:
  std::shared_ptr<kd::ObjectImpl const> _object;
  std::vector<kx::ReadSlice> _slices;
  kd::RequestNode _node;
  std::atomic<kd::IoUringReactor*> _reactor{nullptr};
  std::function<void(Settled const&)> _on_done;
};

// Lightweight linker-wrap observation hook (always installed before reactor start and cleared
// after shutdown join so worker accesses are race-free).
struct ReactorWrapHook {
  std::atomic<unsigned> submit_calls{0};
  std::atomic<unsigned> submit_and_wait_calls{0};
  std::atomic<unsigned> submit_and_wait_returns{0};
  bool invalidate_cancel{false};
  bool empty_after_get_events{false};  ///< Worker-only observation after the real call.
  std::function<void(io_uring*)> on_before_submit{};
  std::function<void(io_uring*)> on_after_submit{};
  std::function<int(io_uring*)> on_get_events{};
  std::function<int()> on_sync_cancel{};
};
std::atomic<ReactorWrapHook*> wrap_hook{nullptr};

/// Declare before the reactor. The writer returned by enqueue_on() then closes before join,
/// while the requests and their destinations stay alive through join, even on ASSERT failure.
struct PipeReads {
  AlignedBuffer destination;
  std::deque<TestRequest> requests;

  PipeReads(std::size_t count,
            std::size_t slices_per_request,
            std::size_t bytes           = block,
            kx::IoPriority priority     = kx::IoPriority::HIGH,
            kd::SliceObserver* observer = nullptr)
    : destination{count * slices_per_request * bytes}
  {
    std::array<int, 2> ends{};
    if (::pipe2(ends.data(), O_CLOEXEC) != 0) {
      throw std::system_error(errno, std::generic_category(), "pipe2");
    }
    kd::FileDescriptor reader{ends[0]};
    _writer = kd::FileDescriptor{ends[1]};
    // Only the writer may be nonblocking: io_uring reads must wait rather than return EAGAIN.
    if (::fcntl(_writer.get(), F_SETFL, O_NONBLOCK) != 0) {
      throw std::system_error(errno, std::generic_category(), "fcntl");
    }
    auto object = std::make_shared<kd::LocalFile const>("pipe",
                                                        std::move(reader),
                                                        kd::FileDescriptor{},
                                                        destination.size(),
                                                        "",
                                                        kd::DirectIoAlignment{0, 0, false});
    std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
    auto* next = destination.data();
    for (std::size_t i = 0; i < count; ++i) {
      targets.clear();
      for (std::size_t j = 0; j < slices_per_request; ++j) {
        targets.emplace_back(kx::ByteRange{0, bytes}, next);
        next += bytes;
      }
      requests.emplace_back(object, targets, priority, observer);
    }
  }

  [[nodiscard]] kd::FileDescriptor enqueue_on(kd::IoUringReactor& reactor)
  {
    for (auto& request : requests) {
      request.enqueue_on(reactor);
    }
    return std::move(_writer);
  }

 private:
  kd::FileDescriptor _writer;
};

/// A started reactor with @p slices_per_pass and @p low_service_interval.
class TestReactor {
 public:
  explicit TestReactor(std::size_t slices_per_pass,
                       std::size_t low_service_interval = kx::IoUringOptions{}.low_service_interval,
                       std::size_t submission_cap       = 0)
    : _reactor{kd::ReactorConfig{true, slices_per_pass, low_service_interval, submission_cap},
               "test-reactor"}
  {
    _reactor.start();
  }
  ~TestReactor() { _reactor.shutdown(); }

  [[nodiscard]] kd::IoUringReactor& get() noexcept { return _reactor; }

 private:
  kd::IoUringReactor _reactor;
};

[[nodiscard]] std::shared_ptr<kd::ObjectImpl const> open(PatternFile const& file)
{
  return kd::LocalFile::open_read(file.path(), true);
}

/// One contiguous slice per element; odd slices of a ragged layout are unaligned at both ends.
[[nodiscard]] std::vector<kx::ByteRange> slice_ranges(std::size_t count,
                                                      std::size_t stride,
                                                      bool ragged)
{
  std::vector<kx::ByteRange> out;
  for (std::size_t i = 0; i < count; ++i) {
    std::size_t const head = ragged && (i % 2 == 1) ? 7 : 0;
    std::size_t const tail = ragged && (i % 2 == 1) ? 5 : 0;
    out.push_back(kx::ByteRange{i * stride + head, stride - head - tail});
  }
  return out;
}

/**
 * Holds reactor workers inside a slice observer until released, so a test can fill a reactor's
 * queue while its worker provably takes nothing from it. Gives up after 30 s.
 */
class WorkerPlug final : public kd::SliceObserver {
 public:
  ~WorkerPlug() { release(); }

  void on_slice_progress(
    std::size_t, kx::ReadSlice const&, kx::ByteRange, kd::ChunkRange, bool) noexcept override
  {
    _entered.fetch_add(1);
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!_released.load() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
  }

  [[nodiscard]] bool wait_held(std::size_t count) const
  {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (_entered.load() < count) {
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    return true;
  }

  void release() noexcept { _released.store(true); }

 private:
  std::atomic<std::size_t> _entered{0};
  std::atomic<bool> _released{false};
};

template <class Predicate>
bool eventually(Predicate predicate, std::chrono::seconds timeout = std::chrono::seconds{10})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::yield();
  }
  return true;
}

bool waiting_with_depth(kd::IoUringReactor& reactor, std::size_t depth)
{
  return eventually([&] {
    auto const gauges = reactor.take_gauges();
    return gauges.sleeping && gauges.max_inflight_ops == depth;
  });
}

/// Wait until @p reactor publishes sleeping state (e.g. an idle reactor parked in `ppoll`).
void wait_until_sleeping(kd::IoUringReactor& reactor)
{
  EXPECT_TRUE(eventually([&] { return reactor.take_gauges().sleeping; }));
}

/// Wait until @p reactor is sleeping inside `io_uring_submit_and_wait` and return the observed
/// `(calls, returns)` pair (`calls > returns`).
std::pair<unsigned, unsigned> wait_in_submit_and_wait(kd::IoUringReactor& reactor,
                                                      ReactorWrapHook& hook)
{
  unsigned calls   = 0;
  unsigned returns = 0;
  EXPECT_TRUE(eventually([&] {
    calls   = hook.submit_and_wait_calls.load(std::memory_order_acquire);
    returns = hook.submit_and_wait_returns.load(std::memory_order_acquire);
    return reactor.take_gauges().sleeping && calls > returns;
  }));
  return {calls, returns};
}

/// Wait until @p reactor has submitted more bytes than @p before and re-entered sleep, returning
/// the submitted-byte delta (or 0 on timeout).
std::uint64_t wait_bytes_delta(kd::IoUringReactor& reactor, std::uint64_t before)
{
  std::uint64_t after = before;
  bool const ok       = eventually([&] {
    auto const gauges = reactor.take_gauges();
    after             = gauges.bytes_submitted;
    return gauges.sleeping && after > before;
  });
  return ok ? (after - before) : 0;
}

bool probe_direct_preadv(int fd, std::span<iovec const> iovs, off_t offset, ssize_t expected)
{
  ssize_t rc = 0;
  do {
    rc = ::preadv(fd, iovs.data(), static_cast<int>(iovs.size()), offset);
  } while (rc == -1 && errno == EINTR);
  return rc == expected;
}

bool write_all_nonblocking(int fd,
                           std::span<std::uint8_t const> data,
                           std::chrono::seconds timeout = std::chrono::seconds{5})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  std::size_t written = 0;
  while (written < data.size()) {
    ssize_t const n = ::write(fd, data.data() + written, data.size() - written);
    if (n > 0) {
      written += static_cast<std::size_t>(n);
      continue;
    }
    if (n == -1 && errno == EINTR) continue;
    if (n == -1 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      auto const now = std::chrono::steady_clock::now();
      if (now >= deadline) return false;
      auto const remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
      auto const wait_ms = static_cast<int>(std::clamp<std::chrono::milliseconds::rep>(
        remaining_ms, 1, std::numeric_limits<int>::max()));
      pollfd pfd{fd, POLLOUT, 0};
      int const ready = ::poll(&pfd, 1, wait_ms);
      if (ready < 0 && errno != EINTR) return false;
      if (ready > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) return false;
      continue;
    }
    return false;
  }
  return true;
}

class ReactorTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

}  // namespace

// -------------------------------------------------------------------------------------------------
// Reactor admission and short reads

TEST_F(ReactorTest, cancels_rejected_work_outside_the_enqueue_lock)
{
  // A rejected node's cancellation resolves its request inline, and the resolution may submit
  // another request on the same reactor: enqueue() must have released its lock by then, or the
  // re-entry deadlocks on this thread.
  PatternFile const file{block};
  auto const object = open(file);
  auto buffer       = std::make_shared<AlignedBuffer>(block);
  auto finished     = std::make_shared<std::promise<std::pair<Settled, Settled>>>();
  auto watchdog     = finished->get_future();
  std::thread([object, buffer, finished] {
    try {
      kd::IoUringReactor reactor{kd::ReactorConfig{}, ""};
      reactor.start();
      reactor.shutdown();
      auto inner =
        std::make_unique<TestRequest>(object, std::vector<kx::ByteRange>{{0, 1}}, buffer->data());
      TestRequest outer{object, std::vector<kx::ByteRange>{{0, 1}}, buffer->data()};
      outer.on_settled([&](Settled const&) { inner->enqueue_on(reactor); });
      outer.enqueue_on(reactor);
      auto const a = outer.wait();
      auto const b = inner->wait();
      finished->set_value({a.value_or(Settled{}), b.value_or(Settled{})});
    } catch (...) {
      finished->set_exception(std::current_exception());
    }
  }).detach();
  ASSERT_EQ(watchdog.wait_for(std::chrono::seconds{5}), std::future_status::ready);
  auto const [outer, inner] = watchdog.get();
  EXPECT_TRUE(outer.stopped);
  EXPECT_TRUE(inner.stopped);
}

TEST_F(ReactorTest, short_reads_resume_at_the_first_undelivered_byte)
{
  // Cap syscalls to 3000 bytes to force multi-part short-read resumption on contiguous and
  // chunked targets.
  constexpr std::size_t total = 64 * 1024;
  PatternFile const file{total};
  auto const object = open(file);
  AlignedBuffer contiguous{total};
  AlignedBuffer chunked{total};
  std::vector<kx::HostChunk> chunks;
  for (std::size_t at = 0; at < total; at += 10000) {
    chunks.push_back(
      kx::HostChunk{{at, std::min<std::size_t>(10000, total - at)}, chunked.data() + at, at});
  }
  {
    TestRequest whole{object, std::vector<kx::ByteRange>{{0, total}}, contiguous.data()};
    TestRequest pieces{object, kx::ByteRange{0, total}, chunks};
    TestReactor reactor{4, kx::IoUringOptions{}.low_service_interval, 3000};
    whole.enqueue_on(reactor.get());
    pieces.enqueue_on(reactor.get());
    auto const a = whole.wait();
    auto const b = pieces.wait();
    ASSERT_TRUE(a && a->ok);
    ASSERT_TRUE(b && b->ok);
    EXPECT_EQ(a->bytes, total);
    EXPECT_EQ(b->bytes, total);
    // More system calls than operations were submitted.
    EXPECT_GT(reactor.get().take_gauges().bytes_submitted, 0);
  }
  EXPECT_TRUE(kvikio::test::holds_pattern(contiguous.data(), 0, total));
  EXPECT_TRUE(kvikio::test::holds_pattern(chunked.data(), 0, total));
}

// -------------------------------------------------------------------------------------------------
// slices_per_pass

TEST_F(ReactorTest, slices_per_pass_caps_depth_preserves_bytes_and_ignores_spurious_wakeups)
{
  // 1. Depth scaling across slices_per_pass = 1, 8, 0 on ragged aligned/unaligned slices.
  constexpr std::size_t n_slices = 64;
  constexpr std::size_t stride   = 64UL << 10;
  constexpr std::size_t total    = n_slices * stride;
  PatternFile const file{total};
  auto const ranges    = slice_ranges(n_slices, stride, true);
  std::size_t expected = 0;
  for (auto const& r : ranges) {
    expected += r.size;
  }
  auto run_depth = [&](std::size_t spp) {
    AlignedBuffer dst{total, 0xA5};
    TestRequest req{open(file), ranges, dst.data()};
    TestReactor reactor{spp};
    req.enqueue_on(reactor.get());
    auto const res = req.wait();
    bool const ok  = res && res->ok && res->bytes == expected;
    EXPECT_TRUE(ok);
    if (ok) {
      for (auto const& r : ranges) {
        EXPECT_TRUE(kvikio::test::holds_pattern(dst.data() + r.offset, r.offset, r.size));
      }
    }
    return reactor.get().take_gauges().max_inflight_ops;
  };
  EXPECT_LE(run_depth(1), 2);
  EXPECT_GE(run_depth(8), 8);
  EXPECT_GE(run_depth(0), 32);

  // 2. Spurious wakeups while a pipe read is in flight never expand extra passes.
  constexpr std::size_t pipe_slices = 4;
  PipeReads reads{1, pipe_slices, block};
  TestReactor reactor{1};
  auto write_end = reads.enqueue_on(reactor.get());
#ifdef F_SETPIPE_SZ
  // Best-effort shrink to 8 KiB so the 16 KiB payload exercises bounded EAGAIN retries too.
  std::ignore = ::fcntl(write_end.get(), F_SETPIPE_SZ, static_cast<int>(2 * block));
#endif
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().max_inflight_ops == 1; }));
  for (int i = 0; i < 6; ++i) {
    reactor.get().wake();
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }
  EXPECT_EQ(reactor.get().take_gauges().max_inflight_ops, 1);
  for (std::size_t i = 0; i < pipe_slices; ++i) {
    std::vector<std::uint8_t> const msg(block, static_cast<std::uint8_t>(i + 1));
    ASSERT_TRUE(write_all_nonblocking(write_end.get(), msg));
  }
  auto const res = reads.requests.front().wait();
  ASSERT_TRUE(res && res->ok && res->bytes == pipe_slices * block);
  EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 2);
  for (std::size_t i = 0; i < pipe_slices; ++i) {
    auto const* const slice_data = reads.destination.data() + i * block;
    auto const expected_byte     = static_cast<std::uint8_t>(i + 1);
    EXPECT_TRUE(std::all_of(
      slice_data, slice_data + block, [&](std::uint8_t b) { return b == expected_byte; }));
  }
}

// -------------------------------------------------------------------------------------------------
// Priority

TEST_F(ReactorTest, high_priority_preempts_low_and_bounded_service_prevents_starvation)
{
  EXPECT_EQ(kx::IoUringOptions{}.low_service_interval, 4);
  EXPECT_EQ(kx::IoUringOptions{}.slices_per_pass, 4);

  constexpr std::size_t stride = 64UL << 10;

  // 1. High preempts an active low request and both complete cleanly.
  {
    PatternFile const big{256 * stride};
    auto const ranges = slice_ranges(256, stride, false);
    AlignedBuffer low_dst{256 * stride};
    AlignedBuffer high_dst{256 * stride};
    WorkerPlug low_plug;
    TestRequest low{open(big), ranges, low_dst.data(), kx::IoPriority::LOW, &low_plug};
    TestRequest high{open(big), std::vector<kx::ByteRange>{ranges.back()}, high_dst.data()};
    TestReactor reactor{1};
    kvikio::detail::ScopeExit release_low([&] { low_plug.release(); });
    low.enqueue_on(reactor.get());
    ASSERT_TRUE(low_plug.wait_held(1));
    high.enqueue_on(reactor.get());
    low_plug.release();
    auto const h = high.wait();
    auto const l = low.wait();
    ASSERT_TRUE(h && h->ok && l && l->ok);
    EXPECT_GE(reactor.get().take_gauges().preemptions, 1);
  }

  // 2. Bounded low service (interval=4) grants turns under a high backlog; interval=0 stays strict.
  auto race_backlog = [&](std::size_t interval) {
    constexpr std::size_t slots      = kd::max_slices_per_pass;
    constexpr std::size_t sat_bytes  = 32;
    constexpr std::size_t high_bytes = 64;
    constexpr std::size_t low_bytes  = 128;
    constexpr std::size_t n_high     = 12;
    constexpr std::size_t n_low      = 4;
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{n_high, 1, high_bytes};
    PipeReads low{1, n_low, low_bytes, kx::IoPriority::LOW};

    TestReactor reactor{/*slices_per_pass=*/1, interval};
    auto sat_writer = sat.enqueue_on(reactor.get());
    EXPECT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_writer = highs.enqueue_on(reactor.get());
    auto low_writer  = low.enqueue_on(reactor.get());

    std::string turns;
    std::vector<std::uint8_t> const sat_msg(sat_bytes, 0x11);
    auto before = reactor.get().take_gauges().bytes_submitted;
    for (std::size_t step = 0; step < n_high + n_low; ++step) {
      EXPECT_TRUE(write_all_nonblocking(sat_writer.get(), sat_msg));
      auto const delta = wait_bytes_delta(reactor.get(), before);
      if (delta == high_bytes) {
        turns.push_back('H');
      } else if (delta == low_bytes) {
        turns.push_back('L');
      } else {
        turns.push_back('?');
      }
      before += delta;
    }
    auto const grants = reactor.get().take_gauges().low_service_grants;

    // Complete all HIGH and LOW reads separately from turn attribution.
    std::vector<std::uint8_t> const high_msg(n_high * high_bytes, 0x22);
    std::vector<std::uint8_t> const low_msg(n_low * low_bytes, 0x33);
    EXPECT_TRUE(write_all_nonblocking(high_writer.get(), high_msg));
    EXPECT_TRUE(write_all_nonblocking(low_writer.get(), low_msg));
    for (auto& h : highs.requests) {
      auto const res = h.wait(std::chrono::seconds{5});
      EXPECT_TRUE(res && res->ok && res->bytes == high_bytes);
    }
    auto const l = low.requests.front().wait(std::chrono::seconds{5});
    EXPECT_TRUE(l && l->ok && l->bytes == n_low * low_bytes);
    sat_writer = kd::FileDescriptor{};
    for (auto& s : sat.requests) {
      auto const res = s.wait(std::chrono::seconds{5});
      EXPECT_TRUE(res.has_value());
    }
    return std::pair{turns, grants};
  };

  auto const [bounded_turns, bounded_grants] = race_backlog(4);
  EXPECT_EQ(bounded_turns, "HHHHLHHHHLHHHHLL");
  EXPECT_EQ(bounded_grants, 3U);
  auto const [strict_turns, strict_grants] = race_backlog(0);
  EXPECT_EQ(strict_turns, "HHHHHHHHHHHHLLLL");
  EXPECT_EQ(strict_grants, 0U);
}

TEST_F(ReactorTest, stopped_and_shutdown_low_requests_settle_under_strict_priority_high_traffic)
{
  constexpr std::size_t stride   = 64UL << 10;
  constexpr std::size_t n_slices = 256;
  constexpr std::size_t total    = n_slices * stride;
  PatternFile const file{total};
  auto const ranges = slice_ranges(n_slices, stride, false);
  auto const object = open(file);

  // 1. Stopping a queued/parked low request under strict priority & a long high request settles it
  //    promptly without disturbing the high request.
  {
    AlignedBuffer low_dst{total};
    AlignedBuffer high_dst{total};
    WorkerPlug low_plug;
    WorkerPlug high_plug;
    TestRequest low{object, ranges, low_dst.data(), kx::IoPriority::LOW, &low_plug};
    TestRequest high{object, ranges, high_dst.data(), kx::IoPriority::HIGH, &high_plug};
    TestReactor reactor{1, /*low_service_interval=*/0};
    kvikio::detail::ScopeExit release_plugs([&] {
      low_plug.release();
      high_plug.release();
    });
    low.enqueue_on(reactor.get());
    ASSERT_TRUE(low_plug.wait_held(1));
    high.enqueue_on(reactor.get());
    low_plug.release();
    ASSERT_TRUE(high_plug.wait_held(1));
    EXPECT_GE(reactor.get().take_gauges().preemptions, 1U);
    low.stop();
    high_plug.release();
    auto const l = low.wait(std::chrono::seconds{10});
    ASSERT_TRUE(l && l->stopped);
    auto const h = high.wait();
    ASSERT_TRUE(h && h->ok);
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 0);
  }

  // 2. Shutdown cancels a parked low request and leaves queued_bytes == 0.
  {
    AlignedBuffer low_dst{total};
    AlignedBuffer high_dst{total};
    WorkerPlug low_plug;
    WorkerPlug high_plug;
    TestRequest low{object, ranges, low_dst.data(), kx::IoPriority::LOW, &low_plug};
    TestRequest high{object, ranges, high_dst.data(), kx::IoPriority::HIGH, &high_plug};
    TestReactor reactor{1, /*low_service_interval=*/0};
    std::atomic<bool> stop_releaser{false};
    std::thread releaser;
    kvikio::detail::ScopeExit cleanup([&] {
      stop_releaser.store(true, std::memory_order_release);
      low_plug.release();
      high_plug.release();
      if (releaser.joinable()) releaser.join();
    });
    low.enqueue_on(reactor.get());
    ASSERT_TRUE(low_plug.wait_held(1));
    high.enqueue_on(reactor.get());
    low_plug.release();
    ASSERT_TRUE(high_plug.wait_held(1));
    EXPECT_GE(reactor.get().take_gauges().preemptions, 1U);
    releaser = std::thread([&] {
      while (!stop_releaser.load(std::memory_order_acquire) && reactor.get().is_accepting()) {
        std::this_thread::yield();
      }
      high_plug.release();
    });
    reactor.get().shutdown();
    releaser.join();
    auto const l = low.wait(std::chrono::seconds{0});
    auto const h = high.wait(std::chrono::seconds{0});
    ASSERT_TRUE(l && l->stopped && h && (h->ok || h->stopped));
    EXPECT_EQ(reactor.get().queued_bytes(), 0);
  }
}

// -------------------------------------------------------------------------------------------------
// Dispatch over the reactors of a context

TEST_F(ReactorTest, a_wide_host_read_queues_one_entry_per_target_reactor)
{
  constexpr std::size_t n_ranges = 20;
  constexpr std::size_t stride   = 64UL << 10;
  PatternFile const file{n_ranges * stride};
  for (auto const [num_reactors, expected_entries] :
       {std::pair<std::size_t, std::uint64_t>{1, 1}, std::pair<std::size_t, std::uint64_t>{4, 2}}) {
    AlignedBuffer destination{n_ranges * stride};
    kx::IoContextOptions options;
    options.io_uring.num_reactors = num_reactors;
    kx::IoContext context{options};
    auto const object = context.open(file.path());
    std::vector<kx::ReadSlice> slices;
    for (auto const& r : slice_ranges(n_ranges, stride, true)) {
      slices.push_back(kx::ReadSlice{r, destination.data() + r.offset});
    }
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_TRUE(eventually([&] {
      return kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }) ==
             expected_entries;
    }));
    for (auto const& reactor : kvikio::test::io_uring_of(context).reactors()) {
      EXPECT_LE(reactor->take_gauges().requests_started, 1U);
    }
  }
}

// -------------------------------------------------------------------------------------------------
// Direct I/O alignment from statx(STATX_DIOALIGN)

namespace {

/// The O_DIRECT operations @p reactor submitted for one aligned read of @p object.
std::uint64_t direct_ops_of_one_read(kd::IoUringReactor& reactor,
                                     std::shared_ptr<kd::ObjectImpl const> const& object)
{
  AlignedBuffer buffer{block};
  auto const before = reactor.take_gauges().direct_ops_submitted;
  TestRequest request{object, {{kx::ByteRange{block, block}, buffer.data()}}};
  request.enqueue_on(reactor);
  auto const settled = request.wait();
  bool const ok      = settled.has_value() && settled->ok;
  EXPECT_TRUE(ok);
  if (ok) { EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data(), block, block)); }
  return reactor.take_gauges().direct_ops_submitted - before;
}

}  // namespace

TEST_F(ReactorTest, the_file_alignment_decides_whether_a_read_goes_odirect)
{
  PatternFile const file{4 * block};
  bool const direct_supported = kvikio::test::file_supports_odirect_open(file.path());
  TestReactor reactor{4};
  {
    // Offset 4096 is a multiple of 512: O_DIRECT when the filesystem allows O_DIRECT reopen.
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{512, 512, true});
    EXPECT_EQ(object->alignment().offset_align, 512);
    if (direct_supported) {
      EXPECT_GE(object->direct_io_fd(), 0);
      EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 1);
    } else {
      EXPECT_EQ(object->direct_io_fd(), -1);
      EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 0);
    }
  }
  {
    // Offset 4096 is not a multiple of 8192: the page cache.
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{8192, 8192, true});
    EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 0);
  }
  {
    // Default 4 KiB alignment: O_DIRECT when the filesystem allows O_DIRECT reopen.
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
    EXPECT_EQ(object->alignment().offset_align, 4096);
    if (direct_supported) {
      EXPECT_GE(object->direct_io_fd(), 0);
      EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 1);
    } else {
      EXPECT_EQ(object->direct_io_fd(), -1);
      EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 0);
    }
  }
  {
    // Unsupported direct I/O: no O_DIRECT descriptor at all, reads go through the page cache.
    auto const object =
      kd::LocalFile::open_read_for_testing(file.path(), true, kd::DirectIoAlignment{0, 0, false});
    EXPECT_EQ(object->direct_io_fd(), -1);
    EXPECT_EQ(direct_ops_of_one_read(reactor.get(), object), 0);
  }
}

TEST_F(ReactorTest, direct_io_tail_chunks_preserve_direct_prefix_and_capacity_padded_eof)
{
  constexpr std::size_t tail_bytes = 123;
  constexpr std::size_t total      = 3 * block + tail_bytes;
  PatternFile const file{total};
  auto const object = kd::LocalFile::open_read_for_testing(
    file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
  if (object->direct_io_fd() < 0) GTEST_SKIP() << "O_DIRECT unavailable on test filesystem";

  // 1. Unpadded EOF tail splits off to buffered without demoting the aligned prefix; consecutive
  //    unaligned chunks still coalesce into one buffered op.
  {
    AlignedBuffer buf{4 * block};
    std::array<kx::HostChunk, 4> chunks{
      kx::HostChunk{{0, block}, buf.data(), 0},
      kx::HostChunk{{block, block}, buf.data() + block, 1},
      kx::HostChunk{{2 * block, block}, buf.data() + 2 * block, 2},
      kx::HostChunk{{3 * block, tail_bytes}, buf.data() + 3 * block, 3},
    };
    kx::ReadSlice const slice{{0, total}, nullptr, chunks};
    TestRequest coordinator{object, slice.range, chunks};
    kd::RequestNode node;
    node.init(coordinator, *object, nullptr, &slice, 0, 1, total, 1, kx::IoPriority::HIGH);

    kd::IoUringOp first_op;
    EXPECT_EQ(kd::plan_next_op_into(node, first_op, true, total).bytes, 3 * block);
    EXPECT_TRUE(first_op.use_direct_io);
    EXPECT_EQ(first_op.chunks.count, 3U);

    kd::IoUringOp second_op;
    EXPECT_EQ(kd::plan_next_op_into(node, second_op, true, total).bytes, tail_bytes);
    EXPECT_FALSE(second_op.use_direct_io);
    EXPECT_EQ(second_op.chunks.begin, 3U);
    EXPECT_EQ(second_op.chunks.count, 1U);

    // 2. With aligned `capacity`, all 4 chunks coalesce into one O_DIRECT op.
    for (auto& c : chunks) {
      c.capacity = block;
    }
    node.init(coordinator, *object, nullptr, &slice, 0, 1, total, 1, kx::IoPriority::HIGH);
    kd::IoUringOp padded_op;
    EXPECT_EQ(kd::plan_next_op_into(node, padded_op, true, total).bytes, total);
    EXPECT_TRUE(padded_op.use_direct_io);
    EXPECT_EQ(padded_op.io_range, (kx::ByteRange{0, 4 * block}));
    EXPECT_EQ(padded_op.expected_bytes, total);
    EXPECT_EQ(padded_op.chunks.count, 4U);
  }

  // 3. End-to-end capacity-backed EOF read executes on O_DIRECT across aligned & unaligned caps
  //    without ever writing past declared `capacity`.
  // A 512-aligned cap can allow a positive direct read, yet force a buffered suffix under
  // the 4 KiB test alignment. Make that retry large enough to reach the padding in one read.
  for (std::size_t const cap : std::array<std::size_t, 4>{0, 2 * block, 3000, 2 * block + 512}) {
    SCOPED_TRACE(cap);
    bool const unaligned = cap % block != 0;
    AlignedBuffer buf{5 * block, 0xEE};
    bool direct_readv_ok = false;
    if (!unaligned) {
      std::array<iovec, 4> const probe_iovs{
        iovec{buf.data(), block},
        iovec{buf.data() + block, block},
        iovec{buf.data() + 2 * block, block},
        iovec{buf.data() + 3 * block, block},
      };
      if (cap == 0) {
        direct_readv_ok =
          probe_direct_preadv(object->direct_io_fd(), probe_iovs, 0, static_cast<ssize_t>(total));
      } else {
        direct_readv_ok = probe_direct_preadv(object->direct_io_fd(),
                                              std::span<iovec const>{probe_iovs.data(), 2},
                                              0,
                                              static_cast<ssize_t>(2 * block)) &&
                          probe_direct_preadv(object->direct_io_fd(),
                                              std::span<iovec const>{probe_iovs.data() + 2, 2},
                                              static_cast<off_t>(2 * block),
                                              static_cast<ssize_t>(block + tail_bytes));
      }
      std::memset(buf.data(), 0xEE, buf.size());
    }
    // Keep the original logical EOF in the open object but make its padding readable. Otherwise
    // a buffered retry that forgot to trim the last iovec would still stop at the physical EOF.
    if (unaligned) { ASSERT_EQ(::truncate(file.path().c_str(), static_cast<off_t>(4 * block)), 0); }
    std::array<kx::HostChunk, 4> const chunks{
      kx::HostChunk{{0, block}, buf.data(), 10, block},
      kx::HostChunk{{block, block}, buf.data() + block, 11, block},
      kx::HostChunk{{2 * block, block}, buf.data() + 2 * block, 12, block},
      kx::HostChunk{{3 * block, tail_bytes}, buf.data() + 3 * block, 13, block},
    };
    TestRequest req{object, kx::ByteRange{0, total}, chunks};
    kd::IoUringReactor reactor{kd::ReactorConfig{true, 4, 4, cap}, "eof-direct-tail"};
    reactor.start();
    req.enqueue_on(reactor);
    auto const res = req.wait(std::chrono::seconds{5});
    ASSERT_TRUE(res && res->ok && res->bytes == total);
    reactor.shutdown();
    auto const gauges = reactor.take_gauges();
    EXPECT_EQ(gauges.direct_ops_submitted, 1U);
    if (unaligned) {
      EXPECT_EQ(gauges.direct_fallbacks, 1U);
    } else if (direct_readv_ok) {
      EXPECT_EQ(gauges.direct_fallbacks, 0U);
    }
    EXPECT_TRUE(kvikio::test::holds_pattern(buf.data(), 0, total));
    std::size_t const guard_start = gauges.direct_fallbacks != 0 ? total : 4 * block;
    EXPECT_TRUE(std::all_of(
      buf.data() + guard_start, buf.data() + 5 * block, [](auto b) { return b == 0xEE; }));
  }
}

TEST_F(ReactorTest, the_odirect_descriptor_is_anchored_to_the_opened_file)
{
  // Rename the path and put another file there between the two opens: the O_DIRECT descriptor is
  // reopened from the first one, so it still names the opened file.
  PatternFile const file{block};
  auto const probe = kd::LocalFile::open_read_for_testing(file.path(), true);
  if (!probe->alignment().supported ||
      !kvikio::test::file_supports_odirect_proc_reopen(file.path())) {
    GTEST_SKIP() << "O_DIRECT /proc/self/fd reopen unavailable on test filesystem";
  }
  ASSERT_GE(probe->direct_io_fd(), 0);

  struct SwapState {
    std::filesystem::path path;
    std::filesystem::path old_path;
    bool ok{true};
  } state{file.path(), file.path() + ".old"};
  kvikio::detail::ScopeExit cleanup([&] {
    std::error_code ec;
    std::filesystem::remove(state.old_path, ec);
  });
  auto const object = kd::LocalFile::open_read_for_testing(
    file.path(),
    true,
    std::nullopt,
    [](void* arg) {
      auto* st = static_cast<SwapState*>(arg);
      std::error_code ec;
      std::filesystem::rename(st->path, st->old_path, ec);
      if (ec) {
        st->ok = false;
        return;
      }
      std::ofstream other(st->path, std::ios::binary | std::ios::trunc);
      std::string const payload(2 * block, 'z');
      other.write(payload.data(), static_cast<std::streamsize>(payload.size()));
      other.close();
      if (!other) { st->ok = false; }
    },
    &state);
  ASSERT_TRUE(state.ok);
  auto const& local = static_cast<kd::LocalFile const&>(*object);
  ASSERT_GE(local.direct_io_fd(), 0);
  struct stat buffered_stat{};
  struct stat direct_stat{};
  struct stat path_stat{};
  ASSERT_EQ(::fstat(local.buffered_fd(), &buffered_stat), 0);
  ASSERT_EQ(::fstat(local.direct_io_fd(), &direct_stat), 0);
  ASSERT_EQ(::stat(file.path().c_str(), &path_stat), 0);
  EXPECT_EQ(buffered_stat.st_dev, direct_stat.st_dev);
  EXPECT_EQ(buffered_stat.st_ino, direct_stat.st_ino);
  EXPECT_NE(path_stat.st_ino, buffered_stat.st_ino);
  EXPECT_EQ(path_stat.st_size, static_cast<off_t>(2 * block));
  EXPECT_EQ(object->size(), block);
}

namespace {

// Only set in single-worker tests, before worker creation and until after join. The accepted
// prefix goes to the real kernel; the test controls its CQEs with the pipe writer.
struct DrainFault {
  unsigned accept;
  kd::IoUringReactor* stop_on_submit{nullptr};
  int submits{0};
  int cancels{0};
  std::atomic<unsigned> enters{0};
  std::atomic<bool> recovered{false};
};
DrainFault* drain_fault = nullptr;

extern "C" int __real_io_uring_submit(io_uring*);
extern "C" int __wrap_io_uring_submit(io_uring* ring)
{
  if (!drain_fault) {
    auto* const hook = wrap_hook.load(std::memory_order_acquire);
    if (hook != nullptr) {
      hook->submit_calls.fetch_add(1, std::memory_order_acq_rel);
      if (hook->on_before_submit) { hook->on_before_submit(ring); }
    }
    int const rc = __real_io_uring_submit(ring);
    if (hook != nullptr && rc >= 0 && hook->on_after_submit) { hook->on_after_submit(ring); }
    return rc;
  }
  auto& fault = *drain_fault;
  if (++fault.submits == 1) {
    if (fault.stop_on_submit && fault.accept == 0) fault.stop_on_submit->request_stop();
    return -EINTR;
  }
  if (fault.submits > 2 || fault.accept == 0 || io_uring_sq_ready(ring) < fault.accept) return -EIO;
  auto const tail   = ring->sq.sqe_tail;
  ring->sq.sqe_tail = ring->sq.sqe_head + fault.accept;
  auto const rc     = __real_io_uring_submit(ring);
  ring->sq.sqe_tail = tail;
  if (fault.stop_on_submit) fault.stop_on_submit->request_stop();
  return rc;
}

extern "C" int __real_io_uring_submit_and_wait(io_uring*, unsigned);
extern "C" int __wrap_io_uring_submit_and_wait(io_uring* ring, unsigned count)
{
  // If the whole batch was accepted, fail the next wait rather than the next submit.
  if (drain_fault && drain_fault->submits != 0) return -EIO;
  auto* const hook = wrap_hook.load(std::memory_order_acquire);
  if (hook) { hook->submit_and_wait_calls.fetch_add(1, std::memory_order_acq_rel); }
  if (hook && hook->invalidate_cancel && ring->sq.sqe_head != ring->sq.sqe_tail) {
    auto& sqe = ring->sq.sqes[ring->sq.sqe_head & ring->sq.ring_mask];
    if (sqe.opcode == IORING_OP_ASYNC_CANCEL) { sqe.cancel_flags = ~0U; }
  }
  auto const rc = __real_io_uring_submit_and_wait(ring, count);
  if (hook) { hook->submit_and_wait_returns.fetch_add(1, std::memory_order_acq_rel); }
  return rc;
}

extern "C" int __real_io_uring_register_sync_cancel(io_uring*, io_uring_sync_cancel_reg*);
extern "C" int __wrap_io_uring_register_sync_cancel(io_uring* ring, io_uring_sync_cancel_reg* arg)
{
  if (drain_fault) {
    ++drain_fault->cancels;
    return drain_fault->accept == 1 ? -EOPNOTSUPP : 0;
  }
  if (auto* const hook = wrap_hook.load(std::memory_order_acquire); hook && hook->on_sync_cancel) {
    return hook->on_sync_cancel();
  }
  return __real_io_uring_register_sync_cancel(ring, arg);
}

extern "C" int __real_io_uring_get_events(io_uring*);
extern "C" int __wrap_io_uring_get_events(io_uring* ring)
{
  if (drain_fault && drain_fault->cancels != 0 && !drain_fault->recovered.load()) {
    return ++drain_fault->enters == 1 ? -EAGAIN : -EBADF;
  }
  auto* const hook = wrap_hook.load(std::memory_order_acquire);
  if (hook && hook->on_get_events) {
    if (int const rc = hook->on_get_events(ring); rc != 0) { return rc; }
  }
  int const rc = __real_io_uring_get_events(ring);
  if (hook && hook->on_get_events) {
    hook->empty_after_get_events = rc >= 0 && io_uring_cq_ready(ring) == 0;
  }
  return rc;
}

}  // namespace

TEST_F(ReactorTest, disarm_reports_failed_cancel_without_waiting_for_a_wakeup)
{
  if (!kvikio::test::in_child_process()) {
    ASSERT_EQ(kvikio::test::run_current_test_in_child({}, std::chrono::seconds{10}), 0);
    return;
  }
  kd::FileDescriptor wake_fd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
  ASSERT_GE(wake_fd.get(), 0);
  kd::IoUringRing ring{8};
  bool armed = false;
  ASSERT_EQ(ring.wait_cqe_timeout(wake_fd.get(), 1, armed, std::chrono::milliseconds{1}), 0);
  ASSERT_TRUE(armed);
  ReactorWrapHook hook;
  hook.invalidate_cancel = true;
  wrap_hook.store(&hook);
  EXPECT_EQ(ring.disarm_wake_poll(1, 2, armed), EINVAL);
  wrap_hook.store(nullptr);
  EXPECT_TRUE(armed);
  hook.invalidate_cancel = false;
  unsigned enters        = 0;
  hook.on_get_events     = [&](io_uring*) {
    ++enters;
    return 0;
  };
  bool const needs_taskwork = ring.has_pending_taskwork();
  wrap_hook.store(&hook);
  EXPECT_EQ(ring.disarm_wake_poll(1, 2, armed), 0);
  wrap_hook.store(nullptr);
  if (!needs_taskwork) { EXPECT_EQ(enters, 0U); }
  EXPECT_FALSE(armed);
  EXPECT_EQ(ring.cq_ready(), 0U);
}

TEST_F(ReactorTest, fatal_drain_keeps_buffers_and_close_pending_until_accepted_reads_complete)
{
  if (!kvikio::test::in_child_process()) {
    ASSERT_EQ(kvikio::test::run_current_test_in_child({}, std::chrono::seconds{15}), 0);
    return;
  }

  for (unsigned const accepted : {0u, 1u, 2u}) {
    SCOPED_TRACE(accepted);
    DrainFault fault{accepted};
    drain_fault = &fault;
    kvikio::detail::ScopeExit reset([] { drain_fault = nullptr; });
    PipeReads reads{1, 2, 1};
    auto& request = reads.requests.front();
    std::optional<kvikio::test::Started<kx::DoneSender>> close;
    kx::IoContextOptions options;
    options.io_uring.num_reactors = 1;
    kx::IoContext context{options};
    EXPECT_EQ(fault.enters.load(), 0u);
    auto& reactor = *kvikio::test::io_uring_of(context).reactors().front();
    auto writer   = reads.enqueue_on(reactor);
    kvikio::detail::ScopeExit recover([&] { fault.recovered = true; });
    ASSERT_TRUE(eventually([&] { return !reactor.is_accepting(); }));
    close.emplace(context.close());
    if (accepted != 0) {
      ASSERT_TRUE(eventually([&] { return fault.enters >= 3 || close->done(); }));
      ASSERT_FALSE(close->done());
      ASSERT_EQ(request.tasks_remaining(), 2);
      EXPECT_TRUE(reads.destination.all(0xEE));
      ASSERT_EQ(::write(writer.get(), "xx", 2), 2);
    }
    fault.recovered = true;
    writer          = kd::FileDescriptor{};
    ASSERT_TRUE(close->wait(std::chrono::seconds{2}).succeeded());
    auto const result = request.wait(std::chrono::seconds{0});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->code, std::errc::io_error);
    EXPECT_EQ(request.tasks_remaining(), 0);
    EXPECT_EQ(reactor.queued_bytes(), 0);
    EXPECT_EQ(fault.cancels, accepted == 0 ? 0 : 1);
    EXPECT_EQ(fault.submits, accepted == 1 ? 3 : 2);
    for (unsigned i = 0; i < 2; ++i) {
      EXPECT_EQ(reads.destination.data()[i], i < accepted ? 'x' : 0xEE);
    }
  }
}

TEST_F(ReactorTest, shutdown_settles_a_large_active_request_with_an_uncapped_pass)
{
  // 65536 x 4 KiB slices (256 MiB, cycling over a 4 MiB file) take far longer to expand than it
  // takes to shut down, exercising real concurrent shutdown without fault wrapping.
  constexpr std::size_t file_bytes = 4UL << 20;
  constexpr std::size_t n_slices   = 65536;
  PatternFile const file{file_bytes};
  AlignedBuffer destination{n_slices * block};
  std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
  targets.reserve(n_slices);
  for (std::size_t i = 0; i < n_slices; ++i) {
    targets.emplace_back(kx::ByteRange{(i % (file_bytes / block)) * block, block},
                         destination.data() + i * block);
  }
  TestRequest request{open(file), targets};
  TestReactor reactor{/*slices_per_pass=*/0};
  request.enqueue_on(reactor.get());
  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
  reactor.get().shutdown();
  auto const result = request.wait(std::chrono::seconds{0});
  ASSERT_TRUE(result);
  EXPECT_TRUE(result->ok || result->stopped);
  EXPECT_EQ(reactor.get().queued_bytes(), 0);
}

TEST_F(ReactorTest, shutdown_during_an_uncapped_pass_submits_only_the_accepted_prefix)
{
  // One more slice than slots leaves both prepared SQEs and unexpanded work at shutdown.
  constexpr auto count = kd::max_slices_per_pass + 1;
  PatternFile const file{count * block};
  for (unsigned const accepted : {0u, 1u}) {
    SCOPED_TRACE(accepted);
    AlignedBuffer destination{count * block};
    TestRequest request{open(file), slice_ranges(count, block, false), destination.data()};
    DrainFault fault{accepted};
    drain_fault = &fault;
    kvikio::detail::ScopeExit reset([] { drain_fault = nullptr; });
    kd::IoUringReactor reactor{kd::ReactorConfig{false, 0}};
    fault.stop_on_submit = &reactor;
    reactor.start();
    EXPECT_EQ(fault.enters.load(), 0u);
    request.enqueue_on(reactor);
    ASSERT_TRUE(eventually([&] { return !reactor.is_accepting(); }));
    reactor.shutdown();

    auto const result = request.wait(std::chrono::seconds{0});
    ASSERT_TRUE(result && result->stopped);
    EXPECT_EQ(fault.submits, accepted == 0 ? 1 : 2);
    EXPECT_EQ(reactor.queued_bytes(), 0);
    auto const bytes = accepted * block;
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, bytes);
    EXPECT_TRUE(kvikio::test::holds_pattern(destination.data(), 0, bytes));
    EXPECT_TRUE(std::all_of(destination.data() + bytes,
                            destination.data() + destination.size(),
                            [](auto byte) { return byte == 0xEE; }));
  }
}

TEST_F(ReactorTest, close_from_stopped_completion_does_not_start_the_next_read)
{
  PatternFile const file{block};
  AlignedBuffer buffer{block};
  AlignedBuffer unused{block};
  AlignedBuffer plug_dst{block};
  WorkerPlug plug;
  TestRequest plugged{open(file),
                      std::vector<kx::ByteRange>{{0, block}},
                      plug_dst.data(),
                      kx::IoPriority::HIGH,
                      &plug};
  std::optional<kvikio::test::Started<kx::DoneSender>> close;
  kx::IoContextOptions options;
  options.io_uring.num_reactors = 1;
  kx::IoContext context{options};
  auto const object = context.open(file.path());
  auto& reactor     = *kvikio::test::io_uring_of(context).reactors().front();
  kvikio::detail::ScopeExit release([&] { plug.release(); });
  plugged.enqueue_on(reactor);
  ASSERT_TRUE(plug.wait_held(1));

  // Stop only after enqueue: a pre-stopped sender would complete inline on the caller.
  stdexec::inplace_stop_source stop;
  auto canceled = kvikio::test::start_with_stop(
    stdexec::upon_stopped(context.read(object, {{0, block}, unused.data()}),
                          [&] {
                            close.emplace(context.close());
                            return std::size_t{0};
                          }),
    stop.get_token());
  auto later = kvikio::test::start(context.read(object, {{0, block}, buffer.data()}));
  stop.request_stop();
  plug.release();

  ASSERT_TRUE(canceled.wait().succeeded());
  ASSERT_TRUE(close && close->wait().succeeded());
  EXPECT_TRUE(later.wait().stopped());
  EXPECT_TRUE(buffer.all(0xEE));
  EXPECT_EQ(reactor.take_gauges().bytes_submitted, block);
}

TEST_F(ReactorTest, close_from_a_short_read_keeps_the_ready_prefix_without_resuming)
{
  PatternFile const file{2 * block};
  AlignedBuffer first{block};
  AlignedBuffer second{block};
  std::array const chunks{kx::HostChunk{{0, block}, first.data()},
                          kx::HostChunk{{block, block}, second.data()}};
  std::array const slices{kx::ReadSlice{{0, 2 * block}, nullptr, chunks}};
  struct State {
    kx::IoContext* context{nullptr};
    std::optional<kvikio::test::Started<kx::DoneSender>> close{};
    std::size_t ready{0};
  } state;
  kx::IoContextOptions options;
  options.io_uring.num_reactors  = 1;
  options.io_uring.use_direct_io = false;
  kx::IoContext context{options};
  state.context     = &context;
  auto const object = context.open(file.path());
  ASSERT_EQ(::truncate(file.path().c_str(), block), 0);
  kx::ReadyChunkCallback callback{[](std::span<kx::ReadyChunk const> ready, void* arg) noexcept {
                                    auto& state = *static_cast<State*>(arg);
                                    state.ready += ready.size();
                                    if (!state.close) state.close.emplace(state.context->close());
                                  },
                                  &state};

  // The first CQE is positive. Only an unwanted second read could observe EOF and report EIO.
  auto const result = kvikio::test::wait_for(context.batch_read(object, slices, {}, callback));
  ASSERT_TRUE(result.stopped()) << result.what();
  ASSERT_TRUE(state.close && state.close->wait().succeeded());
  EXPECT_EQ(state.ready, 1);
  EXPECT_TRUE(kvikio::test::holds_pattern(first.data(), 0, block));
  EXPECT_TRUE(second.all(0xEE));
}

TEST_F(ReactorTest, concurrent_lock_free_enqueue_and_request_stop_settles_every_request)
{
  constexpr std::size_t num_rounds  = 24;
  constexpr std::size_t num_threads = 4;
  constexpr std::size_t per_thread  = 16;
  constexpr std::size_t slice_bytes = block;
  PatternFile const file{slice_bytes};
  auto const object = open(file);
  AlignedBuffer buffer{num_threads * per_thread * slice_bytes};

  for (std::size_t round = 0; round < num_rounds; ++round) {
    kd::IoUringReactor reactor{kd::ReactorConfig{}, "lockfree-stress"};
    reactor.start();

    std::vector<std::unique_ptr<TestRequest>> requests;
    requests.reserve(num_threads * per_thread);
    for (std::size_t i = 0; i < num_threads * per_thread; ++i) {
      auto const priority = (i % 2 == 0) ? kx::IoPriority::HIGH : kx::IoPriority::LOW;
      requests.push_back(
        std::make_unique<TestRequest>(object,
                                      std::vector<std::pair<kx::ByteRange, std::uint8_t*>>{
                                        {{0, slice_bytes}, buffer.data() + i * slice_bytes}},
                                      priority));
    }

    std::atomic<bool> go{false};
    std::vector<std::thread> producers;
    producers.reserve(num_threads);
    for (std::size_t thread_idx = 0; thread_idx < num_threads; ++thread_idx) {
      producers.emplace_back([&, thread_idx] {
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        for (std::size_t item_idx = 0; item_idx < per_thread; ++item_idx) {
          requests[thread_idx * per_thread + item_idx]->enqueue_on(reactor);
        }
      });
    }

    go.store(true, std::memory_order_release);
    if ((round % 2) == 1) { std::this_thread::yield(); }
    reactor.request_stop();

    // Join all producers before shutdown/destruction per the lock-free enqueue lifetime contract.
    for (auto& producer : producers) {
      producer.join();
    }
    reactor.shutdown();

    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto const settled = requests[i]->wait(std::chrono::seconds{0});
      ASSERT_TRUE(settled.has_value()) << "round " << round << " request " << i;
      EXPECT_TRUE(settled->ok || settled->stopped);
      if (settled->ok) {
        EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data() + i * slice_bytes, 0, slice_bytes));
      }
    }
    EXPECT_EQ(reactor.queued_bytes(), 0);
    EXPECT_EQ(reactor.take_gauges().queued_requests, 0);
  }
}

TEST_F(ReactorTest, closed_drain_cancels_stranded_requests_in_fifo_order)
{
  constexpr std::size_t num_stranded = 12;
  PatternFile const file{block};
  auto const object = open(file);
  AlignedBuffer plug_dst{block};
  AlignedBuffer dst{num_stranded * block};

  std::mutex order_mutex;
  std::vector<std::size_t> cancel_order;
  WorkerPlug plug;
  TestRequest plugged{
    object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
  std::vector<std::unique_ptr<TestRequest>> stranded;
  stranded.reserve(num_stranded);
  for (std::size_t i = 0; i < num_stranded; ++i) {
    stranded.push_back(std::make_unique<TestRequest>(
      object,
      std::vector<std::pair<kx::ByteRange, std::uint8_t*>>{{{0, block}, dst.data() + i * block}},
      (i % 2 == 0) ? kx::IoPriority::HIGH : kx::IoPriority::LOW));
    stranded.back()->on_settled([&, i](Settled const& settled) {
      if (settled.stopped) {
        std::lock_guard lock(order_mutex);
        cancel_order.push_back(i);
      }
    });
  }

  kd::IoUringReactor reactor{kd::ReactorConfig{}, "closed-drain"};
  kvikio::detail::ScopeExit release([&] { plug.release(); });
  reactor.start();
  plugged.enqueue_on(reactor);
  ASSERT_TRUE(plug.wait_held(1));

  // Worker is parked inside the observer, so all enqueued nodes remain in `_incoming`.
  for (auto& req : stranded) {
    req->enqueue_on(reactor);
  }
  EXPECT_EQ(reactor.take_gauges().queued_requests, num_stranded);

  // request_stop() intercepts the stranded chain into `_closed_drain` without blocking or running
  // completion callbacks on the calling thread.
  reactor.request_stop();
  {
    std::lock_guard lock(order_mutex);
    EXPECT_TRUE(cancel_order.empty());
  }
  plug.release();
  reactor.shutdown();

  ASSERT_EQ(cancel_order.size(), num_stranded);
  for (std::size_t i = 0; i < num_stranded; ++i) {
    EXPECT_EQ(cancel_order[i], i);
    auto const settled = stranded[i]->wait(std::chrono::seconds{0});
    ASSERT_TRUE(settled.has_value());
    EXPECT_TRUE(settled->stopped);
  }
  EXPECT_EQ(reactor.queued_bytes(), 0);
  EXPECT_EQ(reactor.take_gauges().queued_requests, 0);
}

TEST_F(ReactorTest, ring_setup_failure_and_one_shot_lifecycle)
{
  // One-shot lifecycle: idempotent start while running, throws after shutdown.
  {
    kd::IoUringReactor reactor{kd::ReactorConfig{}, "one-shot"};
    reactor.start();
    reactor.start();
    reactor.shutdown();
    EXPECT_THROW(reactor.start(), std::logic_error);
  }

  // Ring setup failure keeps admission closed, propagates errno/hint, and rejects late enqueues.
  PatternFile const file{block};
  auto const object = open(file);
  AlignedBuffer buffer{block};
  kvikio::detail::ScopeExit reset([] { kd::set_ring_setup_failure_for_testing(0); });
  kd::set_ring_setup_failure_for_testing(ENOMEM);

  kd::IoUringReactor reactor{kd::ReactorConfig{}, "ring-fail"};
  EXPECT_FALSE(reactor.is_accepting());
  EXPECT_TRUE(
    kvikio::test::throws_system_error([&] { reactor.start(); }, std::errc::not_enough_memory));
  EXPECT_FALSE(reactor.is_accepting());

  TestRequest late{object, std::vector<kx::ByteRange>{{0, block}}, buffer.data()};
  late.enqueue_on(reactor);
  auto const settled = late.wait(std::chrono::seconds{0});
  ASSERT_TRUE(settled && settled->code == std::errc::not_enough_memory);
  EXPECT_EQ(reactor.queued_bytes(), 0);

  try {
    kx::IoContext context;
    ADD_FAILURE() << "the context was constructed";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), std::errc::not_enough_memory);
    EXPECT_NE(std::string{e.what()}.find("RLIMIT_MEMLOCK"), std::string::npos);
  }
}

TEST_F(ReactorTest, large_scatter_slice_respects_slices_per_pass_and_multi_high_fills_slots)
{
  // 1. One scatter slice split into >= 6 physical readv ops obeys slices_per_pass = 1.
  {
    constexpr std::size_t chunk_bytes = std::size_t{4} << 20;
    constexpr std::size_t n_chunks    = 24;
    constexpr std::size_t total       = n_chunks * chunk_bytes;
    PatternFile const file{total};
    AlignedBuffer dst{total};
    std::vector<kx::HostChunk> chunks;
    chunks.reserve(n_chunks);
    for (std::size_t i = 0; i < n_chunks; ++i) {
      chunks.push_back({{i * chunk_bytes, chunk_bytes}, dst.data() + i * chunk_bytes, i});
    }
    TestRequest req{open(file), kx::ByteRange{0, total}, chunks, kx::IoPriority::LOW};
    TestReactor reactor{1};
    req.enqueue_on(reactor.get());
    auto const res = req.wait();
    ASSERT_TRUE(res && res->ok && res->bytes == total);
    EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 2);
  }

  // 2. Multiple queued HIGH requests each expand a pass to fill free slots.
  {
    constexpr std::size_t n_req  = 8;
    constexpr std::size_t stride = 64UL << 10;
    PatternFile const file{8 * stride};
    auto const object = open(file);
    auto const ranges = slice_ranges(8, stride, false);
    AlignedBuffer plug_dst{block};
    AlignedBuffer dsts{n_req * 8 * stride};
    WorkerPlug plug;
    TestRequest plugged{
      object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
    std::deque<TestRequest> reqs;
    for (std::size_t i = 0; i < n_req; ++i) {
      reqs.emplace_back(object, ranges, dsts.data() + i * 8 * stride);
    }
    TestReactor reactor{4};
    kvikio::detail::ScopeExit release([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    for (auto& r : reqs) {
      r.enqueue_on(reactor.get());
    }
    plug.release();
    for (auto& r : reqs) {
      auto const res = r.wait();
      ASSERT_TRUE(res && res->ok);
    }
    EXPECT_GE(reactor.get().take_gauges().max_inflight_ops, 16);
  }
}

TEST_F(ReactorTest, new_request_wakes_worker_immediately_while_slow_io_is_inflight)
{
  // Hold `_inflight == 1` with a blocked pipe read and verify sequential new HIGH reads each wake
  // the sleeping worker via eventfd while the slow pipe remains in flight.
  ReactorWrapHook hook;
  wrap_hook.store(&hook, std::memory_order_release);
  kvikio::detail::ScopeExit reset_hook([] { wrap_hook.store(nullptr, std::memory_order_release); });

  PipeReads slow_pipe{1, 1};
  PatternFile const fast_file{block};
  auto const fast_obj = open(fast_file);
  AlignedBuffer fast_dst{block};
  std::optional<TestRequest> fast_req;

  TestReactor reactor{/*slices_per_pass=*/4};
  auto write_end = slow_pipe.enqueue_on(reactor.get());
  ASSERT_TRUE(waiting_with_depth(reactor.get(), 1));

  // Flush any stale startup eventfd count before measuring per-round wakeups.
  for (int i = 0; i < 2; ++i) {
    auto const [before_calls, before_returns] = wait_in_submit_and_wait(reactor.get(), hook);
    reactor.get().wake();
    ASSERT_TRUE(eventually([&] {
      auto const calls   = hook.submit_and_wait_calls.load(std::memory_order_acquire);
      auto const returns = hook.submit_and_wait_returns.load(std::memory_order_acquire);
      return reactor.get().take_gauges().sleeping && calls > before_calls &&
             returns > before_returns && calls > returns;
    }));
  }
  for (int round = 0; round < 5; ++round) {
    auto const [before_calls, before_returns] = wait_in_submit_and_wait(reactor.get(), hook);
    fast_req.emplace(fast_obj, std::vector<kx::ByteRange>{{0, block}}, fast_dst.data());
    fast_req->enqueue_on(reactor.get());
    auto const res = fast_req->wait(std::chrono::seconds{5});
    ASSERT_TRUE(res && res->ok);
    EXPECT_TRUE(kvikio::test::holds_pattern(fast_dst.data(), 0, block));
    EXPECT_EQ(slow_pipe.requests.front().tasks_remaining(), 1U);
    ASSERT_TRUE(eventually([&] {
      auto const calls   = hook.submit_and_wait_calls.load(std::memory_order_acquire);
      auto const returns = hook.submit_and_wait_returns.load(std::memory_order_acquire);
      return reactor.get().take_gauges().sleeping && calls > before_calls &&
             returns > before_returns && calls > returns;
    }));
  }

  // Unblock the slow pipe read cleanly by closing the write end (EOF -> EIO).
  write_end      = kd::FileDescriptor{};
  auto const res = slow_pipe.requests.front().wait(std::chrono::seconds{5});
  ASSERT_TRUE(res.has_value());
  EXPECT_EQ(res->code, std::errc::io_error);
}

TEST_F(ReactorTest, saturated_reactor_serves_queued_work_and_cancels_stopped_requests)
{
  // Fill all 64 slots (`wake_sleeping_full`), then verify:
  // 1) pre-stopped & queued stopped requests settle promptly while saturated;
  // 2) 64-round zero-sleep enqueue vs stop+wake Dekker race never loses a cancellation;
  // 3) queued valid request executes immediately when a pipe read frees a slot.
  constexpr std::size_t num_slots = kd::max_slices_per_pass;
  PipeReads saturating{1, num_slots};
  PatternFile const fast_file{block};
  auto const fast_obj = open(fast_file);
  AlignedBuffer dst{block};
  AlignedBuffer valid_dst{block};
  TestRequest pre_stopped{fast_obj, std::vector<kx::ByteRange>{{0, block}}, dst.data()};
  TestRequest stopped_req{fast_obj, std::vector<kx::ByteRange>{{0, block}}, dst.data()};
  TestRequest valid_req{fast_obj, std::vector<kx::ByteRange>{{0, block}}, valid_dst.data()};
  std::optional<TestRequest> raced;

  TestReactor reactor{/*slices_per_pass=*/0};
  auto write_end = saturating.enqueue_on(reactor.get());
  ASSERT_TRUE(waiting_with_depth(reactor.get(), num_slots));

  pre_stopped.stop();
  pre_stopped.enqueue_on(reactor.get());
  auto const pre_res = pre_stopped.wait(std::chrono::seconds{5});
  ASSERT_TRUE(pre_res && pre_res->stopped);

  stopped_req.enqueue_on(reactor.get());
  valid_req.enqueue_on(reactor.get());
  stopped_req.stop();
  auto const stopped_res = stopped_req.wait(std::chrono::seconds{5});
  ASSERT_TRUE(stopped_res && stopped_res->stopped);

  for (int round = 0; round < 64; ++round) {
    raced.emplace(fast_obj, std::vector<kx::ByteRange>{{0, block}}, dst.data());
    std::atomic<bool> go{false};
    std::thread stopper([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      raced->stop();
    });
    go.store(true, std::memory_order_release);
    raced->enqueue_on(reactor.get());
    stopper.join();
    auto const res = raced->wait(std::chrono::seconds{5});
    ASSERT_TRUE(res && res->stopped) << "lost cancellation on round " << round;
  }

  write_end            = kd::FileDescriptor{};
  auto const valid_res = valid_req.wait(std::chrono::seconds{5});
  ASSERT_TRUE(valid_res && valid_res->ok);
  EXPECT_TRUE(kvikio::test::holds_pattern(valid_dst.data(), 0, block));
  auto const sat_res = saturating.requests.front().wait(std::chrono::seconds{5});
  ASSERT_TRUE(sat_res && sat_res->code == std::errc::io_error);
}

TEST_F(ReactorTest, unchanged_stop_epoch_skips_rescanning_queued_work)
{
  // PA-10: `cancel_stopped_work()` skips sweeping `_local_high`/`_local_low` when `_stop_epoch`
  // matches `_scanned_stop_epoch`, and immediately sweeps once `_stop_epoch` advances.
  constexpr std::size_t num_slots = kd::max_slices_per_pass;
  ReactorWrapHook hook;
  wrap_hook.store(&hook, std::memory_order_release);
  kvikio::detail::ScopeExit reset_hook([] { wrap_hook.store(nullptr, std::memory_order_release); });

  PipeReads sat{num_slots, 1, 32};
  PipeReads blocker{2, 1, 64};
  PatternFile const file{block};
  AlignedBuffer silent_dst{block};
  TestRequest silent{open(file), std::vector<kx::ByteRange>{{0, block}}, silent_dst.data()};
  silent.set_wake_on_stop(false);

  TestReactor reactor{/*slices_per_pass=*/1};
  auto sat_w = sat.enqueue_on(reactor.get());
  ASSERT_TRUE(waiting_with_depth(reactor.get(), num_slots));

  auto blocker_w = blocker.enqueue_on(reactor.get());
  silent.enqueue_on(reactor.get());
  // A single real stop epoch, then two slot releases. The first blocker submission proves the
  // worker already drained the whole queue and scanned this epoch before we stop silently.
  auto const before_bytes = reactor.get().take_gauges().bytes_submitted;
  std::vector<std::uint8_t> const one_sat(32, 0x19);
  reactor.get().wake();
  ASSERT_TRUE(write_all_nonblocking(sat_w.get(), one_sat));
  ASSERT_EQ(wait_bytes_delta(reactor.get(), before_bytes), 64U);
  wait_in_submit_and_wait(reactor.get(), hook);

  silent.stop();
  ASSERT_TRUE(write_all_nonblocking(sat_w.get(), one_sat));
  ASSERT_EQ(wait_bytes_delta(reactor.get(), before_bytes + 64U), 64U);
  wait_in_submit_and_wait(reactor.get(), hook);
  EXPECT_EQ(silent.tasks_remaining(), 1U);
  EXPECT_FALSE(silent.wait(std::chrono::seconds{0}).has_value());

  // Advancing `_stop_epoch` via `wake()` triggers the sweep and settles `silent` as stopped.
  reactor.get().wake();
  auto const silent_res = silent.wait(std::chrono::seconds{5});
  ASSERT_TRUE(silent_res && silent_res->stopped);
  sat_w     = {};
  blocker_w = {};
}

TEST_F(ReactorTest, split_read_error_wakes_a_saturated_peer_before_unrelated_io_finishes)
{
  constexpr auto slots = kd::max_slices_per_pass;
  PatternFile const file{2 * block};
  AlignedBuffer destination{2 * block};
  std::array<kx::ReadSlice, 2> slices{kx::ReadSlice{{block, block}, destination.data()},
                                      kx::ReadSlice{{0, block}, destination.data() + block}};
  WorkerPlug plug;
  AlignedBuffer plug_dst{block};
  TestRequest plugged{open(file),
                      std::vector<kx::ByteRange>{{0, block}},
                      plug_dst.data(),
                      kx::IoPriority::HIGH,
                      &plug};
  PipeReads busy{1, slots};
  std::optional<kvikio::test::Started<kx::BytesSender>> batch;

  kx::IoContextOptions options;
  options.io_uring.num_reactors    = 2;
  options.io_uring.slices_per_pass = 0;
  options.io_uring.use_direct_io   = false;
  kx::IoContext context{options};
  auto const object   = context.open(file.path());
  auto const reactors = kvikio::test::io_uring_of(context).reactors();
  auto& first         = *reactors[0];
  auto& peer          = *reactors[1];
  kvikio::detail::ScopeExit release([&] { plug.release(); });
  plugged.enqueue_on(first);
  ASSERT_TRUE(plug.wait_held(1));
  auto writer = busy.enqueue_on(peer);
  ASSERT_TRUE(waiting_with_depth(peer, slots));

  // Only the first half hits EOF. Hold its worker until the other half is definitely queued.
  ASSERT_EQ(::truncate(file.path().c_str(), block), 0);
  batch.emplace(context.batch_read(object, slices));
  ASSERT_EQ(first.queued_bytes(), block);
  ASSERT_EQ(peer.queued_bytes(), block);
  plug.release();

  auto const result = batch->take(std::chrono::seconds{5});
  ASSERT_TRUE(result.ready()) << "split read stalled with " << peer.queued_bytes() << " B queued";
  ASSERT_EQ(result.error_code(), std::errc::io_error);
  EXPECT_EQ(peer.queued_bytes(), 0);
  EXPECT_EQ(busy.requests.front().tasks_remaining(), slots);
  EXPECT_TRUE(destination.all(0xEE));

  writer = kd::FileDescriptor{};
  ASSERT_TRUE(busy.requests.front().wait(std::chrono::seconds{5}));
  ASSERT_TRUE(first.is_accepting() && peer.is_accepting());
  slices[0].range.offset = 0;
  ASSERT_TRUE(kvikio::test::wait_for(context.batch_read(object, slices)).succeeded());
  EXPECT_TRUE(kvikio::test::holds_pattern(destination.data(), 0, block));
  EXPECT_TRUE(kvikio::test::holds_pattern(destination.data() + block, 0, block));
}

TEST_F(ReactorTest, on_worker_thread_is_safe_during_concurrent_start_and_shutdown)
{
  struct ExitCheckListener final : kd::WorkerExitListener {
    kd::IoUringReactor* reactor{nullptr};
    std::atomic<bool> saw_on_worker{false};
    void worker_exited() noexcept override
    {
      saw_on_worker.store(reactor->on_worker_thread(), std::memory_order_release);
    }
  };

  for (int round = 0; round < 8; ++round) {
    ExitCheckListener listener;
    kd::IoUringReactor reactor{kd::ReactorConfig{}, "worker-id-race", &listener};
    listener.reactor = &reactor;

    std::atomic<bool> stop_polling{false};
    std::atomic<bool> poller_saw_true{false};
    std::thread poller([&] {
      while (!stop_polling.load(std::memory_order_acquire)) {
        if (reactor.on_worker_thread()) { poller_saw_true.store(true, std::memory_order_relaxed); }
      }
    });
    kvikio::detail::ScopeExit stop_poller([&] {
      stop_polling.store(true, std::memory_order_release);
      if (poller.joinable()) poller.join();
    });

    reactor.start();
    EXPECT_FALSE(reactor.on_worker_thread());
    reactor.shutdown();
    stop_polling.store(true, std::memory_order_release);
    poller.join();

    EXPECT_FALSE(poller_saw_true.load());
    EXPECT_TRUE(listener.saw_on_worker.load(std::memory_order_acquire));
    EXPECT_FALSE(reactor.on_worker_thread());
  }
}

TEST_F(ReactorTest, concurrent_start_callers_all_wait_for_worker_join_on_ring_init_failure)
{
  struct FailureGuard {
    explicit FailureGuard(int errc) noexcept { kd::set_ring_setup_failure_for_testing(errc); }
    ~FailureGuard() noexcept { kd::set_ring_setup_failure_for_testing(0); }
  } const guard{ENOMEM};

  struct DelayedExitListener final : kd::WorkerExitListener {
    std::atomic<bool> exited{false};
    void worker_exited() noexcept override
    {
      // Widen the race window after `ready.set_exception()` so non-launching callers would observe
      // `exited == false` unless every concurrent `start()` joins `_worker` before rethrowing.
      std::this_thread::sleep_for(std::chrono::milliseconds{10});
      exited.store(true, std::memory_order_release);
    }
  };

  constexpr int num_threads = 6;
  for (int round = 0; round < 6; ++round) {
    DelayedExitListener listener;
    kd::IoUringReactor reactor{kd::ReactorConfig{}, "conc-start-fail", &listener};
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> saw_unjoined{0};
    std::atomic<int> saw_wrong_error{0};
    std::atomic<int> saw_enomem{0};
    std::atomic<int> saw_late_logic_error{0};
    std::vector<std::thread> threads;
    threads.reserve(num_threads);
    for (int i = 0; i < num_threads; ++i) {
      threads.emplace_back([&] {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        try {
          reactor.start();
          saw_wrong_error.fetch_add(1, std::memory_order_relaxed);
        } catch (std::system_error const& e) {
          if (e.code() != std::errc::not_enough_memory) {
            saw_wrong_error.fetch_add(1, std::memory_order_relaxed);
          } else {
            saw_enomem.fetch_add(1, std::memory_order_relaxed);
          }
          if (!listener.exited.load(std::memory_order_acquire)) {
            saw_unjoined.fetch_add(1, std::memory_order_relaxed);
          }
        } catch (std::logic_error const&) {
          saw_late_logic_error.fetch_add(1, std::memory_order_relaxed);
          if (!listener.exited.load(std::memory_order_acquire)) {
            saw_unjoined.fetch_add(1, std::memory_order_relaxed);
          }
        } catch (...) {
          saw_wrong_error.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    while (ready.load(std::memory_order_acquire) < num_threads) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& t : threads) {
      t.join();
    }
    EXPECT_EQ(saw_unjoined.load(), 0) << "round " << round;
    EXPECT_EQ(saw_wrong_error.load(), 0) << "round " << round;
    EXPECT_GE(saw_enomem.load(), 1) << "round " << round;
    EXPECT_EQ(saw_enomem.load() + saw_late_logic_error.load(), num_threads) << "round " << round;
    EXPECT_THROW(reactor.start(), std::logic_error);
  }
}

TEST_F(ReactorTest, grant_low_does_not_strand_high_work_when_low_already_ran_in_pass)
{
  // Reproduces the `grant_low` early-break regression deterministically with blocked pipe reads
  // so no CQE arrives before we inspect the first pass's submitted depth.
  // With `slices_per_pass = 4`, `low_service_interval = 4`, 12 single-slice HIGH requests and 1
  // 8-slice LOW request: after H1..H4 (4), L1 (4 -> moved to deferred_low), and H5..H8 (4),
  // `grant_low` fires while `_local_low` is empty; H9..H12 must still expand in the same pass
  // (reaching 16 in-flight ops instead of stopping at 12).
  constexpr std::size_t n_high       = 12;
  constexpr std::size_t n_low_slices = 8;
  PatternFile const plug_file{block};
  auto const plug_obj = open(plug_file);
  AlignedBuffer plug_dst{block};
  WorkerPlug plug;
  TestRequest plugged{
    plug_obj, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};

  PipeReads highs{n_high, 1};
  PipeReads low{1, n_low_slices, block, kx::IoPriority::LOW};

  TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
  kvikio::detail::ScopeExit release([&] { plug.release(); });
  plugged.enqueue_on(reactor.get());
  ASSERT_TRUE(plug.wait_held(1));
  auto high_writer = highs.enqueue_on(reactor.get());
  auto low_writer  = low.enqueue_on(reactor.get());
  plug.release();

  ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().max_inflight_ops >= n_high + 4; },
                         std::chrono::seconds{5}));

  high_writer = kd::FileDescriptor{};
  low_writer  = kd::FileDescriptor{};
  for (auto& high : highs.requests) {
    auto const res = high.wait(std::chrono::seconds{5});
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->code, std::errc::io_error);
  }
  auto const low_res = low.requests.front().wait(std::chrono::seconds{5});
  ASSERT_TRUE(low_res.has_value());
  EXPECT_EQ(low_res->code, std::errc::io_error);
}

TEST_F(ReactorTest, saturated_single_slot_release_preserves_full_low_service_quantum)
{
  // Fill all 64 slots with blocked pipe reads (`pipe_a`). Then enqueue 8 single-slice HIGH
  // requests (on `pipe_h`) and 1 6-slice LOW request (on `pipe_l`). Releasing 1 slot at a time:
  // slots 1..4 serve H1..H4 (`_high_turns_over_low == 4`); slots 5..8 must ALL go to L1 under
  // its persistent `low_service_quantum == 4` rather than reverting to H5 after 1 op.
  constexpr std::size_t num_slots    = kd::max_slices_per_pass;
  constexpr std::size_t quantum      = 4;
  constexpr std::size_t n_high       = 8;
  constexpr std::size_t n_low_slices = 6;
  constexpr std::size_t msg_bytes    = 64;

  struct CountingObserver final : kd::SliceObserver {
    std::atomic<std::size_t> completed{0};
    void on_slice_progress(std::size_t,
                           kx::ReadSlice const&,
                           kx::ByteRange,
                           kd::ChunkRange,
                           bool success) noexcept override
    {
      if (success) { completed.fetch_add(1, std::memory_order_release); }
    }
  } low_observer;

  PipeReads saturators{num_slots / quantum, quantum, msg_bytes};
  PipeReads highs{n_high, 1, msg_bytes};
  PipeReads low{1, n_low_slices, msg_bytes, kx::IoPriority::LOW, &low_observer};

  TestReactor reactor{/*slices_per_pass=*/quantum, /*low_service_interval=*/quantum};
  auto write_a = saturators.enqueue_on(reactor.get());
  ASSERT_TRUE(waiting_with_depth(reactor.get(), num_slots));
  auto write_h = highs.enqueue_on(reactor.get());
  auto write_l = low.enqueue_on(reactor.get());

  auto const initial_bytes = reactor.get().take_gauges().bytes_submitted;
  std::array<std::uint8_t, msg_bytes> payload{};
  payload.fill(0x5A);

  // Release 8 slots one by one: first 4 must serve H1..H4, next 4 must all serve L1.
  for (std::size_t step = 1; step <= 2 * quantum; ++step) {
    ASSERT_EQ(::write(write_a.get(), payload.data(), payload.size()),
              static_cast<ssize_t>(payload.size()));
    auto const expected_bytes = initial_bytes + step * msg_bytes;
    ASSERT_TRUE(
      eventually([&] { return reactor.get().take_gauges().bytes_submitted >= expected_bytes; },
                 std::chrono::seconds{5}))
      << "step " << step;
  }

  // Feed 4 messages into `pipe_l`: if L1 holds all 4 guaranteed in-flight ops, all 4 complete
  // immediately without touching `pipe_h` or `pipe_a`.
  for (std::size_t i = 0; i < quantum; ++i) {
    ASSERT_EQ(::write(write_l.get(), payload.data(), payload.size()),
              static_cast<ssize_t>(payload.size()));
  }
  ASSERT_TRUE(
    eventually([&] { return low_observer.completed.load(std::memory_order_acquire) >= quantum; },
               std::chrono::seconds{5}));
  EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1);

  write_a = kd::FileDescriptor{};
  write_h = kd::FileDescriptor{};
  write_l = kd::FileDescriptor{};
  for (auto* group : {&saturators, &highs, &low}) {
    for (auto& request : group->requests) {
      ASSERT_TRUE(request.wait(std::chrono::seconds{5}).has_value());
    }
  }
}

// -------------------------------------------------------------------------------------------------
// White-box IoContext + IoUringTransport tests (use internal hooks/gauges directly)

TEST_F(ReactorTest, probe_io_uring_does_not_cache_transient_emfile)
{
  if (!kvikio::test::in_child_process()) {
    EXPECT_EQ(kvikio::test::run_current_test_in_child(), 0);
    return;
  }

  // Only exhaust descriptors around the non-throwing probe. ASan itself needs a pipe when
  // handling an exception and can exit the child before the retry if we throw under EMFILE.
  rlimit original{};
  ASSERT_EQ(::getrlimit(RLIMIT_NOFILE, &original), 0);
  rlimit const exhausted{0, original.rlim_max};
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &exhausted), 0);
  int const error = kd::probe_io_uring();
  ASSERT_EQ(::setrlimit(RLIMIT_NOFILE, &original), 0);
  ASSERT_EQ(error, EMFILE);
  EXPECT_NO_THROW((void)kx::IoContext{});
}

TEST_F(ReactorTest, unstarted_and_pre_stopped_context_senders_record_zero_requests_started)
{
  PatternFile const file{65536};
  AlignedBuffer buffer{65536, 0xEE};
  kx::IoContext context;
  auto const object = context.open(file.path());

  {
    auto sender = context.read(object, {{0, 4096}, buffer.data()});
    (void)sender;
  }
  {
    auto sender = context.read(object, {{0, 4096}, buffer.data()});
    auto op     = stdexec::connect(std::move(sender),
                               kvikio::test::TestReceiver<std::size_t>{
                                 std::make_shared<kvikio::test::SharedOutcome<std::size_t>>()});
    (void)op;
  }
  {
    stdexec::inplace_stop_source pre_stopped;
    pre_stopped.request_stop();
    auto const result = kvikio::test::wait_for_with_stop(
      context.read(object, {{0, 4096}, buffer.data()}), pre_stopped.get_token());
    EXPECT_TRUE(result.stopped()) << result.what();
  }
  EXPECT_TRUE(buffer.all(0xEE));
  EXPECT_EQ(kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }), 0);

  auto const result = kvikio::test::wait_for(context.read(object, {{0, 4096}, buffer.data()}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 4096);
  EXPECT_TRUE(eventually([&] {
    return kvikio::test::sum_gauges(context, [](auto const& g) { return g.requests_started; }) == 1;
  }));
}

TEST_F(ReactorTest, dispatch_skips_stopped_reactors_while_healthy_ones_remain)
{
  constexpr std::size_t slice_bytes = 4096;
  constexpr std::size_t num_slices  = 4;
  PatternFile const file{num_slices * slice_bytes};
  AlignedBuffer buffer{num_slices * slice_bytes};

  kx::IoContextOptions options;
  options.io_uring.num_reactors = 2;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  // Stop reactor 0 so its queued_bytes() is 0 while reactor 1 stays healthy.
  kvikio::test::io_uring_of(context).reactors()[0]->shutdown();

  std::vector<kx::ReadSlice> slices;
  for (std::size_t i = 0; i < num_slices; ++i) {
    slices.push_back(
      kx::ReadSlice{{i * slice_bytes, slice_bytes}, buffer.data() + i * slice_bytes});
  }
  for (int round = 0; round < 4; ++round) {
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, num_slices * slice_bytes);
    EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data(), 0, num_slices * slice_bytes));
  }

  // With no healthy worker left, rejection and its stop notification run inline in submit(), and
  // starting `close()` asynchronously from that inline receiver lets the external owner destroy it.
  kvikio::test::io_uring_of(context).reactors()[1]->shutdown();
  std::optional<kvikio::test::Started<kx::DoneSender>> close_op;
  auto rejected =
    kvikio::test::start(stdexec::upon_stopped(context.batch_read(object, slices), [&] {
      close_op.emplace(context.close());
      return std::size_t{0};
    }));
  ASSERT_TRUE(rejected.done());
  EXPECT_TRUE(rejected.wait().succeeded());
  ASSERT_TRUE(close_op.has_value());
  EXPECT_TRUE(close_op->wait().succeeded());
}

TEST_F(ReactorTest, pure_host_chunks_can_be_reused_immediately_in_on_chunk_ready)
{
  constexpr std::size_t tail_bytes = 123;
  constexpr std::size_t total      = 3 * block + tail_bytes;
  PatternFile const file{total};

  // 1. Short-read resumption + O_DIRECT->buffered fallback + EOF capacity: overwrite each chunk
  //    (and capacity tail) with 0xA5 inside callback; verify untouched, notified once, before end.
  {
    auto const object = kd::LocalFile::open_read_for_testing(
      file.path(), true, kd::DirectIoAlignment{4096, 4096, true});
    AlignedBuffer buf{4 * block, 0xEE};
    std::array<kx::HostChunk, 4> const chunks{
      kx::HostChunk{{0, block}, buf.data(), 0, block},
      kx::HostChunk{{block, block}, buf.data() + block, 1, block},
      kx::HostChunk{{2 * block, block}, buf.data() + 2 * block, 2, block},
      kx::HostChunk{{3 * block, tail_bytes}, buf.data() + 3 * block, 3, block},
    };
    struct PoisonObserver final : kd::SliceObserver {
      std::array<int, 4> counts{};
      std::atomic<bool> finished{false};
      bool ok{true};
      void on_slice_progress(std::size_t,
                             kx::ReadSlice const& slice,
                             kx::ByteRange,
                             kd::ChunkRange ready,
                             bool success) noexcept override
      {
        if (!success) return;
        if (finished.load(std::memory_order_acquire)) ok = false;
        for (std::uint32_t off = 0; off < ready.count; ++off) {
          auto const idx    = ready.begin + off;
          auto const& chunk = slice.host_chunks[idx];
          ++counts[idx];
          ok = ok && kvikio::test::holds_pattern(static_cast<std::uint8_t const*>(chunk.data),
                                                 chunk.range.offset,
                                                 chunk.range.size);
          std::memset(chunk.data, 0xA5, chunk.capacity != 0 ? chunk.capacity : chunk.range.size);
        }
      }
    } observer;

    TestRequest req{object, kx::ByteRange{0, total}, chunks, kx::IoPriority::HIGH, &observer};
    req.on_settled(
      [&](Settled const&) { observer.finished.store(true, std::memory_order_release); });
    kd::IoUringReactor reactor{kd::ReactorConfig{true, 4, 4, /*submission_cap=*/5000}, "a2-sr"};
    reactor.start();
    req.enqueue_on(reactor);
    auto const res = req.wait(std::chrono::seconds{5});
    ASSERT_TRUE(res && res->ok && res->bytes == total);
    EXPECT_TRUE(observer.ok);
    EXPECT_EQ(observer.counts, (std::array<int, 4>{1, 1, 1, 1}));
    EXPECT_TRUE(buf.all(0xA5));
  }

  // 2. Truncation error & 2-reactor cancellation: reusing chunk 0 in callback stays untouched.
  for (bool const cancel_peer : {false, true}) {
    SCOPED_TRACE(cancel_peer);
    PatternFile const f{2 * block};
    AlignedBuffer buf{2 * block, 0xEE};
    AlignedBuffer plug_dst{block};
    WorkerPlug plug;
    TestRequest plugged{open(f),
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    std::array<kx::HostChunk, 2> const scatter{
      kx::HostChunk{{0, block}, buf.data(), 1},
      kx::HostChunk{{block, block}, buf.data() + block, 2},
    };
    std::array<kx::ReadSlice, 1> const trunc_slices{
      kx::ReadSlice{{0, 2 * block}, nullptr, scatter}};
    std::array<kx::ReadSlice, 2> const split_slices{
      kx::ReadSlice{{0, block}, buf.data(), {}, nullptr, 1},
      kx::ReadSlice{{block, block}, buf.data() + block, {}, nullptr, 2},
    };

    kx::IoContextOptions opts;
    opts.io_uring.num_reactors  = cancel_peer ? 2 : 1;
    opts.io_uring.use_direct_io = false;
    kx::IoContext context{opts};
    auto const object = context.open(f.path());
    kvikio::detail::ScopeExit release([&] { plug.release(); });
    if (cancel_peer) {
      plugged.enqueue_on(*kvikio::test::io_uring_of(context).reactors()[1]);
      ASSERT_TRUE(plug.wait_held(1));
    } else {
      ASSERT_EQ(::truncate(f.path().c_str(), block), 0);
    }

    stdexec::inplace_stop_source stop;
    struct State {
      std::atomic<int> c1{0};
      std::atomic<int> c2{0};
      std::atomic<bool> stop_requested{false};
      stdexec::inplace_stop_source* stop;
      bool cancel;
    } state{0, 0, false, &stop, cancel_peer};
    kx::ReadyChunkCallback cb{[](std::span<kx::ReadyChunk const> ready, void* user) noexcept {
                                auto& s = *static_cast<State*>(user);
                                for (auto const& c : ready) {
                                  (c.id == 1 ? s.c1 : s.c2).fetch_add(1, std::memory_order_relaxed);
                                  if (c.id == 1) {
                                    std::memset(c.data, 0xA5, c.range.size);
                                    if (s.cancel) {
                                      s.stop->request_stop();
                                      s.stop_requested.store(true, std::memory_order_release);
                                    }
                                  }
                                }
                              },
                              &state};
    auto op =
      kvikio::test::start_with_stop(cancel_peer ? context.batch_read(object, split_slices, {}, cb)
                                                : context.batch_read(object, trunc_slices, {}, cb),
                                    stop.get_token());
    kvikio::detail::ScopeExit release_before_op_dtor([&] { plug.release(); });
    if (cancel_peer) {
      ASSERT_TRUE(eventually([&] { return state.stop_requested.load(std::memory_order_acquire); }));
      plug.release();
    }
    auto const res = op.take(std::chrono::seconds{5});
    ASSERT_TRUE(res.ready()) << res.what();
    if (cancel_peer) {
      EXPECT_TRUE(res.stopped());
    } else {
      EXPECT_EQ(res.error_code(), std::errc::io_error);
    }
    EXPECT_EQ(state.c1.load(), 1);
    EXPECT_EQ(state.c2.load(), 0);
    EXPECT_TRUE(std::all_of(buf.data(), buf.data() + block, [](auto b) { return b == 0xA5; }));
  }
}

TEST_F(ReactorTest, deferred_taskwork_flushes_under_stop_epoch_storm_and_resumes_short_reads)
{
  // 1. Saturated 64-slot ring under a continuous `_stop_epoch` storm still flushes deferred
  //    taskwork and frees a slot for queued work.
  {
    constexpr std::size_t slots = kd::max_slices_per_pass;
    PipeReads sat{slots, 1, 16};
    PatternFile const file{block};
    AlignedBuffer dst{block};
    TestRequest after_storm{open(file), std::vector<kx::ByteRange>{{0, block}}, dst.data()};

    TestReactor reactor{/*slices_per_pass=*/4};
    auto sat_writer = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    after_storm.enqueue_on(reactor.get());

    std::atomic<bool> storm_started{false};
    std::atomic<bool> storm_stop{false};
    std::thread storm([&] {
      reactor.get().wake();
      storm_started.store(true, std::memory_order_release);
      while (!storm_stop.load(std::memory_order_relaxed)) {
        reactor.get().wake();
      }
    });
    kvikio::detail::ScopeExit join_storm([&] {
      storm_stop.store(true, std::memory_order_relaxed);
      if (storm.joinable()) storm.join();
    });
    ASSERT_TRUE(eventually([&] { return storm_started.load(std::memory_order_acquire); }));

    std::vector<std::uint8_t> const one_slot(16, 0x42);
    ASSERT_TRUE(write_all_nonblocking(sat_writer.get(), one_slot));
    auto const res = after_storm.wait(std::chrono::seconds{5});
    storm_stop.store(true, std::memory_order_relaxed);
    storm.join();
    ASSERT_TRUE(res && res->ok && res->bytes == block);
    EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, block));
    sat_writer = kd::FileDescriptor{};
    for (auto& s : sat.requests) {
      ASSERT_TRUE(s.wait(std::chrono::seconds{5}).has_value());
    }
  }

  // 1b. Blocked PipeReads completes promptly while pipelined buffered page-cache reads keep the
  //     worker continuously busy on the fast path.
  {
    constexpr std::size_t pipeline = 4;
    PipeReads slow_pipe{1, 1, 16};
    PatternFile const hot_file{block};
    auto const hot_obj = kd::LocalFile::open_read(hot_file.path(), /*use_direct_io=*/false);
    std::array<AlignedBuffer, pipeline> hot_dsts{
      AlignedBuffer{block}, AlignedBuffer{block}, AlignedBuffer{block}, AlignedBuffer{block}};
    // Warm the file in page cache so buffered reads complete immediately without blocking.
    ASSERT_EQ(::pread(hot_obj->buffered_fd(), hot_dsts[0].data(), block, 0),
              static_cast<ssize_t>(block));
    std::array<std::optional<TestRequest>, pipeline> hot_reqs;

    TestReactor reactor{/*slices_per_pass=*/4};
    auto pipe_writer = slow_pipe.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), 1));

    std::atomic<bool> hot_stop{false};
    std::atomic<std::uint64_t> hot_completed{0};
    auto hot_driver = std::async(std::launch::async, [&] {
      for (std::size_t i = 0; i < pipeline; ++i) {
        hot_reqs[i].emplace(hot_obj, std::vector<kx::ByteRange>{{0, block}}, hot_dsts[i].data());
        hot_reqs[i]->enqueue_on(reactor.get());
      }
      std::size_t next = 0;
      while (!hot_stop.load(std::memory_order_relaxed)) {
        auto const r = hot_reqs[next]->wait(std::chrono::seconds{5});
        if (!r || !r->ok || r->bytes != block) return false;
        hot_completed.fetch_add(1, std::memory_order_relaxed);
        if (hot_stop.load(std::memory_order_relaxed)) break;
        hot_reqs[next].emplace(
          hot_obj, std::vector<kx::ByteRange>{{0, block}}, hot_dsts[next].data());
        hot_reqs[next]->enqueue_on(reactor.get());
        next = (next + 1) % pipeline;
      }
      return true;
    });
    // Destruction of the async future joins before the writer closes and the reactor shuts down.
    kvikio::detail::ScopeExit stop_hot([&] { hot_stop.store(true, std::memory_order_relaxed); });

    ASSERT_TRUE(eventually([&] { return hot_completed.load(std::memory_order_relaxed) >= 32U; }));
    std::vector<std::uint8_t> const msg(16, 0x5C);
    ASSERT_TRUE(write_all_nonblocking(pipe_writer.get(), msg));
    auto const pipe_res = slow_pipe.requests.front().wait(std::chrono::seconds{5});
    hot_stop.store(true, std::memory_order_relaxed);
    ASSERT_TRUE(hot_driver.get());
    for (auto& slot : hot_reqs) {
      auto const result = slot->wait(std::chrono::seconds{5});
      ASSERT_TRUE(result && result->ok && result->bytes == block);
    }
    ASSERT_TRUE(pipe_res && pipe_res->ok && pipe_res->bytes == 16U);
    EXPECT_TRUE(std::all_of(slow_pipe.destination.data(),
                            slow_pipe.destination.data() + 16,
                            [](auto b) { return b == 0x5C; }));
  }

  auto has_taskrun = [](io_uring* ring) {
#ifdef IORING_SQ_TASKRUN
    return (std::atomic_ref<unsigned>{*ring->sq.kflags}.load(std::memory_order_acquire) &
            IORING_SQ_TASKRUN) != 0;
#else
    (void)ring;
    return false;
#endif
  };
  // A cache hit in io-wq can post directly even on a DEFER_TASKRUN ring (Linux 6.1).
  // An empty pipe, written only after submission, exercises the poll wakeup instead.
  auto wait_for_completion = [&](io_uring* ring, bool pipe) {
    EXPECT_TRUE(eventually([&] { return has_taskrun(ring) || io_uring_cq_ready(ring) != 0; },
                           std::chrono::seconds{3}));
    bool const pending = has_taskrun(ring) && io_uring_cq_ready(ring) == 0;
#if defined(IORING_SETUP_DEFER_TASKRUN) && defined(IORING_SQ_TASKRUN)
    if (pipe && (ring->flags & IORING_SETUP_DEFER_TASKRUN) != 0) { EXPECT_TRUE(pending); }
#else
    (void)pipe;
#endif
    return pending;
  };

  // Only the worker touches these observations until shutdown joins it. Sample the explicit
  // flush before the next submit (busy or resume) or at settlement (idle pipe).
  struct Progress {
    unsigned initial_waits{};
    bool taskrun{};
    bool flushed{};
  };
  auto watch_flush = [&](ReactorWrapHook& hook, Progress& progress) {
    hook.on_get_events = [&](io_uring* ring) {
      if (progress.taskrun && !progress.flushed) {
        EXPECT_TRUE(has_taskrun(ring));
        EXPECT_EQ(io_uring_cq_ready(ring), 0U);
        EXPECT_EQ(hook.submit_and_wait_calls.load(), progress.initial_waits);
        progress.flushed = true;
      }
      return 0;
    };
  };
  auto check_progress = [](Progress const& progress, ReactorWrapHook const& hook, bool idle_pipe) {
    if (progress.taskrun) { EXPECT_TRUE(progress.flushed); }
    // On Linux 6.1 a poll wake can reissue the read without posting its CQE during GETEVENTS.
    // Only an idle worker with an empty CQ after that flush may need to wait for the read.
    if (idle_pipe && progress.taskrun && hook.empty_after_get_events) {
      EXPECT_LE(hook.submit_and_wait_calls.load(), progress.initial_waits + 1);
    } else {
      EXPECT_EQ(hook.submit_and_wait_calls.load(), progress.initial_waits);
    }
  };

  // 2. SP-01: resume only the unread 4 B of an 8 B file, or stop after the first 4 B.
  // Keep the stop check on the file too so Linux 6.1 exercises it with a directly posted CQE.
  enum class Scenario { IDLE, BUSY, STOP };
  constexpr std::array scenarios{Scenario::IDLE, Scenario::BUSY, Scenario::STOP};
  for (auto const mode : scenarios) {
    bool const busy = mode == Scenario::BUSY;
    bool const stop = mode == Scenario::STOP;
    SCOPED_TRACE(busy ? "file busy" : stop ? "file stop" : "file idle");
    ReactorWrapHook hook;
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });
    Progress progress;
    watch_flush(hook, progress);
    PatternFile const file{8};
    AlignedBuffer dst{8, 0xEE};
    int settlements = 0;
    TestRequest req{open(file), std::vector<kx::ByteRange>{{0, 8}}, dst.data()};
    req.on_settled([&](Settled const&) {
      ++settlements;
      if (stop) { check_progress(progress, hook, /*idle_pipe=*/false); }
    });
    AlignedBuffer extra_dst{4};
    TestRequest extra{open(file), std::vector<kx::ByteRange>{{0, 4}}, extra_dst.data()};
    kd::IoUringReactor reactor{
      kd::ReactorConfig{/*use_direct_io=*/false, 4, 4, /*submission_cap=*/4}, "sp01-resume"};

    hook.on_before_submit = [&](io_uring* ring) {
      if (hook.submit_calls.load() == 1U) {
        auto& sq = ring->sq;
        for (unsigned idx = sq.sqe_head; idx != sq.sqe_tail; ++idx) {
          sq.sqes[idx & sq.ring_mask].flags |= IOSQE_ASYNC;
        }
      } else if (!stop && hook.submit_calls.load() == 2U) {
        check_progress(progress, hook, /*idle_pipe=*/false);
        // Only the idle case guarantees this submission belongs to the short read.
        if (!busy) {
          EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, 4));
          std::memset(dst.data(), 0xDD, 4);
        }
      }
    };
    hook.on_after_submit = [&](io_uring* ring) {
      if (hook.submit_calls.load() != 1U) return;
      progress.initial_waits = hook.submit_and_wait_calls.load();
      progress.taskrun       = wait_for_completion(ring, /*pipe=*/false);
      if (busy) extra.enqueue_on(reactor);
      if (stop) req.stop();
    };

    wrap_hook.store(&hook, std::memory_order_release);
    reactor.start();
    // Consume the startup wake in the initial wait, outside the measured interval.
    wait_until_sleeping(reactor);
    req.enqueue_on(reactor);
    auto const res  = req.wait(std::chrono::seconds{5});
    auto const peer = busy ? extra.wait(std::chrono::seconds{5}) : std::nullopt;
    reactor.shutdown();

    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(settlements, 1);
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, busy ? 12U : 8U);
    if (stop) {
      EXPECT_TRUE(res->stopped);
      EXPECT_EQ(hook.submit_calls.load(), 1U);
      EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, 4));
      EXPECT_TRUE(std::all_of(dst.data() + 4, dst.data() + 8, [](auto b) { return b == 0xEE; }));
      continue;
    }
    EXPECT_TRUE(res->ok && res->bytes == 8U);
    EXPECT_EQ(hook.submit_calls.load(), busy ? 3U : 2U);
    if (busy) {
      ASSERT_TRUE(peer && peer->ok && peer->bytes == 4U);
      EXPECT_TRUE(kvikio::test::holds_pattern(extra_dst.data(), 0, 4));
      EXPECT_TRUE(kvikio::test::holds_pattern(dst.data(), 0, 8));
    } else {
      EXPECT_TRUE(std::all_of(dst.data(), dst.data() + 4, [](auto b) { return b == 0xDD; }));
      EXPECT_TRUE(kvikio::test::holds_pattern(dst.data() + 4, 4, 4));
    }
  }

  // 2b. Exercise the flush before both sleep and the local-work early return even when the
  //     regular file posted directly.
  // 3. Stop after the first 4 B and leave the remaining 4 B untouched and unsubmitted.
  for (auto const mode : scenarios) {
    bool const busy = mode == Scenario::BUSY;
    bool const stop = mode == Scenario::STOP;
    SCOPED_TRACE(busy ? "pipe busy" : stop ? "pipe stop" : "pipe idle");
    ReactorWrapHook hook;
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });
    Progress progress;
    watch_flush(hook, progress);
    std::atomic<bool> submitted{false};
    int settlements = 0;
    PipeReads pipe{1, 1, stop ? 8U : 4U};
    auto& request = pipe.requests.front();
    std::memset(pipe.destination.data(), 0xEE, pipe.destination.size());
    request.on_settled([&](Settled const&) {
      ++settlements;
      if (!busy) { check_progress(progress, hook, /*idle_pipe=*/true); }
    });
    PatternFile const extra_file{4};
    AlignedBuffer extra_dst{4};
    TestRequest extra{open(extra_file), std::vector<kx::ByteRange>{{0, 4}}, extra_dst.data()};
    kd::IoUringReactor reactor{
      kd::ReactorConfig{/*use_direct_io=*/false, 4, 4, /*submission_cap=*/4}, "sp01-pipe"};

    hook.on_before_submit = [&](io_uring*) {
      if (busy && hook.submit_calls.load() == 2U) {
        check_progress(progress, hook, /*idle_pipe=*/false);
      }
    };
    hook.on_after_submit = [&](io_uring* ring) {
      if (hook.submit_calls.load() != 1U) return;
      progress.initial_waits = hook.submit_and_wait_calls.load();
      submitted.store(true);
      progress.taskrun = wait_for_completion(ring, /*pipe=*/true);
      if (busy) extra.enqueue_on(reactor);
      if (stop) request.stop();
    };

    wrap_hook.store(&hook, std::memory_order_release);
    reactor.start();
    wait_until_sleeping(reactor);
    // The test thread alone owns the writer. Close it before join even on timeout or assertion.
    auto writer = pipe.enqueue_on(reactor);
    ASSERT_TRUE(eventually([&] { return submitted.load(); }, std::chrono::seconds{3}));
    std::array<std::uint8_t, 4> const msg{
      pattern_byte(0), pattern_byte(1), pattern_byte(2), pattern_byte(3)};
    ASSERT_TRUE(write_all_nonblocking(writer.get(), msg));
    auto const res  = request.wait(std::chrono::seconds{5});
    writer          = kd::FileDescriptor{};
    auto const peer = busy ? extra.wait(std::chrono::seconds{5}) : std::nullopt;
    reactor.shutdown();

    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(settlements, 1);
    EXPECT_EQ(hook.submit_calls.load(), busy ? 2U : 1U);
    EXPECT_EQ(reactor.take_gauges().bytes_submitted, stop || busy ? 8U : 4U);
    EXPECT_TRUE(kvikio::test::holds_pattern(pipe.destination.data(), 0, 4));
    if (stop) {
      EXPECT_TRUE(res->stopped);
      EXPECT_TRUE(std::all_of(pipe.destination.data() + 4, pipe.destination.data() + 8, [](auto b) {
        return b == 0xEE;
      }));
    } else {
      EXPECT_TRUE(res->ok && res->bytes == 4U);
    }
    if (busy) {
      ASSERT_TRUE(peer && peer->ok && peer->bytes == 4U);
      EXPECT_TRUE(kvikio::test::holds_pattern(extra_dst.data(), 0, 4));
    }
  }

  // 4. Fail the flush for A while B is already in flight. Neither may be released before
  //    drain observes both CQEs, even when synchronous cancellation is unavailable.
  {
    ReactorWrapHook hook;
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });
    std::atomic<bool> submitted{false};
    std::atomic<bool> observed{false};
    std::atomic<bool> reaped_a{false};
    bool taskrun = false;
    std::optional<unsigned> head_at_error;
    bool cancel_attempted = false;
    PipeReads pipe_a{1, 1, 1};
    PipeReads pipe_b{1, 1, 1};
    pipe_b.destination.data()[0] = 0xEE;
    hook.on_after_submit         = [&](io_uring* ring) {
      if (hook.submit_calls.load() != 2U) return;
      submitted.store(true);
      taskrun = wait_for_completion(ring, /*pipe=*/true);
      observed.store(true);
    };
    hook.on_get_events = [&](io_uring* ring) {
      if (taskrun && !head_at_error) {
        EXPECT_TRUE(has_taskrun(ring));
        EXPECT_EQ(io_uring_cq_ready(ring), 0U);
        head_at_error = *ring->cq.khead;
        return -EIO;
      }
      // B is still empty and the wake CQE has been consumed. Only A can advance the CQ head.
      if (cancel_attempted && head_at_error && *ring->cq.khead != *head_at_error) {
        reaped_a.store(true);
      }
      return 0;
    };
    hook.on_sync_cancel = [&] {
      cancel_attempted = true;
      return -EOPNOTSUPP;
    };
    wrap_hook.store(&hook, std::memory_order_release);

    TestReactor reactor{/*slices_per_pass=*/4};
    wait_until_sleeping(reactor.get());
    auto writer_b = pipe_b.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), 1));
    wait_in_submit_and_wait(reactor.get(), hook);
    auto writer_a = pipe_a.enqueue_on(reactor.get());
    ASSERT_TRUE(eventually([&] { return submitted.load(); }, std::chrono::seconds{3}));
    ASSERT_TRUE(write_all_nonblocking(writer_a.get(), std::array<std::uint8_t, 1>{0x5A}));
    ASSERT_TRUE(eventually([&] { return observed.load(); }));
    if (taskrun) {
      ASSERT_TRUE(eventually([&] { return reaped_a.load(); }));
      EXPECT_FALSE(reactor.get().is_accepting());
      for (auto* request : {&pipe_a.requests.front(), &pipe_b.requests.front()}) {
        EXPECT_EQ(request->tasks_remaining(), 1U);
        EXPECT_FALSE(request->wait(std::chrono::seconds{0}).has_value());
      }
      EXPECT_EQ(pipe_b.destination.data()[0], 0xEE);
    }
    // Supply a real byte: EOF alone would produce EIO even without the injected failure.
    ASSERT_TRUE(write_all_nonblocking(writer_b.get(), std::array<std::uint8_t, 1>{0x6B}));
    auto const res_a = pipe_a.requests.front().wait(std::chrono::seconds{5});
    auto const res_b = pipe_b.requests.front().wait(std::chrono::seconds{5});
    ASSERT_TRUE(res_a && res_b);
    EXPECT_EQ(pipe_a.destination.data()[0], 0x5A);
    EXPECT_EQ(pipe_b.destination.data()[0], 0x6B);
    if (taskrun) {
      EXPECT_EQ(res_a->code, std::errc::io_error);
      EXPECT_EQ(res_b->code, std::errc::io_error);
    } else {
      EXPECT_TRUE(res_a->ok && res_a->bytes == 1U);
      EXPECT_TRUE(res_b->ok && res_b->bytes == 1U);
    }
  }
}

TEST_F(ReactorTest, low_service_grant_is_bound_to_one_request_and_survives_failures)
{
  constexpr std::size_t slots     = kd::max_slices_per_pass;
  constexpr std::size_t sat_bytes = 32;
  std::vector<std::uint8_t> const sat_msg(sat_bytes, 0x11);
  PatternFile const file{block};
  auto const file_obj = open(file);

  auto step_slot = [&](kd::IoUringReactor& reactor, int sat_fd, std::uint64_t& before) {
    EXPECT_TRUE(write_all_nonblocking(sat_fd, sat_msg));
    auto const delta = wait_bytes_delta(reactor, before);
    before += delta;
    return delta;
  };

  // (a) Single-op LOW does not leak its remaining 3-op grant to L2: slot 5 -> L1, slot 6 -> H5.
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{5, 1, 64};
    PipeReads lows{4, 1, 128, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_w = highs.enqueue_on(reactor.get());
    auto low_w  = lows.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    std::string turns;
    for (int i = 0; i < 9; ++i) {
      auto const d = step_slot(reactor.get(), sat_w.get(), before);
      turns.push_back(d == 64 ? 'H' : (d == 128 ? 'L' : '?'));
    }
    EXPECT_EQ(turns, "HHHHLHLLL");
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    sat_w  = {};
    high_w = {};
    low_w  = {};
  }

  // (b) Multi-slice L1 stopped mid-grant clears the grant so the next slot goes to H5, not L2.
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{5, 1, 64};
    PipeReads l1{1, 4, 128, kx::IoPriority::LOW};
    PipeReads l2{1, 1, 192, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_w = highs.enqueue_on(reactor.get());
    auto l1_w   = l1.enqueue_on(reactor.get());
    auto l2_w   = l2.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 64U);
    }
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 128U);
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);

    l1.requests.front().stop();
    ASSERT_TRUE(eventually([&] {
      return l1.requests.front().tasks_remaining() == 1U && reactor.get().take_gauges().sleeping;
    }));
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 64U);
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 192U);
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);

    std::vector<std::uint8_t> const l1_msg(128, 0x33);
    ASSERT_TRUE(write_all_nonblocking(l1_w.get(), l1_msg));
    auto const l1_res = l1.requests.front().wait(std::chrono::seconds{5});
    ASSERT_TRUE(l1_res && l1_res->stopped);
    sat_w  = {};
    high_w = {};
    l1_w   = {};
    l2_w   = {};
  }

  // (c) Multi-slice L1 already past 6 ops receiving a 4-op grant drains across op 8 without
  //     rotating or lending to L2.
  {
    PipeReads sat{60, 1, sat_bytes};
    PipeReads l1{1, 11, 128, kx::IoPriority::LOW};
    PipeReads highs{5, 1, 64};
    PipeReads l2{1, 1, 192, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), 60));
    auto l1_w = l1.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));

    auto before = reactor.get().take_gauges().bytes_submitted;
    // Advance L1 to 6 submitted ops.
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 128U);
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 128U);

    auto high_w = highs.enqueue_on(reactor.get());
    auto l2_w   = l2.enqueue_on(reactor.get());
    std::string turns;
    for (int i = 0; i < 9; ++i) {
      auto const d = step_slot(reactor.get(), sat_w.get(), before);
      turns.push_back(d == 64 ? 'H' : (d == 128 ? 'L' : (d == 192 ? '2' : '?')));
    }
    EXPECT_EQ(turns, "HHHHLLLLH");
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    sat_w  = {};
    high_w = {};
    l1_w   = {};
    l2_w   = {};
  }

  // (d1) PA-1: H4 0-op planning failure does not count as a HIGH turn (slot 4 -> H5, slot 5 -> L).
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads h13{3, 1, 64};
    TestRequest h4_bad{file_obj, {{kx::ByteRange{0, block}, nullptr}}, kx::IoPriority::HIGH};
    PipeReads h56{2, 1, 64};
    PipeReads low{1, 1, 128, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto h13_w = h13.enqueue_on(reactor.get());
    h4_bad.enqueue_on(reactor.get());
    auto h56_w = h56.enqueue_on(reactor.get());
    auto low_w = low.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    std::string turns;
    for (int i = 0; i < 5; ++i) {
      auto const d = step_slot(reactor.get(), sat_w.get(), before);
      turns.push_back(d == 64 ? 'H' : (d == 128 ? 'L' : '?'));
    }
    auto const bad_res = h4_bad.wait(std::chrono::seconds{5});
    ASSERT_TRUE(bad_res && bad_res->other_error);
    EXPECT_EQ(turns, "HHHHL");
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    sat_w = {};
    h13_w = {};
    h56_w = {};
    low_w = {};
  }

  // (d2) PA-1: L1 0-op planning failure with L2 present lets L2 claim that same grant turn.
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{5, 1, 64};
    TestRequest l1_bad{file_obj, {{kx::ByteRange{0, block}, nullptr}}, kx::IoPriority::LOW};
    PipeReads l2{1, 1, 128, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_w = highs.enqueue_on(reactor.get());
    l1_bad.enqueue_on(reactor.get());
    auto l2_w = l2.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    std::string turns;
    for (int i = 0; i < 5; ++i) {
      auto const d = step_slot(reactor.get(), sat_w.get(), before);
      turns.push_back(d == 64 ? 'H' : (d == 128 ? 'L' : '?'));
    }
    auto const bad_res = l1_bad.wait(std::chrono::seconds{5});
    ASSERT_TRUE(bad_res && bad_res->other_error);
    EXPECT_EQ(turns, "HHHHL");
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    sat_w  = {};
    high_w = {};
    l2_w   = {};
  }

  // (d3) SP-07: L1 0-op planning failure with no L2 clears `_high_turns_over_low` so a later LOW
  //      must wait another full interval of 4 HIGH turns.
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{9, 1, 64};
    TestRequest l1_bad{file_obj, {{kx::ByteRange{0, block}, nullptr}}, kx::IoPriority::LOW};
    PipeReads l_late{1, 1, 128, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_w = highs.enqueue_on(reactor.get());
    l1_bad.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    std::string turns;
    for (int i = 0; i < 5; ++i) {
      auto const d = step_slot(reactor.get(), sat_w.get(), before);
      turns.push_back(d == 64 ? 'H' : (d == 128 ? 'L' : '?'));
    }
    auto const bad_res = l1_bad.wait(std::chrono::seconds{5});
    ASSERT_TRUE(bad_res && bad_res->other_error);
    EXPECT_EQ(turns, "HHHHH");
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 0U);

    auto late_w = l_late.enqueue_on(reactor.get());
    for (int i = 0; i < 5; ++i) {
      auto const d = step_slot(reactor.get(), sat_w.get(), before);
      turns.push_back(d == 64 ? 'H' : (d == 128 ? 'L' : '?'));
    }
    EXPECT_EQ(turns, "HHHHHHHHHL");
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    sat_w  = {};
    high_w = {};
    late_w = {};
  }

  // (e1) SP-08: continuing_grant 0-op failure whose callback deletes itself inline and immediately
  //      enqueues a successor clears `_low_grant_node` cleanly without dangling pointer comparison.
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{5, 1, 64};
    PipeReads l2{1, 1, 192, kx::IoPriority::LOW};
    AlignedBuffer l1_buf{128};
    AlignedBuffer l3_buf{256};
    std::array<int, 2> l1_pipe{};
    ASSERT_EQ(::pipe2(l1_pipe.data(), O_CLOEXEC), 0);
    kd::FileDescriptor l1_r{l1_pipe[0]};
    kd::FileDescriptor l1_w{l1_pipe[1]};
    ASSERT_EQ(::fcntl(l1_w.get(), F_SETFL, O_NONBLOCK), 0);
    auto l1_obj = std::make_shared<kd::LocalFile const>(
      "pipe", std::move(l1_r), kd::FileDescriptor{}, 128, "", kd::DirectIoAlignment{0, 0, false});

    std::atomic<bool> l1_destroyed{false};
    TestRequest l3{
      file_obj, std::vector<kx::ByteRange>{{0, 256}}, l3_buf.data(), kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    kvikio::detail::ScopeExit close_l1_w([&] { l1_w = kd::FileDescriptor{}; });
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_w = highs.enqueue_on(reactor.get());

    auto* l1 = new SelfDestroyingRequest(
      l1_obj,
      {{kx::ByteRange{0, 128}, l1_buf.data()}, {kx::ByteRange{0, 128}, nullptr}},
      kx::IoPriority::LOW,
      [&](Settled const& s) {
        EXPECT_TRUE(s.other_error);
        l1_destroyed.store(true, std::memory_order_release);
        l3.enqueue_on(reactor.get());
      });
    l1->enqueue_on(reactor.get());
    auto l2_w = l2.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 64U);
    }
    // Slot 5: L1 slice 0 receives a 4-op grant (3 ops remaining).
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 128U);
    // Completing slice 0 triggers L1 slice 1 (null buffer) -> synchronous self-destruction +
    // immediate re-enqueue of L3; grant must be cleared so H5 (64 B) takes the freed slot.
    std::vector<std::uint8_t> const l1_msg(128, 0x55);
    ASSERT_TRUE(write_all_nonblocking(l1_w.get(), l1_msg));
    EXPECT_EQ(wait_bytes_delta(reactor.get(), before), 64U);
    ASSERT_TRUE(eventually([&] { return l1_destroyed.load(std::memory_order_acquire); }));
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);

    sat_w                = {};
    high_w               = {};
    l2_w                 = {};
    auto const successor = l3.wait(std::chrono::seconds{5});
    ASSERT_TRUE(successor && successor->ok && successor->bytes == 256U);
    EXPECT_TRUE(kvikio::test::holds_pattern(l3_buf.data(), 0, 256));
  }

  // (e2) SP-08: continuing_grant positive-progress then failure in the same pass clears grant
  //      and routes the remaining free slot to H5 rather than L2.
  {
    ReactorWrapHook hook;
    wrap_hook.store(&hook, std::memory_order_release);
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });

    // Closing one writer does not guarantee both EOF completions arrive in the same pass.
    // Pause after L1's first submission until both CQEs are visible to the next reap.
    std::atomic<bool> arm_pair{false};
    std::atomic<bool> waiting_for_pair{false};
    std::atomic<unsigned> next_batch{0};
    hook.on_after_submit = [&](io_uring* ring) {
      if (!arm_pair.exchange(false)) return;
      waiting_for_pair.store(true);
      EXPECT_TRUE(eventually([&] {
        std::ignore    = __real_io_uring_get_events(ring);
        unsigned count = 0;
        unsigned head;
        io_uring_cqe* cqe;
        io_uring_for_each_cqe(ring, head, cqe)
        {
          if (cqe->res == 0) ++count;
        }
        return count == 2;
      }));
    };
    hook.on_before_submit = [&](io_uring* ring) {
      if (waiting_for_pair.load() && next_batch.load() == 0) {
        next_batch.store(io_uring_sq_ready(ring));
      }
    };

    PipeReads sat_hold{slots - 2, 1, sat_bytes};
    PipeReads sat_pair{2, 1, sat_bytes};
    PipeReads h14{4, 1, 64};
    PipeReads h5{1, 1, 64};
    PipeReads l2{1, 1, 192, kx::IoPriority::LOW};
    AlignedBuffer l1_buf{256};
    std::array<int, 2> l1_pipe{};
    ASSERT_EQ(::pipe2(l1_pipe.data(), O_CLOEXEC), 0);
    kd::FileDescriptor l1_r{l1_pipe[0]};
    kd::FileDescriptor l1_w{l1_pipe[1]};
    ASSERT_EQ(::fcntl(l1_w.get(), F_SETFL, O_NONBLOCK), 0);
    auto l1_obj = std::make_shared<kd::LocalFile const>(
      "pipe", std::move(l1_r), kd::FileDescriptor{}, 256, "", kd::DirectIoAlignment{0, 0, false});

    TestRequest l1{l1_obj,
                   {{kx::ByteRange{0, 128}, l1_buf.data()},
                    {kx::ByteRange{0, 128}, l1_buf.data() + 128},
                    {kx::ByteRange{0, 128}, nullptr}},
                   kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4};
    kvikio::detail::ScopeExit close_l1_w([&] { l1_w = kd::FileDescriptor{}; });
    auto sat_hold_w = sat_hold.enqueue_on(reactor.get());
    auto sat_pair_w = sat_pair.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto h14_w = h14.enqueue_on(reactor.get());
    auto h5_w  = h5.enqueue_on(reactor.get());
    l1.enqueue_on(reactor.get());
    auto l2_w = l2.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(step_slot(reactor.get(), sat_hold_w.get(), before), 64U);
    }
    arm_pair.store(true);
    ASSERT_TRUE(write_all_nonblocking(sat_hold_w.get(), sat_msg));
    ASSERT_TRUE(eventually([&] { return waiting_for_pair.load(); }));
    sat_pair_w = {};
    // First L1 op, then a single batch containing L1's second op and H5 after L1's failure.
    ASSERT_TRUE(eventually([&] {
      auto const g = reactor.get().take_gauges();
      return g.sleeping && g.bytes_submitted >= before + 2U * 128U + 64U;
    }));
    EXPECT_EQ(next_batch.load(), 2U);
    EXPECT_FALSE(l1.should_continue());  // Planning the null destination already failed this pass.
    EXPECT_EQ(reactor.get().take_gauges().bytes_submitted - before, 2U * 128U + 64U);
    before += 2U * 128U + 64U;
    // A stale grant owner would also have let H5 run, but would strand L2 here.
    EXPECT_EQ(step_slot(reactor.get(), sat_hold_w.get(), before), 192U);
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);

    std::vector<std::uint8_t> const l1_msg(256, 0x66);
    ASSERT_TRUE(write_all_nonblocking(l1_w.get(), l1_msg));
    auto const l1_res = l1.wait(std::chrono::seconds{5});
    ASSERT_TRUE(l1_res && l1_res->other_error);
    sat_hold_w = {};
    h14_w      = {};
    h5_w       = {};
    l2_w       = {};
  }

  // (e3) Short-read `_incomplete` resumption does not double-charge a LOW grant or lend to L2.
  {
    ReactorWrapHook hook;
    wrap_hook.store(&hook, std::memory_order_release);
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });

    PipeReads sat{slots, 1, sat_bytes};
    PipeReads highs{5, 1, 64};
    // Give L1 one interrupted CQE before the short reads, without touching its destination.
    std::atomic<bool> interrupt_next{false};
    std::optional<std::uint64_t> nop_tag;
    std::atomic<bool> interrupted{false};
    hook.on_before_submit = [&](io_uring* ring) {
      if (!interrupt_next.exchange(false)) return;
      auto* sqe = &ring->sq.sqes[ring->sq.sqe_head & ring->sq.ring_mask];
      nop_tag   = sqe->user_data;
      io_uring_prep_nop(sqe);
      io_uring_sqe_set_data64(sqe, *nop_tag);
    };
    hook.on_after_submit = [&](io_uring* ring) {
      if (!nop_tag || io_uring_sq_ready(ring) != 0) return;
      interrupted.store(eventually([&] {
        std::ignore = __real_io_uring_get_events(ring);
        unsigned head;
        io_uring_cqe* cqe;
        io_uring_for_each_cqe(ring, head, cqe)
        {
          if (cqe->user_data != *nop_tag) continue;
          cqe->res = -EINTR;
          return true;
        }
        return false;
      }));
      nop_tag.reset();
    };
    // 4 logical slices x 128 B == 4-op grant quantum, split into 8 x 64 B syscalls via
    // `submission_cap=64`: double-charging short-read retries would exhaust the grant after 2
    // slices and let H5 preempt before L1 finishes.
    AlignedBuffer l1_buf{512};
    TestRequest l1{file_obj,
                   {{kx::ByteRange{0, 128}, l1_buf.data()},
                    {kx::ByteRange{128, 128}, l1_buf.data() + 128},
                    {kx::ByteRange{256, 128}, l1_buf.data() + 256},
                    {kx::ByteRange{384, 128}, l1_buf.data() + 384}},
                   kx::IoPriority::LOW};
    PipeReads l2{1, 1, 192, kx::IoPriority::LOW};

    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/4, /*submission_cap=*/64};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto high_w = highs.enqueue_on(reactor.get());
    l1.enqueue_on(reactor.get());
    auto l2_w = l2.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    for (int i = 0; i < 4; ++i) {
      EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 64U);
    }
    auto const submits_before = hook.submit_calls.load(std::memory_order_acquire);
    interrupt_next.store(true);
    // Slot 5 launches L1 (4 slices x 128 B, each split into 2 x 64 B syscalls), finishes L1, and
    // hands the freed slot to H5 (64 B) — never to L2 (192 B).
    ASSERT_TRUE(write_all_nonblocking(sat_w.get(), sat_msg));
    auto const l1_res = l1.wait(std::chrono::seconds{5});
    ASSERT_TRUE(l1_res && l1_res->ok && l1_res->bytes == 512U);
    EXPECT_TRUE(kvikio::test::holds_pattern(l1_buf.data(), 0, 512));
    ASSERT_TRUE(eventually([&] {
      auto const g = reactor.get().take_gauges();
      return g.sleeping && g.bytes_submitted >= before + 512U + 64U;
    }));
    auto const after = reactor.get().take_gauges().bytes_submitted;
    EXPECT_EQ(after - before, 512U + 64U);
    EXPECT_TRUE(interrupted.load());
    EXPECT_GE(hook.submit_calls.load(std::memory_order_acquire) - submits_before, 10U);
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    before = after;
    EXPECT_EQ(step_slot(reactor.get(), sat_w.get(), before), 192U);
    sat_w  = {};
    high_w = {};
    l2_w   = {};
  }
}

TEST_F(ReactorTest, low_priority_drains_strictly_fifo_at_head_and_preempts_at_pass_boundary)
{
  constexpr std::size_t slots     = kd::max_slices_per_pass;
  constexpr std::size_t sat_bytes = 32;
  std::vector<std::uint8_t> const sat_msg(sat_bytes, 0x11);
  PatternFile const file{block};
  auto const file_obj = open(file);

  // (a1) Batch pass (`spp=4`): L0 drains 4 ops per pass strictly ahead of L1..L2 even with 60
  //      free ring slots; L1 starts only after L0 finishes its final slice.
  {
    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads l0{1, 10, 64, kx::IoPriority::LOW};
    PipeReads l1{1, 5, 96, kx::IoPriority::LOW};
    PipeReads l2{1, 2, 128, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto const base_bytes = reactor.get().take_gauges().bytes_submitted;
    auto l0_w             = l0.enqueue_on(reactor.get());
    auto l1_w             = l1.enqueue_on(reactor.get());
    auto l2_w             = l2.enqueue_on(reactor.get());
    plug.release();

    // Pass 1: only L0 slices 1..4 (depth 4).
    ASSERT_TRUE(waiting_with_depth(reactor.get(), 4));
    EXPECT_EQ(reactor.get().take_gauges().bytes_submitted - base_bytes, 4U * 64U);

    // Pass 2: complete 1 slice (1 CQE -> exactly 1 pass, eliminating multi-CQE split races) ->
    // only L0 slices 5..8 submit (crossed op 4, depth 3+4=7, L1 still 0).
    std::vector<std::uint8_t> const one_l0(64, 0x21);
    ASSERT_TRUE(write_all_nonblocking(l0_w.get(), one_l0));
    std::uint32_t pass2_peak = 0;
    ASSERT_TRUE(eventually([&] {
      auto const g = reactor.get().take_gauges();
      pass2_peak   = std::max(pass2_peak, g.max_inflight_ops);
      return g.sleeping && g.bytes_submitted - base_bytes == 8U * 64U && pass2_peak >= 7U;
    }));
    EXPECT_EQ(pass2_peak, 7U);

    // Pass 3: complete 1 slice -> L0 finishes slices 9..10, then L1 submits 4 slices in the same
    // pass; L2 still 0.
    ASSERT_TRUE(write_all_nonblocking(l0_w.get(), one_l0));
    ASSERT_TRUE(eventually([&] {
      auto const g = reactor.get().take_gauges();
      return g.sleeping && g.bytes_submitted - base_bytes == 10U * 64U + 4U * 96U;
    }));
    l0_w = {};
    l1_w = {};
    l2_w = {};
  }

  // (a2) Saturated slot-by-slot (`spp=4`): all 12 slices of L0 submit before L1 (op 13) and L2.
  {
    PipeReads sat{slots, 1, sat_bytes};
    PipeReads l0{1, 12, 64, kx::IoPriority::LOW};
    PipeReads l1{1, 1, 96, kx::IoPriority::LOW};
    PipeReads l2{1, 1, 128, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/4};
    auto sat_w = sat.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto l0_w = l0.enqueue_on(reactor.get());
    auto l1_w = l1.enqueue_on(reactor.get());
    auto l2_w = l2.enqueue_on(reactor.get());

    auto before = reactor.get().take_gauges().bytes_submitted;
    for (int i = 0; i < 12; ++i) {
      ASSERT_TRUE(write_all_nonblocking(sat_w.get(), sat_msg));
      auto const d = wait_bytes_delta(reactor.get(), before);
      EXPECT_EQ(d, 64U) << "slot " << i;
      before += d;
    }
    ASSERT_TRUE(write_all_nonblocking(sat_w.get(), sat_msg));
    auto const d13 = wait_bytes_delta(reactor.get(), before);
    EXPECT_EQ(d13, 96U);
    before += d13;
    ASSERT_TRUE(write_all_nonblocking(sat_w.get(), sat_msg));
    EXPECT_EQ(wait_bytes_delta(reactor.get(), before), 128U);
    sat_w = {};
    l0_w  = {};
    l1_w  = {};
    l2_w  = {};
  }

  // (b) `spp=0`: 70-slice L0 crossing op 64 does not rotate behind L1.
  {
    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads l0{1, 70, 64, kx::IoPriority::LOW};
    PipeReads l1{1, 1, 96, kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/0};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto const base_bytes = reactor.get().take_gauges().bytes_submitted;
    auto l0_w             = l0.enqueue_on(reactor.get());
    auto l1_w             = l1.enqueue_on(reactor.get());
    plug.release();

    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto before = reactor.get().take_gauges().bytes_submitted;
    EXPECT_EQ(before - base_bytes, slots * 64U);

    std::vector<std::uint8_t> const one_l0(64, 0x33);
    for (int i = 0; i < 6; ++i) {
      ASSERT_TRUE(write_all_nonblocking(l0_w.get(), one_l0));
      auto const d = wait_bytes_delta(reactor.get(), before);
      EXPECT_EQ(d, 64U) << "L0 rotated prematurely at op " << (slots + 1 + i);
      before += d;
    }
    ASSERT_TRUE(write_all_nonblocking(l0_w.get(), one_l0));
    EXPECT_EQ(wait_bytes_delta(reactor.get(), before), 96U);
    l0_w = {};
    l1_w = {};
  }

  // (c) Mid-drain HIGH preempts L0 at pass boundary (`preemptions == 1`).
  {
    PipeReads l0{1, 8, 64, kx::IoPriority::LOW};
    AlignedBuffer h_dst{block};
    TestRequest high{file_obj, std::vector<kx::ByteRange>{{0, block}}, h_dst.data()};
    TestReactor reactor{/*slices_per_pass=*/4, /*low_service_interval=*/0};
    auto l0_w = l0.enqueue_on(reactor.get());
    ASSERT_TRUE(waiting_with_depth(reactor.get(), 4));
    high.enqueue_on(reactor.get());
    auto const h_res = high.wait(std::chrono::seconds{5});
    ASSERT_TRUE(h_res && h_res->ok);
    EXPECT_EQ(reactor.get().take_gauges().preemptions, 1U);
    l0_w = kd::FileDescriptor{};
  }

  // (d) PA-2: stopping in-progress L1 while unstarted L2 remains yields `preemptions == 0`,
  //     whereas leaving L1 active yields `preemptions == 1`.
  for (bool const stop_l1 : {false, true}) {
    SCOPED_TRACE(stop_l1);
    AlignedBuffer l1_dst{2 * block};
    AlignedBuffer l2_dst{2 * block};
    AlignedBuffer h_dst{block};
    WorkerPlug l1_plug;
    TestRequest l1{
      file_obj,
      {{kx::ByteRange{0, block}, l1_dst.data()}, {kx::ByteRange{0, block}, l1_dst.data() + block}},
      kx::IoPriority::LOW,
      &l1_plug};
    TestRequest l2{
      file_obj,
      {{kx::ByteRange{0, block}, l2_dst.data()}, {kx::ByteRange{0, block}, l2_dst.data() + block}},
      kx::IoPriority::LOW};
    TestRequest high{file_obj, std::vector<kx::ByteRange>{{0, block}}, h_dst.data()};
    TestReactor reactor{/*slices_per_pass=*/1, /*low_service_interval=*/0};
    kvikio::detail::ScopeExit release_plug([&] { l1_plug.release(); });
    l1.enqueue_on(reactor.get());
    ASSERT_TRUE(l1_plug.wait_held(1));
    l2.enqueue_on(reactor.get());
    if (stop_l1) { l1.stop(); }
    high.enqueue_on(reactor.get());
    l1_plug.release();
    auto const h_res  = high.wait(std::chrono::seconds{5});
    auto const l1_res = l1.wait(std::chrono::seconds{5});
    auto const l2_res = l2.wait(std::chrono::seconds{5});
    ASSERT_TRUE(h_res && h_res->ok);
    ASSERT_TRUE(l1_res && (stop_l1 ? l1_res->stopped : l1_res->ok));
    ASSERT_TRUE(l2_res && l2_res->ok);
    EXPECT_EQ(reactor.get().take_gauges().preemptions, stop_l1 ? 0U : 1U);
  }

  // (e) PA-11: on the HIGH queue, `slices_per_pass=0` and `64` both rotate H1 after 64 ops so
  //     slot 65 goes to H2.
  for (std::size_t const spp : {std::size_t{0}, std::size_t{64}}) {
    SCOPED_TRACE(spp);
    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads h1{1, 70, 64, kx::IoPriority::HIGH};
    PipeReads h2{1, 1, 96, kx::IoPriority::HIGH};
    TestReactor reactor{spp};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto const base_bytes = reactor.get().take_gauges().bytes_submitted;
    auto h1_w             = h1.enqueue_on(reactor.get());
    auto h2_w             = h2.enqueue_on(reactor.get());
    plug.release();

    ASSERT_TRUE(waiting_with_depth(reactor.get(), slots));
    auto before = reactor.get().take_gauges().bytes_submitted;
    EXPECT_EQ(before - base_bytes, slots * 64U);
    std::vector<std::uint8_t> const one_h1(64, 0x44);
    ASSERT_TRUE(write_all_nonblocking(h1_w.get(), one_h1));
    EXPECT_EQ(wait_bytes_delta(reactor.get(), before), 96U);
    h1_w = {};
    h2_w = {};
  }
}

TEST_F(ReactorTest, cancelling_blocking_head_unblocks_waiting_low_without_unrelated_io)
{
  PatternFile const file{block};
  auto const file_obj = open(file);

  auto verify_pure_wake_leaves_depth_unchanged =
    [](kd::IoUringReactor& reactor, ReactorWrapHook& hook, std::size_t expected_depth) {
      auto const before_bytes = reactor.take_gauges().bytes_submitted;
      std::uint32_t peak      = 0;
      // Two pure wakes ensure any stale startup eventfd count is flushed by wake #1 so wake #2
      // deterministically traverses eventfd -> wait_cqe() -> cancel_stopped_work() -> re-sleep.
      for (int i = 0; i < 2; ++i) {
        auto const [before_calls, before_returns] = wait_in_submit_and_wait(reactor, hook);
        reactor.wake();
        ASSERT_TRUE(eventually([&] {
          auto const g       = reactor.take_gauges();
          peak               = std::max(peak, g.max_inflight_ops);
          auto const calls   = hook.submit_and_wait_calls.load(std::memory_order_acquire);
          auto const returns = hook.submit_and_wait_returns.load(std::memory_order_acquire);
          return g.sleeping && calls > before_calls && returns > before_returns && calls > returns;
        }));
      }
      EXPECT_LE(peak, expected_depth);
      EXPECT_EQ(reactor.take_gauges().bytes_submitted, before_bytes);
    };

  // (a) PA-7: `spp=1`, 2-slice slow pipe H + 1-slice file L arrive together; stopping H unblocks
  //     L immediately while H's in-flight pipe op remains pending.
  {
    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads high{1, 2, 64, kx::IoPriority::HIGH};
    AlignedBuffer l_dst{block};
    TestRequest low{
      file_obj, std::vector<kx::ByteRange>{{0, block}}, l_dst.data(), kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/1, /*low_service_interval=*/0};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto h_w = high.enqueue_on(reactor.get());
    low.enqueue_on(reactor.get());
    plug.release();

    ASSERT_TRUE(waiting_with_depth(reactor.get(), 1));
    EXPECT_FALSE(low.wait(std::chrono::seconds{0}).has_value());

    high.requests.front().stop();
    auto const l_res = low.wait(std::chrono::seconds{5});
    ASSERT_TRUE(l_res && l_res->ok && l_res->bytes == block);
    EXPECT_TRUE(kvikio::test::holds_pattern(l_dst.data(), 0, block));
    EXPECT_EQ(high.requests.front().tasks_remaining(), 1U);

    std::vector<std::uint8_t> const h_msg(64, 0x77);
    ASSERT_TRUE(write_all_nonblocking(h_w.get(), h_msg));
    auto const h_res = high.requests.front().wait(std::chrono::seconds{5});
    ASSERT_TRUE(h_res && h_res->stopped);
  }

  // (b) PERF-1: no HIGH, `spp=1`, 2-slice slow pipe L0 + 1-slice file L1; pure wake() preserves
  //     `_low_pass_blocker`, then stopping L0 unblocks L1 immediately while L0 stays in flight.
  {
    ReactorWrapHook hook;
    wrap_hook.store(&hook, std::memory_order_release);
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });

    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads l0{1, 2, 64, kx::IoPriority::LOW};
    AlignedBuffer l1_dst{block};
    TestRequest l1{
      file_obj, std::vector<kx::ByteRange>{{0, block}}, l1_dst.data(), kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/1, /*low_service_interval=*/4};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto l0_w = l0.enqueue_on(reactor.get());
    l1.enqueue_on(reactor.get());
    plug.release();

    ASSERT_TRUE(waiting_with_depth(reactor.get(), 1));
    verify_pure_wake_leaves_depth_unchanged(reactor.get(), hook, 1);
    EXPECT_FALSE(l1.wait(std::chrono::seconds{0}).has_value());

    l0.requests.front().stop();
    auto const l1_res = l1.wait(std::chrono::seconds{5});
    ASSERT_TRUE(l1_res && l1_res->ok && l1_res->bytes == block);
    EXPECT_TRUE(kvikio::test::holds_pattern(l1_dst.data(), 0, block));
    EXPECT_EQ(l0.requests.front().tasks_remaining(), 1U);

    std::vector<std::uint8_t> const l0_msg(64, 0x88);
    ASSERT_TRUE(write_all_nonblocking(l0_w.get(), l0_msg));
    auto const l0_res = l0.requests.front().wait(std::chrono::seconds{5});
    ASSERT_TRUE(l0_res && l0_res->stopped);
  }

  // (c) SP-03: `spp=1, interval=1`, H1/H2/L0 (2-slice slow pipes) + L1 (file). Pass 1 submits
  //     H1 -> L0 -> H2 (leaving next grant due while L0 blocks L1). Pure wake() keeps depth 3;
  //     stopping L0 immediately runs L1 with `low_service_grants == 2` while all pipes stay
  //     blocked.
  {
    ReactorWrapHook hook;
    wrap_hook.store(&hook, std::memory_order_release);
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });

    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads h1{1, 2, 64, kx::IoPriority::HIGH};
    PipeReads h2{1, 2, 64, kx::IoPriority::HIGH};
    PipeReads l0{1, 2, 64, kx::IoPriority::LOW};
    AlignedBuffer l1_dst{block};
    TestRequest l1{
      file_obj, std::vector<kx::ByteRange>{{0, block}}, l1_dst.data(), kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/1, /*low_service_interval=*/1};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto h1_w = h1.enqueue_on(reactor.get());
    auto h2_w = h2.enqueue_on(reactor.get());
    auto l0_w = l0.enqueue_on(reactor.get());
    l1.enqueue_on(reactor.get());
    plug.release();

    ASSERT_TRUE(waiting_with_depth(reactor.get(), 3));
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    verify_pure_wake_leaves_depth_unchanged(reactor.get(), hook, 3);
    EXPECT_FALSE(l1.wait(std::chrono::seconds{0}).has_value());

    l0.requests.front().stop();
    auto const l1_res = l1.wait(std::chrono::seconds{5});
    ASSERT_TRUE(l1_res && l1_res->ok && l1_res->bytes == block);
    EXPECT_TRUE(kvikio::test::holds_pattern(l1_dst.data(), 0, block));
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 2U);
    EXPECT_EQ(l0.requests.front().tasks_remaining(), 1U);

    h1_w = {};
    h2_w = {};
    l0_w = {};
  }

  // (d1) Negative: `interval=0` with remaining HIGH, pure wake(), and cancelling unrelated tail
  //      must not expand H1's second slice or unblock L0.
  {
    ReactorWrapHook hook;
    wrap_hook.store(&hook, std::memory_order_release);
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });

    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads h1{1, 2, 64, kx::IoPriority::HIGH};
    PipeReads h2{1, 2, 64, kx::IoPriority::HIGH};
    AlignedBuffer l0_dst{block};
    AlignedBuffer tail_dst{block};
    TestRequest l0{
      file_obj, std::vector<kx::ByteRange>{{0, block}}, l0_dst.data(), kx::IoPriority::LOW};
    TestRequest l_tail{
      file_obj, std::vector<kx::ByteRange>{{0, block}}, tail_dst.data(), kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/1, /*low_service_interval=*/0};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto h1_w = h1.enqueue_on(reactor.get());
    auto h2_w = h2.enqueue_on(reactor.get());
    l0.enqueue_on(reactor.get());
    l_tail.enqueue_on(reactor.get());
    plug.release();

    ASSERT_TRUE(waiting_with_depth(reactor.get(), 2));
    verify_pure_wake_leaves_depth_unchanged(reactor.get(), hook, 2);

    auto const d1_bytes = reactor.get().take_gauges().bytes_submitted;
    l_tail.stop();
    auto const tail_res = l_tail.wait(std::chrono::seconds{5});
    ASSERT_TRUE(tail_res && tail_res->stopped);
    wait_in_submit_and_wait(reactor.get(), hook);
    EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 2U);
    EXPECT_EQ(reactor.get().take_gauges().bytes_submitted, d1_bytes);
    EXPECT_FALSE(l0.wait(std::chrono::seconds{0}).has_value());

    h2.requests.front().stop();
    // Observe the cancellation before sampling sleep, which could otherwise be the prior wait.
    ASSERT_TRUE(eventually([&] { return h2.requests.front().tasks_remaining() == 1U; }));
    wait_in_submit_and_wait(reactor.get(), hook);
    EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 2U);
    EXPECT_EQ(reactor.get().take_gauges().bytes_submitted, d1_bytes);
    EXPECT_FALSE(l0.wait(std::chrono::seconds{0}).has_value());

    h1_w = {};
    h2_w = {};
  }

  // (d2) Negative: nonzero `interval=4` with `_high_turns_over_low < interval`; cancelling
  //      `_low_pass_blocker` L0 must not re-enable expansion for already-expanded H5 or run L1.
  {
    ReactorWrapHook hook;
    wrap_hook.store(&hook, std::memory_order_release);
    kvikio::detail::ScopeExit reset_hook(
      [] { wrap_hook.store(nullptr, std::memory_order_release); });

    WorkerPlug plug;
    AlignedBuffer plug_dst{block};
    TestRequest plugged{file_obj,
                        std::vector<kx::ByteRange>{{0, block}},
                        plug_dst.data(),
                        kx::IoPriority::HIGH,
                        &plug};
    PipeReads h14{4, 1, 64, kx::IoPriority::HIGH};
    PipeReads h5{1, 2, 64, kx::IoPriority::HIGH};
    PipeReads l0{1, 2, 64, kx::IoPriority::LOW};
    AlignedBuffer l1_dst{block};
    TestRequest l1{
      file_obj, std::vector<kx::ByteRange>{{0, block}}, l1_dst.data(), kx::IoPriority::LOW};
    TestReactor reactor{/*slices_per_pass=*/1, /*low_service_interval=*/4};
    kvikio::detail::ScopeExit release_plug([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    ASSERT_TRUE(plug.wait_held(1));
    auto h14_w = h14.enqueue_on(reactor.get());
    auto h5_w  = h5.enqueue_on(reactor.get());
    auto l0_w  = l0.enqueue_on(reactor.get());
    l1.enqueue_on(reactor.get());
    plug.release();

    // Pass 1: H1..H4 -> trigger_grant L0 -> H5 (`_high_turns_over_low == 1 < 4`).
    ASSERT_TRUE(waiting_with_depth(reactor.get(), 6));
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);
    verify_pure_wake_leaves_depth_unchanged(reactor.get(), hook, 6);

    auto const d2_bytes = reactor.get().take_gauges().bytes_submitted;
    l0.requests.front().stop();
    ASSERT_TRUE(eventually([&] { return l0.requests.front().tasks_remaining() == 1U; }));
    wait_in_submit_and_wait(reactor.get(), hook);
    EXPECT_LE(reactor.get().take_gauges().max_inflight_ops, 6U);
    EXPECT_EQ(reactor.get().take_gauges().bytes_submitted, d2_bytes);
    EXPECT_FALSE(l1.wait(std::chrono::seconds{0}).has_value());
    EXPECT_EQ(reactor.get().take_gauges().low_service_grants, 1U);

    h14_w = {};
    h5_w  = {};
    l0_w  = {};
  }
}

TEST(IoContextLoggingTest, results_are_the_same_with_logging_on_and_off)
{
#ifndef KVIKIO_IO_URING_FOUND
  GTEST_SKIP() << "KvikIO was built without io_uring";
#endif
  if (!kvikio::test::in_child_process()) {
    KVIKIO_SKIP_WITHOUT_IO_URING();
    kvikio::test::TempDir dir;
    auto const run = [&](std::string const& name, std::string const& level) {
      auto const summary = (dir.path() / (name + ".summary")).string();
      auto const log     = (dir.path() / (name + ".log")).string();
      EXPECT_EQ(kvikio::test::run_current_test_in_child({"KVIKIO_LOG_LEVEL=" + level,
                                                         "KVIKIO_LOG_FILE=" + log,
                                                         "KVIKIO_TEST_SUMMARY=" + summary}),
                0);
      std::ifstream in(summary);
      std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      std::ifstream log_in(log);
      std::string logged((std::istreambuf_iterator<char>(log_in)),
                         std::istreambuf_iterator<char>());
      return std::pair{text, logged};
    };
    auto const [on, on_log]   = run("on", "TRACE");
    auto const [off, off_log] = run("off", "OFF");
    EXPECT_FALSE(on.empty());
    EXPECT_EQ(on, off);
    // Runtime TRACE cannot enable an error message compiled out of the reactor.
    EXPECT_EQ(on_log.find("cannot set up its io_uring") != std::string::npos,
              KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_ERROR)
      << on_log;
    EXPECT_TRUE(off_log.empty());
    return;
  }

  std::ostringstream summary;
  // A ring that cannot be set up: the construction fails the same way, logged or not.
  kd::set_ring_setup_failure_for_testing(ENOMEM);
  try {
    kx::IoContext context;
  } catch (std::system_error const& e) {
    summary << "ctor: " << e.code().value() << " " << e.what() << "\n";
  }
  kd::set_ring_setup_failure_for_testing(0);

  // A close with work in flight: every read still reaches a terminal state, logged or not.
  {
    PatternFile const file{8 << 20};
    AlignedBuffer buffer{8 << 20};
    kx::IoContext context;
    auto const object = context.open(file.path());
    std::vector<kvikio::test::Started<kx::BytesSender>> reads;
    for (std::size_t i = 0; i < 128; ++i) {
      reads.push_back(
        kvikio::test::start(context.read(object, {{i * 65536, 65536}, buffer.data() + i * 65536})));
    }
    auto const closed    = kvikio::test::wait_for(context.close());
    std::size_t terminal = 0;
    for (auto& read : reads) {
      auto const& result = read.wait(std::chrono::milliseconds{0});
      terminal += (result.succeeded() || result.stopped()) ? 1 : 0;
    }
    summary << "close: " << closed.succeeded() << " terminal: " << terminal << "\n";
  }
  std::ofstream out(std::getenv("KVIKIO_TEST_SUMMARY"));
  out << summary.str();
}
