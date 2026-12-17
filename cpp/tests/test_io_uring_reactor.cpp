/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box tests for the io_uring reactor (planning, scheduling, priority, and direct I/O
// alignment).

#include <fcntl.h>
#include <poll.h>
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
    reactor.enqueue(&_node);
  }

  [[nodiscard]] std::optional<Settled> wait(std::chrono::seconds timeout = std::chrono::seconds{30})
  {
    if (_future.wait_for(timeout) != std::future_status::ready) return std::nullopt;
    return _future.get();
  }

  void stop() noexcept { request_stop(); }

 protected:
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
  bool _enqueued{false};
  std::promise<Settled> _promise;
  std::future<Settled> _future;
  Callback _callback;
};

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
    EXPECT_TRUE(res && res->ok && res->bytes == expected);
    for (auto const& r : ranges) {
      EXPECT_TRUE(kvikio::test::holds_pattern(dst.data() + r.offset, r.offset, r.size));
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
  constexpr std::size_t n_low  = 8;
  constexpr std::size_t n_high = 48;
  PatternFile const file{(n_low + 8) * stride};
  auto const all = slice_ranges(n_low + 8, stride, false);
  std::vector<kx::ByteRange> const low_ranges(all.begin(), all.begin() + n_low);
  std::vector<kx::ByteRange> const high_ranges(all.begin() + n_low, all.end());
  auto const object = open(file);

  // 1. High preempts an active low request and both complete cleanly.
  {
    PatternFile const big{256 * stride};
    auto const ranges = slice_ranges(256, stride, false);
    AlignedBuffer low_dst{256 * stride};
    AlignedBuffer high_dst{256 * stride};
    TestRequest low{open(big), ranges, low_dst.data(), kx::IoPriority::LOW};
    TestRequest high{open(big), std::vector<kx::ByteRange>{ranges.back()}, high_dst.data()};
    TestReactor reactor{1};
    low.enqueue_on(reactor.get());
    ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
    high.enqueue_on(reactor.get());
    auto const h = high.wait();
    auto const l = low.wait();
    ASSERT_TRUE(h && h->ok && l && l->ok);
    EXPECT_GE(reactor.get().take_gauges().preemptions, 1);
  }

  // 2. Bounded low service (interval=4) grants turns under a high backlog; interval=0 stays strict.
  auto race_backlog = [&](std::size_t interval) {
    AlignedBuffer low_dst{(n_low + 8) * stride};
    AlignedBuffer high_dsts{n_high * 8 * stride};
    AlignedBuffer plug_dst{block};
    std::atomic<std::size_t> highs_done{0};
    std::atomic<std::size_t> highs_before_low{0};
    WorkerPlug plug;
    TestRequest plugged{
      object, std::vector<kx::ByteRange>{{0, block}}, plug_dst.data(), kx::IoPriority::HIGH, &plug};
    std::vector<std::unique_ptr<TestRequest>> highs;
    for (std::size_t i = 0; i < n_high; ++i) {
      std::vector<std::pair<kx::ByteRange, std::uint8_t*>> targets;
      auto* const base = high_dsts.data() + i * 8 * stride;
      for (std::size_t s = 0; s < high_ranges.size(); ++s) {
        targets.emplace_back(high_ranges[s], base + s * stride);
      }
      highs.push_back(std::make_unique<TestRequest>(object, targets));
      highs.back()->on_settled([&](Settled const&) { highs_done.fetch_add(1); });
    }
    TestRequest low{object, low_ranges, low_dst.data(), kx::IoPriority::LOW};
    low.on_settled([&](Settled const&) { highs_before_low.store(highs_done.load()); });
    TestReactor reactor{1, interval};
    kvikio::detail::ScopeExit release([&] { plug.release(); });
    plugged.enqueue_on(reactor.get());
    EXPECT_TRUE(plug.wait_held(1));
    for (auto& h : highs) {
      h->enqueue_on(reactor.get());
    }
    low.enqueue_on(reactor.get());
    plug.release();
    auto const l = low.wait();
    EXPECT_TRUE(l && l->ok);
    EXPECT_TRUE(eventually([&] { return highs_done.load() == n_high; }, std::chrono::seconds{30}));
    return std::pair{highs_before_low.load(), reactor.get().take_gauges().low_service_grants};
  };

  auto const [bounded_highs, bounded_grants] = race_backlog(4);
  EXPECT_GE(bounded_grants, 1);
  EXPECT_LT(bounded_highs, n_high);
  auto const [strict_highs, strict_grants] = race_backlog(0);
  EXPECT_EQ(strict_grants, 0);
  EXPECT_GE(strict_highs, n_high / 2);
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
    TestRequest low{object, ranges, low_dst.data(), kx::IoPriority::LOW};
    TestRequest high{object, ranges, high_dst.data()};
    TestReactor reactor{1, /*low_service_interval=*/0};
    low.enqueue_on(reactor.get());
    ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
    high.enqueue_on(reactor.get());
    ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().preemptions != 0; }));
    low.stop();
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
    TestRequest low{object, ranges, low_dst.data(), kx::IoPriority::LOW};
    TestRequest high{object, ranges, high_dst.data()};
    TestReactor reactor{1, /*low_service_interval=*/0};
    low.enqueue_on(reactor.get());
    ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().requests_started != 0; }));
    high.enqueue_on(reactor.get());
    ASSERT_TRUE(eventually([&] { return reactor.get().take_gauges().preemptions != 0; }));
    reactor.get().shutdown();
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
  EXPECT_TRUE(settled.has_value() && settled->ok);
  EXPECT_TRUE(kvikio::test::holds_pattern(buffer.data(), block, block));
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
  for (std::size_t const cap : {std::size_t{0}, std::size_t{2 * block}, std::size_t{3000}}) {
    SCOPED_TRACE(cap);
    AlignedBuffer buf{5 * block, 0xEE};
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
    EXPECT_EQ(gauges.direct_fallbacks, cap == 3000 ? 1U : 0U);
    EXPECT_TRUE(kvikio::test::holds_pattern(buf.data(), 0, total));
    std::size_t const guard_start = cap == 3000 ? total : 4 * block;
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
  if (!drain_fault) return __real_io_uring_submit(ring);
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
  return __real_io_uring_submit_and_wait(ring, count);
}

extern "C" int __real_io_uring_register_sync_cancel(io_uring*, io_uring_sync_cancel_reg*);
extern "C" int __wrap_io_uring_register_sync_cancel(io_uring* ring, io_uring_sync_cancel_reg* arg)
{
  if (!drain_fault) return __real_io_uring_register_sync_cancel(ring, arg);
  ++drain_fault->cancels;
  return drain_fault->accept == 1 ? -EOPNOTSUPP : 0;
}

extern "C" int __real_io_uring_get_events(io_uring*);
extern "C" int __wrap_io_uring_get_events(io_uring* ring)
{
  if (drain_fault && drain_fault->submits != 0 && !drain_fault->recovered.load()) {
    return ++drain_fault->enters == 1 ? -EAGAIN : -EBADF;
  }
  return __real_io_uring_get_events(ring);
}

}  // namespace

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
  // Hold `_inflight == 1` with a blocked pipe read and verify sequential new HIGH reads wake the
  // worker immediately via eventfd instead of waiting on a 20 ms poll timeout.
  PipeReads slow_pipe{1, 1};
  PatternFile const fast_file{block};
  auto const fast_obj = open(fast_file);
  AlignedBuffer fast_dst{block};
  std::optional<TestRequest> fast_req;

  TestReactor reactor{/*slices_per_pass=*/4};
  auto write_end = slow_pipe.enqueue_on(reactor.get());
  ASSERT_TRUE(waiting_with_depth(reactor.get(), 1));

  // 5 sequential fast reads while the slow pipe op stays in-flight would take >= 100 ms under a
  // 20 ms poll interval; with eventfd wakeup they complete in a few milliseconds.
  auto const started = std::chrono::steady_clock::now();
  for (int round = 0; round < 5; ++round) {
    fast_req.emplace(fast_obj, std::vector<kx::ByteRange>{{0, block}}, fast_dst.data());
    fast_req->enqueue_on(reactor.get());
    auto const res = fast_req->wait(std::chrono::seconds{5});
    ASSERT_TRUE(res && res->ok);
    EXPECT_TRUE(kvikio::test::holds_pattern(fast_dst.data(), 0, block));
  }
  auto const elapsed = std::chrono::steady_clock::now() - started;
  EXPECT_LT(elapsed, std::chrono::milliseconds{60});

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
  reactor.get().wake();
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
      reactor.get().wake();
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
