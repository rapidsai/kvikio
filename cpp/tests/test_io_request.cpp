/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Concurrency stress tests for lock-free `RequestCore` and inline SBO `ReadOp` state transitions,
// `stop_token` cancellation races, and concurrent `on_chunk_ready` push callbacks. Runs without
// io_uring so weak-memory-model platforms (aarch64) and sanitizers (TSan) exercise every race
// window directly.

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/intrusive_mpsc_queue.hpp"
#include "experimental/object.hpp"
#include "experimental/read_request.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"
#include "utils/io_test_utils.hpp"

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

namespace {

constexpr auto wait_timeout = std::chrono::seconds{10};

class DummyObject final : public kd::ObjectImpl {
 public:
  explicit DummyObject(std::size_t bytes) : ObjectImpl{Kind::LOCAL_FILE, "dummy"}, _size{bytes} {}
  [[nodiscard]] std::size_t size() const noexcept override { return _size; }
  [[nodiscard]] bool writable() const noexcept override { return false; }
  [[nodiscard]] std::string_view identity() const noexcept override { return {}; }

 private:
  std::size_t _size;
};

/// Captures the submitted request state without spawning threads so tests drive concurrent
/// completions directly from barrier-synchronized worker threads.
class CaptureTransport final : public kd::Transport {
 public:
  [[nodiscard]] bool accepts(kd::ObjectImpl const&) const noexcept override { return true; }
  [[nodiscard]] bool supports_device_reads(int device_id) const noexcept override
  {
    if (!device_reads_supported) { return false; }
    if (rejected_device_id >= 0 && device_id == rejected_device_id) { return false; }
    return true;
  }
  [[nodiscard]] std::size_t max_contiguous_read_op_bytes() const noexcept override
  {
    return max_op_bytes;
  }
  [[nodiscard]] std::shared_ptr<kd::ObjectImpl const> open(std::string_view,
                                                           kx::OpenOptions const&) override
  {
    throw std::logic_error("unused");
  }
  void submit(kd::RequestCore& owner,
              kd::ObjectImpl const&,
              kd::SliceObserver* observer,
              std::span<kx::ReadSlice const> slices,
              std::size_t total_bytes,
              std::size_t non_empty_slices,
              kx::IoPriority,
              std::span<kd::RequestNode>,
              int device_id,
              CUstream stream,
              bool has_device_target) override
  {
    if (throw_on_submit) {
      throw std::system_error(EIO, std::generic_category(), "injected submit failure");
    }
    ++submit_count;
    last_owner             = &owner;
    last_observer          = observer;
    last_slices            = slices;
    last_total_bytes       = total_bytes;
    last_device_id         = device_id;
    last_stream            = stream;
    last_has_device_target = has_device_target;
    owner.set_initial_tasks(non_empty_slices);
  }
  void wake() noexcept override { ++wake_count; }
  void request_stop() noexcept override {}
  void join() noexcept override {}
  [[nodiscard]] bool on_worker_thread() const noexcept override { return false; }

  std::size_t max_op_bytes{kd::max_contiguous_read_op_bytes};
  bool device_reads_supported{false};
  int rejected_device_id{-1};
  bool throw_on_submit{false};
  std::size_t submit_count{0};
  std::atomic<std::size_t> wake_count{0};
  kd::RequestCore* last_owner{nullptr};
  kd::SliceObserver* last_observer{nullptr};
  std::span<kx::ReadSlice const> last_slices{};
  std::size_t last_total_bytes{0};
  int last_device_id{-1};
  CUstream last_stream{nullptr};
  bool last_has_device_target{false};
};

/// Minimal mutex-free waiter so weak-memory ordering relies purely on `ReadOp`'s atomics.
template <class T>
struct SpinWaiter : kd::Waiter<T> {
  std::atomic<int> notifications{0};

  SpinWaiter() noexcept { this->notify = &SpinWaiter::on_notify; }

  static void on_notify(kd::WaiterBase* base) noexcept
  {
    auto& self = static_cast<SpinWaiter&>(static_cast<kd::Waiter<T>&>(*base));
    self.notifications.fetch_add(1, std::memory_order_release);
  }

  [[nodiscard]] bool wait_once(std::chrono::milliseconds timeout = wait_timeout) const noexcept
  {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (notifications.load(std::memory_order_acquire) == 0) {
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::yield();
    }
    return true;
  }
};

/// RAII holder owning an inline SBO `ReadOp` directly inside aligned storage.
struct InlineReadHolder {
  alignas(std::max_align_t) std::byte storage[kd::bytes_inline_op_size];
  kd::InlineOp* op{nullptr};

  explicit InlineReadHolder(kd::BytesRequestDesc&& desc) noexcept
  {
    auto* const fn = desc.emplace.value;
    op             = fn(std::move(desc), storage, sizeof(storage));
  }
  ~InlineReadHolder() noexcept
  {
    if (op != nullptr) { op->destroy(); }
  }
  InlineReadHolder(InlineReadHolder const&)            = delete;
  InlineReadHolder& operator=(InlineReadHolder const&) = delete;
};

[[nodiscard]] std::uint64_t payload_word(std::size_t round,
                                         std::size_t chunk_id,
                                         std::size_t word_index) noexcept
{
  return (static_cast<std::uint64_t>(round + 1) << 32) ^
         (static_cast<std::uint64_t>(chunk_id + 1) * 0x9E3779B97F4A7C15ULL) ^
         static_cast<std::uint64_t>(word_index);
}

void write_payload(void* data, std::size_t words, std::size_t round, std::size_t chunk_id) noexcept
{
  auto* out = static_cast<std::uint64_t*>(data);
  for (std::size_t i = 0; i < words; ++i) {
    out[i] = payload_word(round, chunk_id, i);
  }
}

[[nodiscard]] bool verify_payload(void const* data,
                                  std::size_t words,
                                  std::size_t round,
                                  std::size_t chunk_id) noexcept
{
  auto const* in = static_cast<std::uint64_t const*>(data);
  for (std::size_t i = 0; i < words; ++i) {
    if (in[i] != payload_word(round, chunk_id, i)) return false;
  }
  return true;
}

[[nodiscard]] std::error_code extract_error_code(std::exception_ptr const& error)
{
  if (error == nullptr) return {};
  try {
    std::rethrow_exception(error);
  } catch (std::system_error const& e) {
    return e.code();
  } catch (...) {
  }
  return {};
}

}  // namespace

TEST(IoRequestConcurrencyTest, concurrent_push_callback_preserves_every_chunk_before_completion)
{
  constexpr std::size_t num_rounds      = 1000;
  constexpr std::size_t num_producers   = 4;
  constexpr std::size_t scatter_chunks  = 8;
  constexpr std::size_t words_per_chunk = 8;
  constexpr std::size_t bytes_per_chunk = words_per_chunk * sizeof(std::uint64_t);
  constexpr std::size_t total_chunks    = 2 + 2 * scatter_chunks;
  constexpr std::size_t total_bytes     = total_chunks * bytes_per_chunk;
  auto const object                     = std::make_shared<DummyObject>(total_bytes);

  std::vector<std::uint64_t> buffers(total_chunks * words_per_chunk, 0);
  std::vector<kx::HostChunk> scatter_a(scatter_chunks);
  std::vector<kx::HostChunk> scatter_b(scatter_chunks);
  std::vector<kx::ReadSlice> slices(num_producers);

  // Slice 0: contiguous (id 0). Slice 1: 8 scatter chunks (ids 1..8).
  // Slice 2: contiguous (id 9). Slice 3: 8 scatter chunks (ids 10..17).
  slices[0] = kx::ReadSlice{{0, bytes_per_chunk}, buffers.data(), {}, {}, 0};
  for (std::size_t i = 0; i < scatter_chunks; ++i) {
    auto const id = 1 + i;
    scatter_a[i]  = kx::HostChunk{
       {id * bytes_per_chunk, bytes_per_chunk}, buffers.data() + id * words_per_chunk, id};
  }
  slices[1] =
    kx::ReadSlice{{bytes_per_chunk, scatter_chunks * bytes_per_chunk}, nullptr, scatter_a, {}, 0};
  auto const slice2_id = 1 + scatter_chunks;
  slices[2]            = kx::ReadSlice{{slice2_id * bytes_per_chunk, bytes_per_chunk},
                            buffers.data() + slice2_id * words_per_chunk,
                                       {},
                                       {},
                            slice2_id};
  for (std::size_t i = 0; i < scatter_chunks; ++i) {
    auto const id = slice2_id + 1 + i;
    scatter_b[i]  = kx::HostChunk{
       {id * bytes_per_chunk, bytes_per_chunk}, buffers.data() + id * words_per_chunk, id};
  }
  slices[3] = kx::ReadSlice{{(slice2_id + 1) * bytes_per_chunk, scatter_chunks * bytes_per_chunk},
                            nullptr,
                            scatter_b,
                            {},
                            0};

  struct CallbackState {
    std::array<std::atomic<int>, total_chunks> counts{};
    std::atomic<std::size_t> bad_payloads{0};
    std::size_t round{0};

    static void invoke(std::span<kx::ReadyChunk const> ready, void* user) noexcept
    {
      auto* self = static_cast<CallbackState*>(user);
      for (auto const& chunk : ready) {
        if (chunk.id >= total_chunks ||
            chunk.range != (kx::ByteRange{chunk.id * bytes_per_chunk, bytes_per_chunk}) ||
            !verify_payload(chunk.data, words_per_chunk, self->round, chunk.id)) {
          self->bad_payloads.fetch_add(1, std::memory_order_relaxed);
        } else {
          self->counts[chunk.id].fetch_add(1, std::memory_order_relaxed);
        }
      }
    }
  };

  CaptureTransport transport;
  CallbackState callback_state;
  kd::RequestCore* request    = nullptr;
  kd::SliceObserver* observer = nullptr;
  std::span<kx::ReadSlice const> active_slices;
  std::size_t current_round = 0;
  bool stop_early           = false;

  std::barrier start_barrier{static_cast<std::ptrdiff_t>(num_producers + 1)};
  std::barrier end_barrier{static_cast<std::ptrdiff_t>(num_producers + 1)};

  std::vector<std::thread> producers;
  producers.reserve(num_producers);
  for (std::size_t worker = 0; worker < num_producers; ++worker) {
    producers.emplace_back([&, worker] {
      for (std::size_t round = 0; round < num_rounds; ++round) {
        start_barrier.arrive_and_wait();
        auto const& slice = active_slices[worker];
        if (slice.host_chunks.empty()) {
          write_payload(slice.host_buffer, words_per_chunk, current_round, slice.id);
          observer->on_slice_progress(worker, slice, slice.range, {}, true);
        } else {
          for (auto const& chunk : slice.host_chunks) {
            write_payload(chunk.data, words_per_chunk, current_round, chunk.id);
          }
          observer->on_slice_progress(
            worker, slice, slice.range, kd::ChunkRange{0, scatter_chunks}, true);
        }
        request->on_complete();
        end_barrier.arrive_and_wait();
        if (stop_early) { break; }
      }
    });
  }

  struct Failure {
    std::size_t round{0};
    bool timed_out{false};
    int notifications{0};
    kd::Outcome result{kd::Outcome::PENDING};
    std::optional<std::size_t> value{};
    std::size_t bad_payloads{0};
    std::optional<std::pair<std::size_t, int>> chunk_mismatch{};
  };
  std::optional<Failure> first_failure;

  for (std::size_t round = 0; round < num_rounds; ++round) {
    current_round        = round;
    callback_state.round = round;
    std::fill(buffers.begin(), buffers.end(), 0);
    for (auto& count : callback_state.counts) {
      count.store(0, std::memory_order_relaxed);
    }

    auto desc =
      kd::prepare_read_desc(transport,
                            nullptr,
                            object,
                            slices,
                            false,
                            kx::IoPriority::HIGH,
                            kx::ReadyChunkCallback{&CallbackState::invoke, &callback_state});
    InlineReadHolder holder{std::move(desc)};

    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    request       = transport.last_owner;
    observer      = transport.last_observer;
    active_slices = transport.last_slices;

    start_barrier.arrive_and_wait();

    if (first_failure.has_value()) {
      stop_early = true;
    } else if (!waiter.wait_once()) {
      Failure fail{};
      fail.round     = round;
      fail.timed_out = true;
      first_failure.emplace(fail);
      stop_early = true;
    } else {
      auto const notifications = waiter.notifications.load(std::memory_order_acquire);
      auto const result        = waiter.result;
      auto const value         = waiter.value;
      auto const bad_payloads  = callback_state.bad_payloads.load(std::memory_order_relaxed);
      std::optional<std::pair<std::size_t, int>> chunk_mismatch;
      for (std::size_t i = 0; i < total_chunks; ++i) {
        auto const count = callback_state.counts[i].load(std::memory_order_relaxed);
        if (count != 1) {
          chunk_mismatch.emplace(i, count);
          break;
        }
      }
      if (notifications != 1 || result != kd::Outcome::VALUE || !value.has_value() ||
          *value != total_bytes || bad_payloads != 0 || chunk_mismatch.has_value()) {
        Failure fail{};
        fail.round          = round;
        fail.notifications  = notifications;
        fail.result         = result;
        fail.value          = value;
        fail.bad_payloads   = bad_payloads;
        fail.chunk_mismatch = chunk_mismatch;
        first_failure.emplace(fail);
        stop_early = true;
      }
    }

    end_barrier.arrive_and_wait();
    if (stop_early) { break; }

    auto const final_notifications = waiter.notifications.load(std::memory_order_acquire);
    if (final_notifications != 1) {
      Failure fail{};
      fail.round         = round;
      fail.notifications = final_notifications;
      fail.result        = waiter.result;
      fail.value         = waiter.value;
      first_failure.emplace(fail);
    }
  }

  for (auto& producer : producers) {
    producer.join();
  }

  if (first_failure.has_value()) {
    auto const& fail = *first_failure;
    ASSERT_FALSE(fail.timed_out) << "lost completion in round " << fail.round;
    EXPECT_EQ(fail.notifications, 1) << "round " << fail.round;
    ASSERT_EQ(fail.result, kd::Outcome::VALUE) << "round " << fail.round;
    ASSERT_TRUE(fail.value.has_value()) << "round " << fail.round;
    EXPECT_EQ(*fail.value, total_bytes) << "round " << fail.round;
    EXPECT_EQ(fail.bad_payloads, 0) << "round " << fail.round;
    if (fail.chunk_mismatch.has_value()) {
      EXPECT_EQ(fail.chunk_mismatch->second, 1)
        << "chunk " << fail.chunk_mismatch->first << " count mismatch in round " << fail.round;
    }
  }
}

TEST(IoRequestConcurrencyTest, stop_token_racing_completion_and_error_is_race_free)
{
  constexpr std::size_t num_rounds      = 1500;
  constexpr std::size_t num_producers   = 2;
  constexpr std::size_t words_per_slice = 4;
  constexpr std::size_t bytes_per_slice = words_per_slice * sizeof(std::uint64_t);
  constexpr std::size_t total_bytes     = num_producers * bytes_per_slice;
  auto const object                     = std::make_shared<DummyObject>(total_bytes);

  std::vector<std::uint64_t> buffers(num_producers * words_per_slice, 0);
  std::vector<kx::ReadSlice> slices(num_producers);
  for (std::size_t i = 0; i < num_producers; ++i) {
    slices[i] = kx::ReadSlice{
      {i * bytes_per_slice, bytes_per_slice}, buffers.data() + i * words_per_slice, {}, {}, i};
  }

  CaptureTransport transport;
  kd::RequestCore* request = nullptr;
  std::span<kx::ReadSlice const> active_slices;
  stdexec::inplace_stop_source* active_stop_source = nullptr;
  std::size_t current_round                        = 0;
  bool stop_early                                  = false;

  // Participants: 2 producers + 1 stop_source requester + main.
  std::barrier start_barrier{4};
  std::barrier end_barrier{4};

  std::vector<std::thread> threads;
  for (std::size_t worker = 0; worker < num_producers; ++worker) {
    threads.emplace_back([&, worker] {
      for (std::size_t round = 0; round < num_rounds; ++round) {
        start_barrier.arrive_and_wait();
        auto const& slice = active_slices[worker];
        if ((current_round % 2) == 1 && worker == 1) {
          request->report_error(std::make_error_code(std::errc::io_error));
        } else {
          write_payload(slice.host_buffer, words_per_slice, current_round, worker);
          request->on_complete();
        }
        end_barrier.arrive_and_wait();
        if (stop_early) { break; }
      }
    });
  }

  // Races `stop_source.request_stop()` against worker completion and `~stop_callback()` inside
  // `BasicSender::Operation::on_notify`.
  threads.emplace_back([&] {
    for (std::size_t round = 0; round < num_rounds; ++round) {
      start_barrier.arrive_and_wait();
      active_stop_source->request_stop();
      end_barrier.arrive_and_wait();
      if (stop_early) { break; }
    }
  });

  std::optional<std::pair<std::size_t, kvikio::test::Outcome<std::size_t>>> first_failure;
  for (std::size_t round = 0; round < num_rounds; ++round) {
    current_round = round;
    std::fill(buffers.begin(), buffers.end(), 0);
    auto desc =
      kd::prepare_read_desc(transport, nullptr, object, slices, false, kx::IoPriority::HIGH);

    stdexec::inplace_stop_source stop_source;
    active_stop_source = &stop_source;
    // Only the barrier participants can touch this operation. Own it directly so a lost
    // notification cannot block in ~Started() before the workers are joined.
    auto state = std::make_shared<kvikio::test::SharedOutcome<std::size_t>>();
    auto op    = stdexec::connect(
      kx::BytesSender{std::move(desc)},
      kvikio::test::StoppableTestReceiver<std::size_t>{state, stop_source.get_token()});
    stdexec::start(op);
    request       = transport.last_owner;
    active_slices = transport.last_slices;

    start_barrier.arrive_and_wait();

    std::unique_lock lock(state->mutex);
    state->cv.wait_for(lock, wait_timeout, [&] { return state->done.load(); });
    auto const outcome = state->result;
    lock.unlock();
    bool const round_ok =
      outcome.ready() &&
      (((round % 2) == 0)
         ? ((outcome.succeeded() && outcome.value == total_bytes) || outcome.stopped())
         : (outcome.how == kvikio::test::Outcome<std::size_t>::Kind::ERROR &&
            outcome.error_code() == std::errc::io_error));
    if (!round_ok) {
      first_failure.emplace(round, outcome);
      stop_early = true;
    }

    end_barrier.arrive_and_wait();
    if (stop_early) { break; }
  }

  for (auto& thread : threads) {
    thread.join();
  }

  if (first_failure.has_value()) {
    auto const& [round, outcome] = *first_failure;
    ASSERT_TRUE(outcome.ready()) << "lost completion in round " << round;
    if ((round % 2) == 0) {
      EXPECT_TRUE(outcome.succeeded() || outcome.stopped())
        << "round " << round << ": " << outcome.what();
      if (outcome.succeeded()) { EXPECT_EQ(outcome.value, total_bytes) << "round " << round; }
    } else {
      EXPECT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR)
        << "round " << round << ": " << outcome.what();
      EXPECT_EQ(outcome.error_code(), std::errc::io_error)
        << "round " << round << ": " << outcome.what();
    }
  }
}

TEST(IoRequestConcurrencyTest, concurrent_report_error_from_many_workers_preserves_valid_first)
{
  constexpr std::size_t num_rounds  = 1000;
  constexpr std::size_t num_workers = 6;
  constexpr std::array<std::errc, num_workers> injected{std::errc::io_error,
                                                        std::errc::bad_file_descriptor,
                                                        std::errc::permission_denied,
                                                        std::errc::not_enough_memory,
                                                        std::errc::invalid_argument,
                                                        std::errc::no_space_on_device};
  std::set<std::error_code> valid_codes;
  for (auto const code : injected) {
    valid_codes.insert(std::make_error_code(code));
  }

  auto const object = std::make_shared<DummyObject>(num_workers * 64);
  std::vector<std::uint8_t> buffer(num_workers * 64, 0);
  std::vector<kx::ReadSlice> slices(num_workers);
  for (std::size_t i = 0; i < num_workers; ++i) {
    slices[i] = kx::ReadSlice{{i * 64, 64}, buffer.data() + i * 64, {}, {}, i};
  }

  CaptureTransport transport;
  kd::RequestCore* request = nullptr;
  bool stop_early          = false;

  std::barrier start_barrier{static_cast<std::ptrdiff_t>(num_workers + 1)};
  std::barrier end_barrier{static_cast<std::ptrdiff_t>(num_workers + 1)};

  std::vector<std::thread> threads;
  for (std::size_t worker = 0; worker < num_workers; ++worker) {
    threads.emplace_back([&, worker] {
      for (std::size_t round = 0; round < num_rounds; ++round) {
        start_barrier.arrive_and_wait();
        request->report_error(std::make_error_code(injected[worker]));
        end_barrier.arrive_and_wait();
        if (stop_early) { break; }
      }
    });
  }

  struct Failure {
    std::size_t round{0};
    bool timed_out{false};
    int notifications{0};
    kd::Outcome result{kd::Outcome::PENDING};
    std::error_code code{};
    std::size_t wakes{0};
  };
  std::optional<Failure> first_failure;

  for (std::size_t round = 0; round < num_rounds; ++round) {
    auto desc =
      kd::prepare_read_desc(transport, nullptr, object, slices, false, kx::IoPriority::HIGH);
    InlineReadHolder holder{std::move(desc)};

    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    request = transport.last_owner;

    start_barrier.arrive_and_wait();

    if (first_failure.has_value()) {
      stop_early = true;
    } else if (!waiter.wait_once()) {
      Failure fail{};
      fail.round     = round;
      fail.timed_out = true;
      first_failure.emplace(fail);
      stop_early = true;
    } else {
      auto const notifications = waiter.notifications.load(std::memory_order_acquire);
      auto const result        = waiter.result;
      auto const code =
        result == kd::Outcome::ERROR ? extract_error_code(waiter.error) : std::error_code{};
      if (notifications != 1 || result != kd::Outcome::ERROR || !valid_codes.contains(code)) {
        Failure fail{};
        fail.round         = round;
        fail.notifications = notifications;
        fail.result        = result;
        fail.code          = code;
        first_failure.emplace(fail);
        stop_early = true;
      }
    }

    end_barrier.arrive_and_wait();
    if (stop_early) { break; }

    // Safe after `end_barrier`: every worker has finished `report_error()` for this round. Do not
    // write `stop_early` here while workers are still reading it after `end_barrier`.
    auto const final_notifications = waiter.notifications.load(std::memory_order_acquire);
    auto const wakes               = transport.wake_count.exchange(0, std::memory_order_relaxed);
    if (final_notifications != 1 || wakes > 1) {
      Failure fail{};
      fail.round         = round;
      fail.notifications = final_notifications;
      fail.result        = waiter.result;
      fail.code          = extract_error_code(waiter.error);
      fail.wakes         = wakes;
      first_failure.emplace(fail);
    }
  }

  for (auto& thread : threads) {
    thread.join();
  }

  if (first_failure.has_value()) {
    auto const& fail = *first_failure;
    ASSERT_FALSE(fail.timed_out) << "lost completion in round " << fail.round;
    EXPECT_EQ(fail.notifications, 1) << "round " << fail.round;
    ASSERT_EQ(fail.result, kd::Outcome::ERROR) << "round " << fail.round;
    EXPECT_TRUE(valid_codes.contains(fail.code))
      << "round " << fail.round << ": " << fail.code.message();
    EXPECT_LE(fail.wakes, 1) << "round " << fail.round;
  }
}

TEST(IoRequestConcurrencyTest, add_tasks_expansion_and_settle_release_sequence_stress)
{
  constexpr std::size_t num_rounds      = 1000;
  constexpr std::size_t num_workers     = 4;
  constexpr std::size_t sub_per_worker  = 4;
  constexpr std::size_t total_subtasks  = num_workers * sub_per_worker;
  constexpr std::size_t words_per_slice = sub_per_worker;
  constexpr std::size_t bytes_per_slice = words_per_slice * sizeof(std::uint64_t);
  constexpr std::size_t total_bytes     = num_workers * bytes_per_slice;
  auto const object                     = std::make_shared<DummyObject>(total_bytes);

  std::vector<std::uint64_t> buffers(total_subtasks, 0);
  std::vector<kx::ReadSlice> slices(num_workers);
  for (std::size_t i = 0; i < num_workers; ++i) {
    slices[i] = kx::ReadSlice{
      {i * bytes_per_slice, bytes_per_slice}, buffers.data() + i * words_per_slice, {}, {}, i};
  }

  CaptureTransport transport;
  kd::RequestCore* request  = nullptr;
  std::size_t current_round = 0;
  bool stop_early           = false;

  std::barrier start_barrier{static_cast<std::ptrdiff_t>(num_workers + 1)};
  std::barrier end_barrier{static_cast<std::ptrdiff_t>(num_workers + 1)};

  std::vector<std::thread> workers;
  workers.reserve(num_workers);
  for (std::size_t worker = 0; worker < num_workers; ++worker) {
    workers.emplace_back([&, worker] {
      for (std::size_t round = 0; round < num_rounds; ++round) {
        start_barrier.arrive_and_wait();
        // Expand 1 initial credit into `sub_per_worker` credits, write each word, and settle.
        request->add_tasks(sub_per_worker - 1);
        for (std::size_t sub = 0; sub < sub_per_worker; ++sub) {
          auto const slot = worker * sub_per_worker + sub;
          buffers[slot]   = payload_word(current_round, slot, 0);
          request->on_complete();
        }
        end_barrier.arrive_and_wait();
        if (stop_early) { break; }
      }
    });
  }

  struct Failure {
    std::size_t round{0};
    bool timed_out{false};
    int notifications{0};
    kd::Outcome result{kd::Outcome::PENDING};
    std::optional<std::size_t> value{};
    std::optional<std::pair<std::size_t, std::uint64_t>> slot_mismatch{};
  };
  std::optional<Failure> first_failure;

  for (std::size_t round = 0; round < num_rounds; ++round) {
    current_round = round;
    std::fill(buffers.begin(), buffers.end(), 0);
    auto desc =
      kd::prepare_read_desc(transport, nullptr, object, slices, false, kx::IoPriority::HIGH);
    InlineReadHolder holder{std::move(desc)};

    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    request = transport.last_owner;

    start_barrier.arrive_and_wait();

    if (first_failure.has_value()) {
      stop_early = true;
    } else if (!waiter.wait_once()) {
      Failure fail{};
      fail.round     = round;
      fail.timed_out = true;
      first_failure.emplace(fail);
      stop_early = true;
    } else {
      auto const notifications = waiter.notifications.load(std::memory_order_acquire);
      auto const result        = waiter.result;
      auto const value         = waiter.value;
      std::optional<std::pair<std::size_t, std::uint64_t>> slot_mismatch;
      for (std::size_t slot = 0; slot < total_subtasks; ++slot) {
        if (buffers[slot] != payload_word(round, slot, 0)) {
          slot_mismatch.emplace(slot, buffers[slot]);
          break;
        }
      }
      if (notifications != 1 || result != kd::Outcome::VALUE || !value.has_value() ||
          *value != total_bytes || slot_mismatch.has_value()) {
        Failure fail{};
        fail.round         = round;
        fail.notifications = notifications;
        fail.result        = result;
        fail.value         = value;
        fail.slot_mismatch = slot_mismatch;
        first_failure.emplace(fail);
        stop_early = true;
      }
    }

    end_barrier.arrive_and_wait();
    if (stop_early) { break; }

    auto const final_notifications = waiter.notifications.load(std::memory_order_acquire);
    if (final_notifications != 1) {
      Failure fail{};
      fail.round         = round;
      fail.notifications = final_notifications;
      fail.result        = waiter.result;
      fail.value         = waiter.value;
      first_failure.emplace(fail);
    }
  }

  for (auto& worker : workers) {
    worker.join();
  }

  if (first_failure.has_value()) {
    auto const& fail = *first_failure;
    ASSERT_FALSE(fail.timed_out) << "lost completion in round " << fail.round;
    EXPECT_EQ(fail.notifications, 1) << "round " << fail.round;
    ASSERT_EQ(fail.result, kd::Outcome::VALUE) << "round " << fail.round;
    ASSERT_TRUE(fail.value.has_value()) << "round " << fail.round;
    EXPECT_EQ(*fail.value, total_bytes) << "round " << fail.round;
    if (fail.slot_mismatch.has_value()) {
      EXPECT_EQ(fail.slot_mismatch->second, payload_word(fail.round, fail.slot_mismatch->first, 0))
        << "missing release-sequence visibility for slot " << fail.slot_mismatch->first
        << " in round " << fail.round;
    }
  }
}

TEST(IoRequestConcurrencyTest, pre_stopped_and_closed_complete_inline_without_submitting)
{
  auto const object = std::make_shared<DummyObject>(64);
  std::vector<std::uint8_t> buffer(64, 0xEE);
  std::vector<kx::ReadSlice> const slices{kx::ReadSlice{{0, 64}, buffer.data()}};

  CaptureTransport transport;
  struct TestGate final : kd::SubmitGate {
  } gate;

  // Pre-stopped token short-circuits without calling Transport::submit.
  {
    auto desc =
      kd::prepare_read_desc(transport, &gate, object, slices, false, kx::IoPriority::HIGH);
    stdexec::inplace_stop_source stop_source;
    stop_source.request_stop();
    auto const outcome =
      kvikio::test::wait_for_with_stop(kx::BytesSender{std::move(desc)}, stop_source.get_token());
    EXPECT_TRUE(outcome.stopped());
    EXPECT_EQ(transport.submit_count, 0);
  }

  // Context closed between sender creation and start() short-circuits with set_stopped.
  {
    auto desc =
      kd::prepare_read_desc(transport, &gate, object, slices, false, kx::IoPriority::HIGH);
    EXPECT_TRUE(gate.close_gate());
    auto const outcome = kvikio::test::wait_for(kx::BytesSender{std::move(desc)});
    EXPECT_TRUE(outcome.stopped());
    EXPECT_EQ(transport.submit_count, 0);
  }
}

TEST(IoRequestConcurrencyTest, error_beats_cancellation_and_fatal_error_escalates)
{
  auto const object = std::make_shared<DummyObject>(128);
  std::vector<std::uint8_t> buffer(128, 0);
  std::vector<kx::ReadSlice> const slices{
    kx::ReadSlice{{0, 64}, buffer.data()},
    kx::ReadSlice{{64, 64}, buffer.data() + 64},
  };

  CaptureTransport transport;
  // 1. Cancellation recorded before an in-flight real EIO must not hide the EIO.
  {
    auto desc =
      kd::prepare_read_desc(transport, nullptr, object, slices, false, kx::IoPriority::HIGH);
    auto op = kvikio::test::Started{kx::BytesSender{std::move(desc)}};
    transport.last_owner->report_error(std::make_error_code(std::errc::operation_canceled));
    auto const wakes_after_cancel = transport.wake_count.load();
    transport.last_owner->report_error(std::make_error_code(std::errc::io_error));
    EXPECT_EQ(wakes_after_cancel, 1);
    auto const outcome = op.wait(wait_timeout);
    ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(outcome.error_code(), std::errc::io_error);
    EXPECT_EQ(transport.wake_count.exchange(0), 1);
  }

  // 2. A fatal error (e.g., fatal CUDA failure) escalates over an earlier normal error.
  {
    auto desc =
      kd::prepare_read_desc(transport, nullptr, object, slices, false, kx::IoPriority::HIGH);
    auto op = kvikio::test::Started{kx::BytesSender{std::move(desc)}};
    transport.last_owner->report_error(std::make_error_code(std::errc::io_error));
    auto const wakes_after_first = transport.wake_count.load();
    transport.last_owner->report_error(std::make_error_code(std::errc::device_or_resource_busy),
                                       true);
    EXPECT_EQ(wakes_after_first, 1);
    EXPECT_EQ(transport.wake_count.load(), 1);
    auto const outcome = op.wait(wait_timeout);
    ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(outcome.error_code(), std::errc::device_or_resource_busy);
  }

  // 3. A lone-credit failure skips waking the transport pool, whereas an external stop still wakes.
  {
    transport.wake_count.store(0);
    auto desc           = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      std::span<kx::ReadSlice const>{slices}.first(1),
                                      true,
                                      kx::IoPriority::HIGH);
    auto op             = kvikio::test::Started{kx::BytesSender{std::move(desc)}};
    auto const& pending = op.wait(std::chrono::milliseconds{0});
    transport.last_owner->report_error(std::make_error_code(std::errc::io_error));
    EXPECT_FALSE(pending.ready());
    auto const outcome = op.wait(wait_timeout);
    ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_EQ(outcome.error_code(), std::errc::io_error);
    EXPECT_EQ(transport.wake_count.load(), 0);
  }
  {
    transport.wake_count.store(0);
    stdexec::inplace_stop_source stop_source;
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      std::span<kx::ReadSlice const>{slices}.first(1),
                                      true,
                                      kx::IoPriority::HIGH);
    auto op =
      kvikio::test::start_with_stop(kx::BytesSender{std::move(desc)}, stop_source.get_token());
    stop_source.request_stop();
    auto const wakes_after_stop = transport.wake_count.load();
    transport.last_owner->report_error(std::make_error_code(std::errc::operation_canceled));
    EXPECT_EQ(wakes_after_stop, 1);
    EXPECT_TRUE(op.wait(wait_timeout).stopped());
    EXPECT_EQ(transport.wake_count.load(), 1);
  }
}

#ifndef NDEBUG
TEST(IoRequestConcurrencyTest, debug_hash_detects_named_field_mutations)
{
  std::array<std::uint8_t, 128> buf{};
  std::array<kx::HostChunk, 2> chunks{
    kx::HostChunk{{0, 64}, buf.data(), 1},
    kx::HostChunk{{64, 64}, buf.data() + 64, 2},
  };
  std::array<kx::ReadSlice, 1> slices{kx::ReadSlice{{0, 128}, nullptr, chunks}};
  auto const baseline = kd::hash_read_slices(slices);

  chunks[1].id = 99;
  EXPECT_NE(kd::hash_read_slices(slices), baseline);
  chunks[1].id = 2;
  EXPECT_EQ(kd::hash_read_slices(slices), baseline);

  slices[0].range.size = 64;
  EXPECT_NE(kd::hash_read_slices(slices), baseline);
}
#endif

// -------------------------------------------------------------------------------------------------
// IntrusiveMpscQueue unit and lock-free concurrency stress tests (no io_uring required)

namespace {

struct TestQueueNode {
  TestQueueNode* next{nullptr};
  std::size_t producer{0};
  std::size_t seq{0};
  std::uint64_t payload{0};
};

}  // namespace

TEST(IntrusiveMpscQueueTest, fifo_order_and_idempotent_close)
{
  kd::IntrusiveMpscQueue<TestQueueNode> queue;
  std::array<TestQueueNode, 8> nodes{};
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    nodes[i].seq = i;
  }

  // Starts closed.
  EXPECT_FALSE(queue.is_open());
  EXPECT_EQ(queue.peek_state_seq_cst(), kd::IntrusiveMpscQueue<TestQueueNode>::State::CLOSED);
  EXPECT_FALSE(queue.try_push(&nodes[0]));
  EXPECT_EQ(queue.drain_fifo(), nullptr);
  EXPECT_EQ(queue.close(), nullptr);
  EXPECT_EQ(queue.size_approx(), 0);

  // Open, push 5, drain in strict FIFO order.
  queue.open();
  EXPECT_TRUE(queue.is_open());
  EXPECT_EQ(queue.peek_state_seq_cst(), kd::IntrusiveMpscQueue<TestQueueNode>::State::EMPTY);
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_TRUE(queue.try_push(&nodes[i]));
  }
  EXPECT_EQ(queue.size_approx(), 5);
  EXPECT_EQ(queue.peek_state_seq_cst(), kd::IntrusiveMpscQueue<TestQueueNode>::State::NON_EMPTY);

  auto* drained = queue.drain_fifo();
  EXPECT_EQ(queue.size_approx(), 0);
  std::size_t expected = 0;
  while (drained != nullptr) {
    auto* const next = drained->next;
    drained->next    = nullptr;
    EXPECT_EQ(drained->seq, expected++);
    drained = next;
  }
  EXPECT_EQ(expected, 5);
  EXPECT_EQ(queue.drain_fifo(), nullptr);

  // Push 3 more, then close() steals all stranded nodes in FIFO order and is idempotent.
  for (std::size_t i = 5; i < 8; ++i) {
    EXPECT_TRUE(queue.try_push(&nodes[i]));
  }
  EXPECT_EQ(queue.size_approx(), 3);
  auto* stranded = queue.close();
  EXPECT_FALSE(queue.is_open());
  EXPECT_EQ(queue.size_approx(), 0);
  expected = 5;
  while (stranded != nullptr) {
    auto* const next = stranded->next;
    stranded->next   = nullptr;
    EXPECT_EQ(stranded->seq, expected++);
    stranded = next;
  }
  EXPECT_EQ(expected, 8);

  // Subsequent operations on a closed queue are safe no-ops / rejections.
  nodes[0].next = &nodes[1];
  EXPECT_FALSE(queue.try_push(&nodes[0]));
  EXPECT_EQ(nodes[0].next, &nodes[1]);
  EXPECT_EQ(queue.drain_fifo(), nullptr);
  EXPECT_EQ(queue.close(), nullptr);
  EXPECT_EQ(queue.size_approx(), 0);
}

TEST(IntrusiveMpscQueueTest, close_between_link_and_publish_restores_original_link)
{
  // Intercept the tentative link write to force close() before the first CAS.
  struct Node {
    struct Link {
      Node* value{};
      kd::IntrusiveMpscQueue<Node>* close_on_write{};

      operator Node*() const noexcept { return value; }
      void operator=(Node* next) noexcept
      {
        value = next;
        if (auto* queue = std::exchange(close_on_write, nullptr)) { (void)queue->close(); }
      }
    } next;
  };

  kd::IntrusiveMpscQueue<Node> queue;
  queue.open();
  Node node{};
  node.next.value          = &node;
  node.next.close_on_write = &queue;
  EXPECT_FALSE(queue.try_push(&node));
  EXPECT_FALSE(queue.is_open());
  EXPECT_EQ(node.next.value, &node);
  EXPECT_EQ(queue.size_approx(), 0);
}

TEST(IntrusiveMpscQueueTest, concurrent_push_drain_close_and_dekker_wakeup_stress)
{
  constexpr std::size_t num_rounds         = 200;
  constexpr std::size_t num_producers      = 4;
  constexpr std::size_t nodes_per_producer = 128;
  constexpr std::size_t total_nodes        = num_producers * nodes_per_producer;

  std::vector<TestQueueNode> nodes(total_nodes);
  std::vector<std::uint8_t> seen(total_nodes, 0);

  for (std::size_t round = 0; round < num_rounds; ++round) {
    kd::IntrusiveMpscQueue<TestQueueNode> queue;
    queue.open();
    alignas(64) std::atomic<std::uint32_t> wake{0};
    auto notify_if_sleeping = [&]() noexcept {
      if (wake.load(std::memory_order_seq_cst) != 0 &&
          wake.exchange(0, std::memory_order_acq_rel) != 0) {
        wake.notify_one();
      }
    };

    std::fill(seen.begin(), seen.end(), 0);
    std::atomic<std::size_t> accepted{0};
    std::atomic<std::size_t> rejected{0};
    std::atomic<std::size_t> drained_count{0};
    std::atomic<std::size_t> order_errors{0};
    std::atomic<std::size_t> payload_errors{0};
    std::atomic<std::size_t> duplicate_errors{0};
    std::atomic<std::size_t> rejected_next_errors{0};
    std::atomic<std::size_t> producers_done{0};

    bool const race_close = (round % 2) == 1;
    std::barrier start_barrier{static_cast<std::ptrdiff_t>(num_producers + 2)};
    std::array<std::size_t, num_producers> expected_seq{};

    auto consume_chain = [&](TestQueueNode* head, std::atomic<std::size_t>& counter) {
      while (head != nullptr) {
        auto* const next    = head->next;
        head->next          = nullptr;
        auto const prod_idx = head->producer;
        auto const seq      = head->seq;
        if (head->payload != payload_word(round, prod_idx, seq)) {
          payload_errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (seq != expected_seq[prod_idx]++) {
          order_errors.fetch_add(1, std::memory_order_relaxed);
        }
        auto const index = prod_idx * nodes_per_producer + seq;
        if (seen[index]++ != 0) { duplicate_errors.fetch_add(1, std::memory_order_relaxed); }
        counter.fetch_add(1, std::memory_order_relaxed);
        head = next;
      }
    };

    // Single consumer exercising the Dekker sleep/wakeup handshake.
    std::thread consumer([&] {
      start_barrier.arrive_and_wait();

      for (;;) {
        if (auto* batch = queue.drain_fifo(); batch != nullptr) {
          consume_chain(batch, drained_count);
          continue;
        }
        if (!queue.is_open()) break;

        wake.store(1, std::memory_order_seq_cst);
        auto const state = queue.peek_state_seq_cst();
        if (state != kd::IntrusiveMpscQueue<TestQueueNode>::State::EMPTY) {
          wake.store(0, std::memory_order_relaxed);
          if (state == kd::IntrusiveMpscQueue<TestQueueNode>::State::CLOSED) break;
          continue;
        }
        wake.wait(1, std::memory_order_acquire);
      }
    });

    // Multi-threaded producers pushing concurrently.
    std::vector<std::thread> producers;
    producers.reserve(num_producers);
    for (std::size_t prod_idx = 0; prod_idx < num_producers; ++prod_idx) {
      producers.emplace_back([&, prod_idx] {
        start_barrier.arrive_and_wait();
        for (std::size_t seq = 0; seq < nodes_per_producer; ++seq) {
          auto& node    = nodes[prod_idx * nodes_per_producer + seq];
          node.next     = &node;
          node.producer = prod_idx;
          node.seq      = seq;
          node.payload  = payload_word(round, prod_idx, seq);
          if (queue.try_push(&node)) {
            accepted.fetch_add(1, std::memory_order_relaxed);
            notify_if_sleeping();
          } else {
            if (node.next != &node) {
              rejected_next_errors.fetch_add(1, std::memory_order_relaxed);
            }
            rejected.fetch_add(1, std::memory_order_relaxed);
          }
        }
        producers_done.fetch_add(1, std::memory_order_release);
      });
    }

    start_barrier.arrive_and_wait();

    // Even rounds: let all producers finish, then close (exercises full wakeups without racing).
    // Odd rounds: race close() directly against active pushers and consumer.
    if (!race_close) {
      while (producers_done.load(std::memory_order_acquire) < num_producers) {
        std::this_thread::yield();
      }
    } else if ((round % 4) == 3) {
      // Vary the close point to increase the chance of racing an active producer.
      auto const target = std::size_t{1} + (round % (total_nodes / 2));
      while (accepted.load(std::memory_order_relaxed) < target &&
             producers_done.load(std::memory_order_acquire) < num_producers) {
        std::this_thread::yield();
      }
    }
    auto* stranded = queue.close();
    notify_if_sleeping();

    for (auto& producer : producers) {
      producer.join();
    }
    consumer.join();

    // Drain stranded nodes in FIFO order (consumer has joined so `expected_seq` / `seen` are
    // uncontended; continuing `expected_seq` verifies strict contiguous FIFO across drain ->
    // close).
    std::atomic<std::size_t> stranded_count{0};
    consume_chain(stranded, stranded_count);

    ASSERT_EQ(order_errors.load(), 0) << "round " << round;
    ASSERT_EQ(payload_errors.load(), 0) << "round " << round;
    ASSERT_EQ(duplicate_errors.load(), 0) << "round " << round;
    ASSERT_EQ(rejected_next_errors.load(), 0) << "round " << round;
    ASSERT_EQ(accepted.load() + rejected.load(), total_nodes) << "round " << round;
    ASSERT_EQ(drained_count.load() + stranded_count.load(), accepted.load()) << "round " << round;
    ASSERT_EQ(queue.size_approx(), 0) << "round " << round;
    if (!race_close) { ASSERT_EQ(accepted.load(), total_nodes) << "round " << round; }
  }
}

TEST(IoRequestTest, contiguous_slice_split_across_multiple_ops_publishes_once_all_bytes_arrive)
{
  constexpr std::size_t segment_bytes = 64;
  constexpr std::size_t num_segments  = 4;
  constexpr std::size_t slice_bytes   = segment_bytes * num_segments;

  CaptureTransport transport;
  transport.max_op_bytes = segment_bytes;
  auto object            = std::make_shared<DummyObject const>(slice_bytes);
  std::vector<std::byte> buf(slice_bytes);
  std::array<kx::ReadSlice, 1> const slices{
    kx::ReadSlice{{0, slice_bytes}, buf.data(), {}, nullptr, 77}};

  struct ReadyRecord {
    std::atomic<std::size_t> calls{0};
    std::atomic<std::size_t> last_bytes{0};
    std::atomic<std::uint64_t> last_id{0};
  } record;

  kx::ReadyChunkCallback const callback{
    [](std::span<kx::ReadyChunk const> chunks, void* user) noexcept {
      auto* rec = static_cast<ReadyRecord*>(user);
      for (auto const& c : chunks) {
        rec->last_bytes.store(c.range.size, std::memory_order_relaxed);
        rec->last_id.store(c.id, std::memory_order_relaxed);
        rec->calls.fetch_add(1, std::memory_order_acq_rel);
      }
    },
    &record};

  auto desc = kd::prepare_read_desc(
    transport, nullptr, object, slices, false, kx::IoPriority::HIGH, callback);
  InlineReadHolder holder{std::move(desc)};
  SpinWaiter<std::size_t> waiter;
  holder.op->start_bytes(waiter);

  ASSERT_NE(transport.last_owner, nullptr);
  ASSERT_NE(transport.last_observer, nullptr);
  transport.last_owner->add_tasks(num_segments - 1);

  std::barrier start_barrier{static_cast<std::ptrdiff_t>(num_segments)};
  std::vector<std::thread> workers;
  workers.reserve(num_segments);
  for (std::size_t seg = 0; seg < num_segments; ++seg) {
    workers.emplace_back([&, seg] {
      start_barrier.arrive_and_wait();
      transport.last_observer->on_slice_progress(
        0, slices[0], kx::ByteRange{seg * segment_bytes, segment_bytes}, {}, true);
      transport.last_owner->on_complete();
    });
  }
  for (auto& w : workers) {
    w.join();
  }

  ASSERT_TRUE(waiter.wait_once());
  EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
  ASSERT_TRUE(waiter.value.has_value());
  EXPECT_EQ(*waiter.value, slice_bytes);
  EXPECT_EQ(record.calls.load(std::memory_order_acquire), 1);
  EXPECT_EQ(record.last_bytes.load(std::memory_order_relaxed), slice_bytes);
  EXPECT_EQ(record.last_id.load(std::memory_order_relaxed), 77);
}

TEST(IoRequestTest, basic_sender_enforces_receiver_of_and_handles_moved_from_start_safely)
{
  struct ValueOnlyBytesReceiver {
    using receiver_concept = stdexec::receiver_t;
    void set_value(std::size_t) && noexcept {}
  };
  struct ValueOnlyDoneReceiver {
    using receiver_concept = stdexec::receiver_t;
    void set_value() && noexcept {}
  };
  struct CapturingBytesReceiver {
    using receiver_concept = stdexec::receiver_t;
    std::exception_ptr* error{nullptr};
    bool* got_value{nullptr};
    bool* got_stopped{nullptr};
    void set_value(std::size_t) && noexcept { *got_value = true; }
    void set_error(std::exception_ptr e) && noexcept { *error = std::move(e); }
    void set_stopped() && noexcept { *got_stopped = true; }
  };
  struct CapturingDoneReceiver {
    using receiver_concept = stdexec::receiver_t;
    std::exception_ptr* error{nullptr};
    bool* got_value{nullptr};
    bool* got_stopped{nullptr};
    void set_value() && noexcept { *got_value = true; }
    void set_error(std::exception_ptr e) && noexcept { *error = std::move(e); }
    void set_stopped() && noexcept { *got_stopped = true; }
  };

  static_assert(!stdexec::sender_to<kx::BytesSender, ValueOnlyBytesReceiver>);
  static_assert(!stdexec::sender_to<kx::DoneSender, ValueOnlyDoneReceiver>);
  static_assert(stdexec::sender_to<kx::BytesSender, CapturingBytesReceiver>);
  static_assert(stdexec::sender_to<kx::DoneSender, CapturingDoneReceiver>);

  // Moved-from BytesSender: unstarted connect+destroy is a no-op; start() fails with logic_error.
  {
    CaptureTransport transport;
    auto object = std::make_shared<DummyObject const>(64);
    std::array<std::byte, 64> buf{};
    std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, 64}, buf.data()}};
    kx::BytesSender original{
      kd::prepare_read_desc(transport, nullptr, object, slices, true, kx::IoPriority::HIGH)};
    kx::BytesSender moved{std::move(original)};
    (void)moved;

    std::exception_ptr err;
    bool got_val     = false;
    bool got_stopped = false;
    {
      auto op =
        stdexec::connect(std::move(original), CapturingBytesReceiver{&err, &got_val, &got_stopped});
      stdexec::start(op);
    }
    EXPECT_FALSE(got_val);
    EXPECT_FALSE(got_stopped);
    ASSERT_NE(err, nullptr);
    EXPECT_THROW(std::rethrow_exception(err), std::logic_error);
  }

  // Moved-from DoneSender: start() fails cleanly with logic_error instead of dereferencing null.
  {
    kx::DoneSender original{kd::SourceRef{}};
    kx::DoneSender moved{std::move(original)};
    (void)moved;

    std::exception_ptr err;
    bool got_val     = false;
    bool got_stopped = false;
    {
      auto op =
        stdexec::connect(std::move(original), CapturingDoneReceiver{&err, &got_val, &got_stopped});
      stdexec::start(op);
    }
    EXPECT_FALSE(got_val);
    EXPECT_FALSE(got_stopped);
    ASSERT_NE(err, nullptr);
    EXPECT_THROW(std::rethrow_exception(err), std::logic_error);
  }
}

TEST(IoRequestTest, slice_device_tracker_interleaved_slices_suppression_and_disjoint_failure)
{
  kd::SliceDeviceStatePool pool{4};
  kd::SliceDeviceTracker tracker;

  // 1. Single-op full copy notifies immediately and leaves zero active entries.
  EXPECT_TRUE(tracker.record_device_bytes_copied(0, 4096, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_EQ(pool.free_count(), 4U);

  // 2. Zero expected or copied bytes never notify and consume no state.
  EXPECT_FALSE(tracker.record_device_bytes_copied(0, 0, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(0, 4096, 0, &pool));
  EXPECT_EQ(tracker.active_count(), 0U);

  // 3. Interleaved multi-segment completion across 4 concurrent slices (1 inline + 3 overflow).
  EXPECT_FALSE(tracker.record_device_bytes_copied(10, 8192, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(11, 12288, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(12, 8192, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(13, 8192, 2048, &pool));
  EXPECT_EQ(tracker.active_count(), 4U);
  EXPECT_EQ(pool.free_count(), 1U);

  // Slice 12 finishes first, independently of slice 10 and 11.
  EXPECT_TRUE(tracker.record_device_bytes_copied(12, 8192, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 3U);
  EXPECT_EQ(pool.free_count(), 2U);

  // Slice 11 has a middle segment fail -> suppress it; its remaining 4 KiB still settles cleanly
  // without ever emitting DEVICE.
  tracker.suppress_device_slice(11, 12288, 4096, &pool);
  EXPECT_EQ(tracker.active_count(), 3U);
  EXPECT_FALSE(tracker.record_device_bytes_copied(11, 12288, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 2U);
  EXPECT_EQ(pool.free_count(), 3U);

  // Slice 10 completes (promoting slice 13 from overflow into `_inline`, returning the last pool
  // node); slice 13 is suppressed on a failure before remaining bytes arrive and then torn down
  // via release_all().
  EXPECT_TRUE(tracker.record_device_bytes_copied(10, 8192, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.free_count(), 4U);
  tracker.suppress_device_slice(13, 8192, 2048, &pool);
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.free_count(), 4U);
  tracker.release_all(&pool);
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_EQ(pool.free_count(), 4U);

  // 4. Full-range immediate failure consumes no entry; already-delivered DEVICE for slice 20 is
  //    unaffected by a subsequent disjoint trailing failure on slice 21.
  tracker.suppress_device_slice(15, 4096, 4096, &pool);
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_TRUE(tracker.record_device_bytes_copied(20, 4096, 4096, &pool));
  tracker.suppress_device_slice(21, 8192, 8192, &pool);
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_EQ(pool.free_count(), 4U);

  // 5. make_device_ready_chunk uses device_range.value_or(slice.range) and slice.id.
  std::array<std::byte, 4096> host_buf{};
  std::array<std::byte, 1024> dev_buf{};
  kx::ReadSlice const full_dev{{100, 4096}, nullptr, {}, dev_buf.data(), 42};
  auto const rc_full = kd::make_device_ready_chunk(3, full_dev);
  EXPECT_EQ(rc_full.slice_index, 3U);
  EXPECT_EQ(rc_full.id, 42U);
  EXPECT_EQ(rc_full.range, (kx::ByteRange{100, 4096}));
  EXPECT_EQ(rc_full.memory_kind, kx::MemoryKind::DEVICE);
  EXPECT_EQ(rc_full.data, dev_buf.data());

  kx::ReadSlice const dual_sub{
    {100, 4096}, host_buf.data(), {}, dev_buf.data(), 99, kx::ByteRange{512, 1024}};
  auto const rc_sub = kd::make_device_ready_chunk(7, dual_sub);
  EXPECT_EQ(rc_sub.slice_index, 7U);
  EXPECT_EQ(rc_sub.id, 99U);
  EXPECT_EQ(rc_sub.range, (kx::ByteRange{512, 1024}));
  EXPECT_EQ(rc_sub.memory_kind, kx::MemoryKind::DEVICE);
  EXPECT_EQ(rc_sub.data, dev_buf.data());
}

TEST(IoRequestTest, device_range_and_device_options_validation_enforces_api_contract)
{
  auto object = std::make_shared<DummyObject const>(65536);
  std::array<std::byte, 8192> host_buf{};
  std::array<std::byte, 8192> dev_buf{};
  std::array<kx::HostChunk, 2> const chunks{
    kx::HostChunk{{0, 4096}, host_buf.data(), 1},
    kx::HostChunk{{4096, 4096}, host_buf.data() + 4096, 2},
  };

  CaptureTransport transport;
  transport.device_reads_supported = true;

  auto prep = [&](std::span<kx::ReadSlice const> slices, int device_id = 0) {
    return kd::prepare_read_desc(transport,
                                 nullptr,
                                 object,
                                 slices,
                                 false,
                                 kx::IoPriority::HIGH,
                                 {},
                                 kx::DirectIoPolicy::AUTO,
                                 kx::GdsPolicy::AUTO,
                                 nullptr,
                                 device_id);
  };

  // Pure device slice with device_range -> invalid_argument.
  {
    std::array<kx::ReadSlice, 1> const s{
      kx::ReadSlice{{0, 4096}, nullptr, {}, dev_buf.data(), 1, kx::ByteRange{0, 2048}}};
    EXPECT_THROW((void)prep(s), std::invalid_argument);
  }
  // Host-only slice with device_range -> invalid_argument.
  {
    std::array<kx::ReadSlice, 1> const s{
      kx::ReadSlice{{0, 4096}, host_buf.data(), {}, nullptr, 1, kx::ByteRange{0, 2048}}};
    EXPECT_THROW((void)prep(s), std::invalid_argument);
  }
  // device_range outside slice.range (before start, past end, overflow) -> invalid_argument.
  {
    std::array<kx::ReadSlice, 1> const before{kx::ReadSlice{
      {4096, 4096}, host_buf.data(), {}, dev_buf.data(), 1, kx::ByteRange{2048, 2048}}};
    std::array<kx::ReadSlice, 1> const past{kx::ReadSlice{
      {4096, 4096}, host_buf.data(), {}, dev_buf.data(), 1, kx::ByteRange{6144, 4096}}};
    std::array<kx::ReadSlice, 1> const overflow{kx::ReadSlice{
      {4096, 4096}, host_buf.data(), {}, dev_buf.data(), 1, kx::ByteRange{4096, SIZE_MAX}}};
    std::array<kx::ReadSlice, 1> const empty_sub{
      kx::ReadSlice{{4096, 4096}, host_buf.data(), {}, dev_buf.data(), 1, kx::ByteRange{4096, 0}}};
    std::array<kx::ReadSlice, 1> const empty_slice_with_sub{
      kx::ReadSlice{{4096, 0}, host_buf.data(), {}, dev_buf.data(), 1, kx::ByteRange{4096, 0}}};
    EXPECT_THROW((void)prep(before), std::invalid_argument);
    EXPECT_THROW((void)prep(past), std::invalid_argument);
    EXPECT_THROW((void)prep(overflow), std::invalid_argument);
    EXPECT_THROW((void)prep(empty_sub), std::invalid_argument);
    EXPECT_THROW((void)prep(empty_slice_with_sub), std::invalid_argument);
  }
  // device_id < -1 rejected for device slices, ignored for pure host slices.
  {
    std::array<kx::ReadSlice, 1> const dev{kx::ReadSlice{{0, 4096}, nullptr, {}, dev_buf.data()}};
    std::array<kx::ReadSlice, 1> const host{kx::ReadSlice{{0, 4096}, host_buf.data()}};
    EXPECT_THROW((void)prep(dev, -2), std::invalid_argument);
    auto host_desc = prep(host, -2);
    EXPECT_EQ(host_desc.total_bytes, 4096U);
    EXPECT_EQ(host_desc.device_id, -1);
    InlineReadHolder holder{std::move(host_desc)};
    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    EXPECT_FALSE(transport.last_has_device_target);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
  }
  // Host-only transport rejects device reads (including 0-byte device slice) synchronously ENOTSUP.
  {
    transport.device_reads_supported = false;
    std::array<kx::ReadSlice, 1> const dev{kx::ReadSlice{{0, 4096}, nullptr, {}, dev_buf.data()}};
    std::array<kx::ReadSlice, 1> const empty_dev{
      kx::ReadSlice{{0, 0}, nullptr, {}, dev_buf.data()}};
    EXPECT_TRUE(
      kvikio::test::throws_system_error([&] { (void)prep(dev); }, std::errc::not_supported));
    EXPECT_TRUE(
      kvikio::test::throws_system_error([&] { (void)prep(empty_dev); }, std::errc::not_supported));
    transport.device_reads_supported = true;
  }
  // Valid dual-target slice (contiguous and scatter) with strict subrange device_range counts
  // slice.range.size once in total_bytes.
  {
    std::array<kx::ReadSlice, 2> const dual{
      kx::ReadSlice{{0, 8192}, nullptr, chunks, dev_buf.data(), 10, kx::ByteRange{1024, 3072}},
      kx::ReadSlice{
        {8192, 4096}, host_buf.data(), {}, dev_buf.data(), 11, kx::ByteRange{8192, 4096}},
    };
    auto desc = prep(dual, 0);
    EXPECT_EQ(desc.total_bytes, 12288U);
    EXPECT_EQ(desc.non_empty_slices, 2U);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    EXPECT_TRUE(transport.last_has_device_target);
    transport.last_owner->on_complete();
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
  }
}

TEST(IoRequestTest, unstarted_device_sender_performs_zero_cuda_calls_and_start_resolves_streams)
{
  auto object = std::make_shared<DummyObject const>(65536);
  std::array<std::byte, 4096> dev_buf{};
  std::array<kx::ReadSlice, 1> const dev_slice{
    kx::ReadSlice{{0, 4096}, nullptr, {}, dev_buf.data(), 7}};

  CaptureTransport transport;
  transport.device_reads_supported = true;

  // 1. Unstarted sender / connected-but-unstarted ReadOp with device_id = -1 performs zero CUDA
  //    calls; CU_STREAM_PER_THREAD is rejected synchronously with ENOTSUP for device slices.
  {
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      dev_slice,
                                      false,
                                      kx::IoPriority::HIGH,
                                      {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      nullptr,
                                      -1);
    InlineReadHolder holder{std::move(desc)};
    EXPECT_EQ(transport.submit_count, 0U);
  }
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] {
      (void)kd::prepare_read_desc(transport,
                                  nullptr,
                                  object,
                                  dev_slice,
                                  false,
                                  kx::IoPriority::HIGH,
                                  {},
                                  kx::DirectIoPolicy::AUTO,
                                  kx::GdsPolicy::AUTO,
                                  CU_STREAM_PER_THREAD,
                                  0);
    },
    std::errc::not_supported));

  // 2. stream == nullptr resolves to CU_STREAM_LEGACY at start(); explicit device_id >= 0 skips
  //    pointer-attribute lookup.
  {
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      dev_slice,
                                      false,
                                      kx::IoPriority::HIGH,
                                      {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      nullptr,
                                      0);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    ASSERT_EQ(transport.submit_count, 1U);
    EXPECT_EQ(transport.last_device_id, 0);
    EXPECT_EQ(transport.last_stream, CU_STREAM_LEGACY);
    EXPECT_TRUE(transport.last_has_device_target);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
    EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
    EXPECT_EQ(*waiter.value, 4096U);
  }

  // 3. Explicit named stream passes through verbatim.
  {
    auto const named = reinterpret_cast<CUstream>(std::uintptr_t{0xBEEF0010});
    auto desc        = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      dev_slice,
                                      false,
                                      kx::IoPriority::HIGH,
                                             {},
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      named,
                                      1);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    EXPECT_EQ(transport.last_device_id, 1);
    EXPECT_EQ(transport.last_stream, named);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
  }

  // 4. ReadOp::on_ready_batch forwards pre-assembled HOST+DEVICE batches intact.
  {
    std::vector<kx::ReadyChunk> received;
    kx::ReadyChunkCallback cb{[](std::span<kx::ReadyChunk const> batch, void* user) noexcept {
                                auto* out = static_cast<std::vector<kx::ReadyChunk>*>(user);
                                out->insert(out->end(), batch.begin(), batch.end());
                              },
                              &received};
    auto desc = kd::prepare_read_desc(transport,
                                      nullptr,
                                      object,
                                      dev_slice,
                                      false,
                                      kx::IoPriority::HIGH,
                                      cb,
                                      kx::DirectIoPolicy::AUTO,
                                      kx::GdsPolicy::AUTO,
                                      nullptr,
                                      0);
    InlineReadHolder holder{std::move(desc)};
    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    ASSERT_NE(transport.last_observer, nullptr);
    std::array<kx::ReadyChunk, 2> const ready{
      kx::ReadyChunk{0, 1, {0, 4096}, kx::MemoryKind::HOST, dev_buf.data()},
      kd::make_device_ready_chunk(0, dev_slice[0]),
    };
    transport.last_observer->on_ready_batch({});
    transport.last_observer->on_ready_batch(ready);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
    ASSERT_EQ(received.size(), 2U);
    EXPECT_EQ(received[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(received[1].memory_kind, kx::MemoryKind::DEVICE);
    EXPECT_EQ(received[1].id, 7U);
  }
}

TEST(IoRequestTest, slice_device_tracker_promotes_overflow_into_inline_on_release)
{
  kd::SliceDeviceStatePool pool{2};
  kd::SliceDeviceTracker tracker;

  // 1. Slice 0 takes `_inline`; slice 1 spills into overflow (consuming 1 pool node). Completing
  //    slice 0 must promote slice 1 into `_inline` so a parked single-slice node holds 0 pool
  //    nodes, and slice 1 must still emit its DEVICE completion exactly once.
  EXPECT_FALSE(tracker.record_device_bytes_copied(0, 8192, 4096, &pool));
  EXPECT_EQ(pool.free_count(), pool.capacity());
  EXPECT_FALSE(tracker.record_device_bytes_copied(1, 12288, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 2U);
  EXPECT_EQ(pool.free_count(), pool.capacity() - 1U);

  EXPECT_TRUE(tracker.record_device_bytes_copied(0, 8192, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.free_count(), pool.capacity());

  EXPECT_FALSE(tracker.record_device_bytes_copied(1, 12288, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.free_count(), pool.capacity());

  EXPECT_TRUE(tracker.record_device_bytes_copied(1, 12288, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_EQ(pool.free_count(), pool.capacity());

  // 2. Multi-overflow promotion: slice 0 in `_inline`, slices 1 & 2 in overflow (2 pool nodes);
  //    slice 2 is suppressed. Completing slice 0 promotes the overflow head, freeing 1 node;
  //    settling both remaining slices returns the pool to full capacity without notifying slice 2.
  EXPECT_FALSE(tracker.record_device_bytes_copied(0, 8192, 4096, &pool));
  EXPECT_FALSE(tracker.record_device_bytes_copied(1, 8192, 4096, &pool));
  tracker.suppress_device_slice(2, 8192, 4096, &pool);
  EXPECT_EQ(tracker.active_count(), 3U);
  EXPECT_EQ(pool.free_count(), 0U);

  EXPECT_TRUE(tracker.record_device_bytes_copied(0, 8192, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 2U);
  EXPECT_EQ(pool.free_count(), 1U);

  EXPECT_FALSE(tracker.record_device_bytes_copied(2, 8192, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.free_count(), pool.capacity());

  EXPECT_TRUE(tracker.record_device_bytes_copied(1, 8192, 4096, &pool));
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_EQ(pool.free_count(), pool.capacity());
}

TEST(IoRequestTest, read_op_emplace_into_inline_and_heap_fallback_preserves_canary_bytes)
{
  static_assert(kvikio::experimental::detail::bytes_inline_op_size == 480);
  static_assert(sizeof(kvikio::experimental::detail::ReadOp) <=
                kvikio::experimental::detail::bytes_inline_op_size);
  static_assert(alignof(kvikio::experimental::detail::ReadOp) <= alignof(std::max_align_t));
  static_assert(sizeof(kvikio::experimental::detail::SliceDevicePoolNode) == 32,
                "update memory budget if SliceDevicePoolNode layout changes");
  constexpr std::size_t staged_pool_nodes = 64U * 4U;
  constexpr std::size_t staged_pool_bytes =
    staged_pool_nodes * sizeof(kvikio::experimental::detail::SliceDevicePoolNode);
  static_assert(staged_pool_bytes == 8192);
  RecordProperty("sizeof_ReadOp", static_cast<int>(sizeof(kvikio::experimental::detail::ReadOp)));
  RecordProperty("alignof_ReadOp", static_cast<int>(alignof(kvikio::experimental::detail::ReadOp)));
  RecordProperty("sizeof_SliceDevicePoolNode",
                 static_cast<int>(sizeof(kvikio::experimental::detail::SliceDevicePoolNode)));
  RecordProperty("staged_worker_pool_bytes", static_cast<int>(staged_pool_bytes));

  constexpr std::byte canary{0xA5};
  constexpr std::size_t guard_bytes = 64;
  auto const object                 = std::make_shared<DummyObject const>(4096);
  std::array<std::byte, 64> host_buf{};
  std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, host_buf.size()}, host_buf.data()}};
  CaptureTransport transport;

  auto const make_desc = [&] {
    return kd::prepare_read_desc(transport, nullptr, object, slices, true, kx::IoPriority::HIGH);
  };
  auto const all_canary = [canary](std::span<std::byte const> region) {
    return std::all_of(
      region.begin(), region.end(), [canary](std::byte value) { return value == canary; });
  };

  // (a) Full 480-byte aligned buffer surrounded by leading & trailing guard canary bytes:
  //     inline placement-new succeeds at `buf`, canaries remain untouched, and destroy() succeeds.
  {
    struct GuardedStorage {
      alignas(std::max_align_t) std::array<std::byte, guard_bytes> lead;
      alignas(std::max_align_t) std::array<std::byte, kd::bytes_inline_op_size> buf;
      alignas(std::max_align_t) std::array<std::byte, guard_bytes> trail;
    } storage;
    storage.lead.fill(canary);
    storage.buf.fill(canary);
    storage.trail.fill(canary);

    auto* const op = kd::ReadOp::emplace_into(make_desc(), storage.buf.data(), storage.buf.size());
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(static_cast<void const*>(op), static_cast<void const*>(storage.buf.data()));
    EXPECT_TRUE(all_canary(storage.lead));
    EXPECT_TRUE(all_canary(storage.trail));

    SpinWaiter<std::size_t> waiter;
    op->start_bytes(waiter);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
    EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
    EXPECT_EQ(*waiter.value, host_buf.size());

    op->destroy();
    EXPECT_TRUE(all_canary(storage.lead));
    EXPECT_TRUE(all_canary(storage.trail));
  }

  // (b) Undersized buffer (128 < sizeof(ReadOp)) surrounded by trailing guard canary bytes:
  //     falls back to heap (`op != buf`), leaving ALL 128 bytes + trailing canaries untouched.
  {
    constexpr std::size_t small_bytes = 128;
    static_assert(small_bytes < sizeof(kd::ReadOp));
    alignas(std::max_align_t) std::array<std::byte, small_bytes + guard_bytes> raw;
    raw.fill(canary);

    auto* const op = kd::ReadOp::emplace_into(make_desc(), raw.data(), small_bytes);
    ASSERT_NE(op, nullptr);
    EXPECT_NE(static_cast<void const*>(op), static_cast<void const*>(raw.data()));
    EXPECT_TRUE(all_canary(raw));

    SpinWaiter<std::size_t> waiter;
    op->start_bytes(waiter);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
    EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
    EXPECT_EQ(*waiter.value, host_buf.size());

    op->destroy();
    EXPECT_TRUE(all_canary(raw));
  }

  // (c) Misaligned buffer (`buf + 1`, `storage_size = 480`):
  //     falls back to heap cleanly, leaving all canary bytes untouched, and destroy() frees
  //     cleanly.
  {
    alignas(std::max_align_t) std::array<std::byte, 1 + kd::bytes_inline_op_size + guard_bytes> raw;
    raw.fill(canary);
    auto* const misaligned = raw.data() + 1;

    auto* const op = kd::ReadOp::emplace_into(make_desc(), misaligned, kd::bytes_inline_op_size);
    ASSERT_NE(op, nullptr);
    EXPECT_NE(static_cast<void const*>(op), static_cast<void const*>(misaligned));
    EXPECT_TRUE(all_canary(raw));

    SpinWaiter<std::size_t> waiter;
    op->start_bytes(waiter);
    transport.last_owner->on_complete();
    ASSERT_TRUE(waiter.wait_once());
    EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
    EXPECT_EQ(*waiter.value, host_buf.size());

    op->destroy();
    EXPECT_TRUE(all_canary(raw));
  }
}

TEST(IoRequestTest, basic_sender_distinguishes_moved_from_logic_error_from_emplace_bad_alloc)
{
  // 1. Live descriptor whose `emplace_into()` returns `nullptr` settles with `std::bad_alloc`.
  {
    kd::BytesRequestDesc failing_desc;
    failing_desc.emplace =
      +[](kd::BytesRequestDesc&&, void*, std::size_t) noexcept -> kd::InlineOp* { return nullptr; };
    auto const outcome = kvikio::test::wait_for(kx::BytesSender{std::move(failing_desc)});
    ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_THROW(std::rethrow_exception(outcome.error), std::bad_alloc);
  }

  // 2. Moved-from sender still settles with `std::logic_error`.
  {
    auto const object = std::make_shared<DummyObject const>(64);
    std::array<std::byte, 64> host_buf{};
    std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, host_buf.size()}, host_buf.data()}};
    CaptureTransport transport;
    kx::BytesSender original{
      kd::prepare_read_desc(transport, nullptr, object, slices, true, kx::IoPriority::HIGH)};
    kx::BytesSender moved{std::move(original)};
    (void)moved;

    auto const outcome = kvikio::test::wait_for(std::move(original));
    ASSERT_EQ(outcome.how, kvikio::test::Outcome<std::size_t>::Kind::ERROR);
    EXPECT_THROW(std::rethrow_exception(outcome.error), std::logic_error);
  }
}

TEST(IoRequestTest, slice_device_tracker_preserves_64bit_slice_indices_without_low32_collision)
{
  static_assert(sizeof(std::size_t) >= 8);
  constexpr std::size_t low_slice      = 0;
  constexpr std::size_t high_slice     = std::size_t{1} << 32;
  constexpr std::size_t expected_bytes = 8192;
  constexpr std::size_t half_bytes     = 4096;

  kd::SliceDeviceStatePool pool{2};
  kd::SliceDeviceTracker tracker;

  EXPECT_FALSE(tracker.record_device_bytes_copied(low_slice, expected_bytes, half_bytes, &pool));
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.capacity() - pool.free_count(), 0U);

  // Must NOT collide with slice 0 on the low 32 bits.
  EXPECT_FALSE(tracker.record_device_bytes_copied(high_slice, expected_bytes, half_bytes, &pool));
  EXPECT_EQ(tracker.active_count(), 2U);
  EXPECT_EQ(pool.capacity() - pool.free_count(), 1U);

  EXPECT_TRUE(tracker.record_device_bytes_copied(low_slice, expected_bytes, half_bytes, &pool));
  EXPECT_EQ(tracker.active_count(), 1U);
  EXPECT_EQ(pool.capacity() - pool.free_count(), 0U);

  EXPECT_TRUE(tracker.record_device_bytes_copied(high_slice, expected_bytes, half_bytes, &pool));
  EXPECT_EQ(tracker.active_count(), 0U);
  EXPECT_EQ(pool.capacity() - pool.free_count(), 0U);
}

TEST(IoRequestTest, read_op_derives_device_target_ignoring_descriptor_tail_padding)
{
  auto const object = std::make_shared<DummyObject const>(65536);
  std::array<std::byte, 4096> host_buf{};
  std::array<std::byte, 4096> dev_buf{};
  CaptureTransport transport;
  transport.device_reads_supported = true;

  auto const run_moved_with_poison =
    [&](
      std::span<kx::ReadSlice const> slices, bool copy_single, std::byte poison, bool expect_dev) {
      auto src = kd::prepare_read_desc(transport,
                                       nullptr,
                                       object,
                                       slices,
                                       copy_single,
                                       kx::IoPriority::HIGH,
                                       {},
                                       kx::DirectIoPolicy::AUTO,
                                       kx::GdsPolicy::AUTO,
                                       nullptr,
                                       0);
      alignas(kd::BytesRequestDesc) std::array<std::byte, sizeof(kd::BytesRequestDesc)> raw{};
      raw.fill(poison);
      auto* const moved = ::new (raw.data()) kd::BytesRequestDesc{std::move(src)};
      InlineReadHolder holder{std::move(*moved)};
      moved->~BytesRequestDesc();

      transport.last_has_device_target = !expect_dev;
      SpinWaiter<std::size_t> waiter;
      holder.op->start_bytes(waiter);
      if (transport.last_owner != nullptr && transport.submit_count > 0) {
        EXPECT_EQ(transport.last_has_device_target, expect_dev);
        auto const tasks = transport.last_owner->tasks_remaining();
        for (std::size_t k = 0; k < tasks; ++k) {
          transport.last_owner->on_complete();
        }
      }
      ASSERT_TRUE(waiter.wait_once());
      EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
    };

  // Single-slice & multi-slice host reads with 0xFF-poisoned tail padding must submit as host-only.
  std::array<kx::ReadSlice, 1> const single_host{
    kx::ReadSlice{{0, host_buf.size()}, host_buf.data()}};
  std::array<kx::ReadSlice, 2> const multi_host{
    kx::ReadSlice{{0, 2048}, host_buf.data()},
    kx::ReadSlice{{2048, 2048}, host_buf.data() + 2048},
  };
  run_moved_with_poison(single_host, true, std::byte{0xFF}, false);
  run_moved_with_poison(multi_host, false, std::byte{0xFF}, false);

  // Single-slice & multi-slice device reads with 0x00-poisoned tail padding must submit as device.
  std::array<kx::ReadSlice, 1> const single_dev{
    kx::ReadSlice{{0, dev_buf.size()}, nullptr, {}, dev_buf.data()}};
  std::array<kx::ReadSlice, 2> const mixed_dev{
    kx::ReadSlice{{0, 2048}, host_buf.data()},
    kx::ReadSlice{{2048, 2048}, nullptr, {}, dev_buf.data()},
  };
  run_moved_with_poison(single_dev, true, std::byte{0x00}, true);
  run_moved_with_poison(mixed_dev, false, std::byte{0x00}, true);

  // 0-byte device slice alongside non-empty host slice must submit as host-only despite 0xFF
  // poison.
  std::array<kx::ReadSlice, 2> const empty_dev_with_host{
    kx::ReadSlice{{0, 0}, nullptr, {}, dev_buf.data()},
    kx::ReadSlice{{0, 2048}, host_buf.data()},
  };
  run_moved_with_poison(empty_dev_with_host, false, std::byte{0xFF}, false);
}

TEST(IoRequestTest, connected_unstarted_batch_read_never_dereferences_borrowed_slices)
{
  auto const object = std::make_shared<DummyObject const>(65536);
  std::array<std::byte, 4096> host_buf{};
  std::array<std::byte, 4096> dev_buf{};
  CaptureTransport transport;
  transport.device_reads_supported = true;

  long const raw_page_sz = ::sysconf(_SC_PAGESIZE);
  ASSERT_GT(raw_page_sz, 0);
  auto const page_sz = static_cast<std::size_t>(raw_page_sz);

  void* page = ::mmap(nullptr, page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(page, MAP_FAILED);
  struct PageGuard {
    void* ptr{nullptr};
    std::size_t bytes{0};
    ~PageGuard()
    {
      if (ptr != nullptr && ptr != MAP_FAILED) { ::munmap(ptr, bytes); }
    }
  } page_guard{page, page_sz};

  auto* const slices_mem = static_cast<kx::ReadSlice*>(page);
  ::new (&slices_mem[0]) kx::ReadSlice{{0, 2048}, host_buf.data()};
  ::new (&slices_mem[1]) kx::ReadSlice{{2048, 2048}, nullptr, {}, dev_buf.data()};
  std::span<kx::ReadSlice const> const borrowed_slices{slices_mem, 2};

  // Create two borrowed batch_read descriptors while `borrowed_slices` is valid.
  auto desc_inline = kd::prepare_read_desc(transport,
                                           nullptr,
                                           object,
                                           borrowed_slices,
                                           /*copy_single_slice=*/false,
                                           kx::IoPriority::HIGH,
                                           {},
                                           kx::DirectIoPolicy::AUTO,
                                           kx::GdsPolicy::AUTO,
                                           nullptr,
                                           0);
  auto desc_heap   = kd::prepare_read_desc(transport,
                                         nullptr,
                                         object,
                                         borrowed_slices,
                                         /*copy_single_slice=*/false,
                                         kx::IoPriority::HIGH,
                                           {},
                                         kx::DirectIoPolicy::AUTO,
                                         kx::GdsPolicy::AUTO,
                                         nullptr,
                                         0);
  auto desc_start  = kd::prepare_read_desc(transport,
                                          nullptr,
                                          object,
                                          borrowed_slices,
                                          /*copy_single_slice=*/false,
                                          kx::IoPriority::HIGH,
                                           {},
                                          kx::DirectIoPolicy::AUTO,
                                          kx::GdsPolicy::AUTO,
                                          nullptr,
                                          0);

  // Immediately revoke access to the borrowed ReadSlice array (simulating caller destroying its
  // slice storage before connecting/destroying an unstarted lazy sender). Any dereference inside
  // `ReadOp::ReadOp()` or `~ReadOp()` triggers an immediate SIGSEGV.
  ASSERT_EQ(::mprotect(page, page_sz, PROT_NONE), 0);

  {
    struct NoopReceiver {
      using receiver_concept = stdexec::receiver_t;
      void set_value(std::size_t) && noexcept {}
      void set_error(std::exception_ptr) && noexcept {}
      void set_stopped() && noexcept {}
    };
    kx::BytesSender sender{std::move(desc_inline)};
    auto op = stdexec::connect(std::move(sender), NoopReceiver{});
    (void)op;
    // Destroy `op` without calling `stdexec::start(op)`.
  }

  {
    // Also exercise the heap-allocated `ReadOp::emplace_into()` fallback while PROT_NONE.
    auto* heap_op = kd::ReadOp::emplace_into(std::move(desc_heap), nullptr, 0);
    ASSERT_NE(heap_op, nullptr);
    heap_op->destroy();
  }

  // Restore readability and verify a started operation still computes `has_device_target` in
  // `start_bytes()` and submits cleanly.
  ASSERT_EQ(::mprotect(page, page_sz, PROT_READ | PROT_WRITE), 0);
  {
    InlineReadHolder holder{std::move(desc_start)};
    transport.last_has_device_target = false;
    SpinWaiter<std::size_t> waiter;
    holder.op->start_bytes(waiter);
    ASSERT_EQ(transport.submit_count, 1U);
    EXPECT_TRUE(transport.last_has_device_target);
    auto const tasks = transport.last_owner->tasks_remaining();
    for (std::size_t k = 0; k < tasks; ++k) {
      transport.last_owner->on_complete();
    }
    ASSERT_TRUE(waiter.wait_once());
    EXPECT_EQ(waiter.result, kd::Outcome::VALUE);
  }
}
