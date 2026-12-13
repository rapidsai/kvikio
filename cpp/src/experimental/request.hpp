/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <variant>

#include <kvikio/error.hpp>
#include <kvikio/experimental/io_types.hpp>

namespace kvikio::experimental::detail {

class ObjectImpl;
class RequestCore;

/// Maximum number of reactors a single request fans out to on local io_uring.
inline constexpr std::size_t max_dispatch_fanout = 2;

/// Maximum contiguous bytes covered by one physical read op before splitting (io_uring SQE len is
/// 32-bit; shared by request preparation and planner so multi-op chunk tracking stays in sync).
inline constexpr std::size_t max_contiguous_read_op_bytes = std::size_t{1} << 30;

using ErrorType = std::variant<std::exception_ptr, std::error_code>;

[[nodiscard]] inline std::error_code canceled_error() noexcept
{
  return std::make_error_code(std::errc::operation_canceled);
}

/// Contiguous index range `[begin, begin + count)` into `ReadSlice::host_chunks`.
struct ChunkRange {
  std::uint32_t begin{0};
  std::uint32_t count{0};

  [[nodiscard]] constexpr bool empty() const noexcept { return count == 0; }
};

/// Callback invoked on the worker thread before settling a physical operation's credit.
class SliceObserver {
 public:
  virtual void on_slice_progress(std::size_t slice_index,
                                 ReadSlice const& slice,
                                 ByteRange done,
                                 ChunkRange chunks,
                                 bool success) noexcept = 0;

 protected:
  SliceObserver()  = default;
  ~SliceObserver() = default;
};

/**
 * @brief Credit-based fan-in shared by all active nodes and in-flight physical operations of one
 * logical request.
 *
 * Each enqueued `RequestNode` owns 1 credit while queued or held by a reactor. Launching a
 * non-final physical op adds 1 credit (`add_tasks(1)`) before publishing it; launching the node's
 * final op transfers the node's credit directly to the physical op and drops the node pointer.
 * Each physical op or cancelled node settles exactly 1 credit; settling the last credit calls
 * `resolved()`, after which the owning `Operation` may be destroyed immediately.
 */
class RequestCore {
 public:
  RequestCore(RequestCore const&)            = delete;
  RequestCore& operator=(RequestCore const&) = delete;

  [[nodiscard]] bool should_continue() const noexcept
  {
    return !_stopped.load(std::memory_order_seq_cst);
  }

  [[nodiscard]] std::size_t bytes_requested() const noexcept { return _bytes_requested; }

  [[nodiscard]] std::size_t tasks_remaining() const noexcept
  {
    return _tasks_remaining.load(std::memory_order_acquire);
  }

  /// Publish the initial credit count before enqueueing any node onto a transport. Does not touch
  /// `_stopped` so a concurrent stop callback armed in `Operation::start()` cannot be lost.
  void set_initial_tasks(std::size_t count) noexcept
  {
    _tasks_remaining.store(count, std::memory_order_release);
  }

  /// Add credits when expanding a node or slice, before publishing the derived operations.
  /// Caller must already hold at least one credit so the counter cannot be zero.
  void add_tasks(std::size_t count) noexcept
  {
    if (count == 0) return;
    auto const prev = _tasks_remaining.fetch_add(count, std::memory_order_relaxed);
    assert(prev != 0 && "cannot expand a completed request");
    assert(prev <= std::numeric_limits<std::size_t>::max() - count);
    (void)prev;
  }

  void on_complete() noexcept { settle_one(); }

  /**
   * @brief Settle one credit with @p error.
   *
   * Real errors take precedence over cancellation (`operation_canceled`) so a concurrent stop on
   * another reactor cannot hide an in-flight I/O error. Passing `fatal = true` escalates over an
   * earlier non-fatal error.
   */
  void report_error(ErrorType const& error, bool fatal = false) noexcept
  {
    // A sibling may be queued on a saturated worker that won't otherwise wake until unrelated
    // I/O finishes. Notify it outside the error lock while this credit still owns the request,
    // skipping the pool-wide wakeup when this is already the sole remaining credit.
    if (!_stopped.exchange(true, std::memory_order_seq_cst)) {
      if (_tasks_remaining.load(std::memory_order_acquire) > 1) { on_stop(); }
    }
    if (!is_cancellation(error)) {
      auto const level = fatal ? error_level_fatal : error_level_normal;
      // Fast path avoids spinning when an error at or above this severity is already recorded.
      if (_error_level.load(std::memory_order_acquire) < level) {
        while (_error_lock.test_and_set(std::memory_order_acquire)) {}
        if (_error_level.load(std::memory_order_relaxed) < level) {
          try {
            _first_exception = to_exception_ptr(error);
          } catch (...) {
            _first_exception = std::current_exception();
          }
          _error_level.store(level, std::memory_order_release);
        }
        _error_lock.clear(std::memory_order_release);
      }
    }
    settle_one();
  }

  /// Halt further dispatch and mark stopped unless a real error is recorded. Settles no credit.
  void request_stop() noexcept
  {
    if (!_stopped.exchange(true, std::memory_order_seq_cst)) { on_stop(); }
  }

 protected:
  RequestCore()  = default;
  ~RequestCore() = default;

  void reset_core(std::size_t bytes_requested, std::size_t initial_tasks) noexcept
  {
    _bytes_requested = bytes_requested;
    _tasks_remaining.store(initial_tasks, std::memory_order_relaxed);
    _stopped.store(false, std::memory_order_relaxed);
    _error_level.store(error_level_none, std::memory_order_relaxed);
    _error_lock.clear(std::memory_order_relaxed);
    _first_exception = nullptr;
  }

  /// Called once on the first stop, whether from a stop token or a failed credit.
  virtual void on_stop() noexcept {}

  /// Called once on the thread that settles the last credit, with no lock held.
  virtual void resolved(std::exception_ptr error, bool stopped) noexcept = 0;

  void resolve() noexcept
  {
    // Every `report_error()` finishes publishing `_first_exception` before calling `settle_one()`,
    // which synchronizes-with the last `settle_one()` that enters `resolve()`.
    if (_error_level.load(std::memory_order_acquire) != error_level_none) {
      resolved(std::move(_first_exception), false);
      return;
    }
    if (_stopped.load(std::memory_order_acquire)) {
      resolved(nullptr, true);
      return;
    }
    resolved(nullptr, false);
  }

 private:
  static constexpr std::uint8_t error_level_none   = 0;
  static constexpr std::uint8_t error_level_normal = 1;
  static constexpr std::uint8_t error_level_fatal  = 2;

  [[nodiscard]] static bool is_cancellation(ErrorType const& error) noexcept
  {
    auto const* code = std::get_if<std::error_code>(&error);
    return code != nullptr && *code == std::errc::operation_canceled;
  }

  [[nodiscard]] static std::exception_ptr to_exception_ptr(ErrorType const& error)
  {
    if (auto const* thrown = std::get_if<std::exception_ptr>(&error)) {
      return *thrown != nullptr
               ? *thrown
               : std::make_exception_ptr(std::runtime_error("kvikio: unknown I/O error"));
    }
    auto const ec = std::get<std::error_code>(error);
    if (ec.category() == std::generic_category()) {
      return std::make_exception_ptr(kvikio::GenericSystemError(ec.value(), "kvikio: I/O error"));
    }
    return std::make_exception_ptr(std::system_error(ec, "kvikio: I/O error"));
  }

  void settle_one() noexcept
  {
    auto const prev = _tasks_remaining.fetch_sub(1, std::memory_order_acq_rel);
    assert(prev != 0 && "an I/O task was completed more than once");
    if (prev == 1) { resolve(); }
  }

  std::size_t _bytes_requested{0};
  std::atomic<std::size_t> _tasks_remaining{0};
  std::atomic<bool> _stopped{false};
  std::atomic<std::uint8_t> _error_level{error_level_none};
  std::atomic_flag _error_lock = ATOMIC_FLAG_INIT;
  std::exception_ptr _first_exception;
};

/**
 * @brief Inline queue node holding a contiguous slice range and streaming cursor for one reactor.
 *
 * Borrowed `object` and `slices` are kept alive by the owning operation state while this node
 * holds its 1 credit on `owner`. `next` forms the intrusive worker-local scheduling list.
 */
struct RequestNode {
  RequestCore* owner{nullptr};
  ObjectImpl const* object{nullptr};
  SliceObserver* observer{nullptr};
  RequestNode* next{nullptr};
  ReadSlice const* slices{nullptr};
  std::size_t slice_index{0};
  std::size_t end_index{0};
  std::size_t chunk_cursor{0};
  std::size_t byte_cursor{0};
  std::size_t remaining_bytes_count{0};
  std::size_t remaining_non_empty{0};
  std::size_t quantum_ops_used{0};
  IoPriority priority{IoPriority::HIGH};  ///< never `AUTO` once dispatched

  void init(RequestCore& req_owner,
            ObjectImpl const& req_object,
            SliceObserver* req_observer,
            ReadSlice const* req_slices,
            std::size_t begin,
            std::size_t end,
            std::size_t total_bytes,
            std::size_t non_empty_count,
            IoPriority req_priority) noexcept
  {
    assert(begin < end);
    assert(req_slices[begin].range.size != 0 && req_slices[end - 1].range.size != 0);
    assert(total_bytes != 0 && non_empty_count != 0);
    owner                 = &req_owner;
    object                = &req_object;
    observer              = req_observer;
    next                  = nullptr;
    slices                = req_slices;
    slice_index           = begin;
    end_index             = end;
    chunk_cursor          = 0;
    byte_cursor           = 0;
    remaining_bytes_count = total_bytes;
    remaining_non_empty   = non_empty_count;
    quantum_ops_used      = 0;
    priority              = req_priority;
  }

  [[nodiscard]] bool empty() const noexcept { return slice_index >= end_index; }
  [[nodiscard]] std::size_t remaining_slices() const noexcept { return remaining_non_empty; }
  [[nodiscard]] std::size_t remaining_bytes() const noexcept { return remaining_bytes_count; }

  void consume_bytes(std::size_t bytes) noexcept
  {
    assert(bytes <= remaining_bytes_count);
    remaining_bytes_count -= bytes;
  }

  void finish_current_slice() noexcept
  {
    assert(!empty() && remaining_non_empty != 0);
    --remaining_non_empty;
    ++slice_index;
    chunk_cursor = 0;
    byte_cursor  = 0;
    while (slice_index < end_index && slices[slice_index].range.size == 0) {
      ++slice_index;
    }
  }
};

}  // namespace kvikio::experimental::detail
