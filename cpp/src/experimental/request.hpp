/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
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
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_types.hpp>

#include "slice_device_tracker.hpp"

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
  std::size_t begin{0};
  std::size_t count{0};

  [[nodiscard]] constexpr bool empty() const noexcept { return count == 0; }
};

/// Build the `MemoryKind::DEVICE` `ReadyChunk` record for @p slice at @p slice_index.
[[nodiscard]] inline ReadyChunk make_device_ready_chunk(std::size_t slice_index,
                                                        ReadSlice const& slice) noexcept
{
  return ReadyChunk{slice_index,
                    slice.id,
                    slice.device_range.value_or(slice.range),
                    MemoryKind::DEVICE,
                    slice.device_buffer};
}

/// Callback invoked on the worker thread before settling a physical operation's credit.
class SliceObserver {
 public:
  virtual void on_slice_progress(std::size_t slice_index,
                                 ReadSlice const& slice,
                                 ByteRange done,
                                 ChunkRange chunks,
                                 bool success) noexcept = 0;

  /// Emit a pre-assembled non-empty batch of `HOST` and/or `DEVICE` ready chunks in one callback.
  virtual void on_ready_batch(std::span<ReadyChunk const> batch) noexcept { (void)batch; }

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
  [[nodiscard]] ObjectImpl const* request_object() const noexcept { return _request_object; }
  [[nodiscard]] SliceObserver* request_observer() const noexcept { return _request_observer; }
  [[nodiscard]] ReadSlice const* request_slices() const noexcept { return _request_slices; }
  [[nodiscard]] CUstream request_stream() const noexcept { return _request_stream; }
  [[nodiscard]] int request_device_id() const noexcept { return _request_device_id; }
  [[nodiscard]] IoPriority request_priority() const noexcept { return _request_priority; }

  /// Publish request-wide immutable metadata shared by all fan-out `RequestNode`s before enqueue.
  void set_request_context(ObjectImpl const* req_object,
                           SliceObserver* req_observer,
                           ReadSlice const* req_slices,
                           IoPriority req_priority,
                           int req_device_id   = -1,
                           CUstream req_stream = nullptr) noexcept
  {
    _request_object    = req_object;
    _request_observer  = req_observer;
    _request_slices    = req_slices;
    _request_stream    = req_stream;
    _request_device_id = req_device_id;
    _request_priority  = req_priority;
  }

  void set_request_device_id(int req_device_id) noexcept { _request_device_id = req_device_id; }
  void set_request_stream(CUstream req_stream) noexcept { _request_stream = req_stream; }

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
   * @brief Stop dispatch and record @p error without retiring a still-active credit.
   *
   * Real errors take precedence over cancellation (`operation_canceled`) so a concurrent stop on
   * another reactor cannot hide an in-flight I/O error. Passing `fatal = true` escalates over an
   * earlier non-fatal error.
   */
  void record_error(ErrorType const& error, bool fatal = false) noexcept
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
  }

  void report_error(ErrorType const& error, bool fatal = false) noexcept
  {
    record_error(error, fatal);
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
  std::exception_ptr _first_exception;
  ObjectImpl const* _request_object{nullptr};
  SliceObserver* _request_observer{nullptr};
  ReadSlice const* _request_slices{nullptr};
  CUstream _request_stream{nullptr};
  int _request_device_id{-1};
  std::atomic<bool> _stopped{false};
  std::atomic<std::uint8_t> _error_level{error_level_none};
  std::atomic_flag _error_lock = ATOMIC_FLAG_INIT;
  IoPriority _request_priority{IoPriority::HIGH};
};

/**
 * @brief Inline queue node holding a contiguous slice range and streaming cursor for one reactor.
 *
 * Borrowed `object` and `slices` live once on `owner` (`RequestCore`) and are kept alive by the
 * owning operation state while this node holds its 1 credit on `owner`. `next` forms the intrusive
 * worker-local scheduling list.
 */
struct RequestNode {
  RequestCore* owner{nullptr};
  RequestNode* next{nullptr};
  std::size_t slice_index{0};
  std::size_t end_index{0};
  std::size_t chunk_cursor{0};
  std::size_t byte_cursor{0};
  std::size_t remaining_bytes_count{0};
  std::uint32_t quantum_ops_used{0};
  /// Worker-private count of active references to this node (1 while queued + 1 per live slot).
  /// When it drops to 0, `device_tracker` overflow nodes are returned to the worker's pool before
  /// settling the final `RequestCore` credit.
  std::uint32_t worker_credits{1};
  SliceDeviceTracker device_tracker{};

  void init(RequestCore& req_owner,
            ObjectImpl const& req_object,
            SliceObserver* req_observer,
            ReadSlice const* req_slices,
            std::size_t begin,
            std::size_t end,
            std::size_t total_bytes,
            std::size_t non_empty_count,
            IoPriority req_priority,
            int req_device_id   = -1,
            CUstream req_stream = nullptr) noexcept
  {
    assert(begin < end);
    assert(req_slices[begin].range.size != 0 && req_slices[end - 1].range.size != 0);
    assert(total_bytes != 0 && non_empty_count != 0);
    (void)non_empty_count;
    req_owner.set_request_context(
      &req_object, req_observer, req_slices, req_priority, req_device_id, req_stream);
    owner                 = &req_owner;
    next                  = nullptr;
    slice_index           = begin;
    end_index             = end;
    chunk_cursor          = 0;
    byte_cursor           = 0;
    remaining_bytes_count = total_bytes;
    quantum_ops_used      = 0;
    worker_credits        = 1;
    device_tracker.reset();
  }

  [[nodiscard]] ObjectImpl const* object() const noexcept { return owner->request_object(); }
  [[nodiscard]] SliceObserver* observer() const noexcept { return owner->request_observer(); }
  [[nodiscard]] ReadSlice const* slices() const noexcept { return owner->request_slices(); }
  [[nodiscard]] CUstream stream() const noexcept { return owner->request_stream(); }
  [[nodiscard]] int device_id() const noexcept { return owner->request_device_id(); }
  [[nodiscard]] IoPriority priority() const noexcept { return owner->request_priority(); }

  [[nodiscard]] bool empty() const noexcept { return slice_index >= end_index; }
  [[nodiscard]] std::size_t remaining_bytes() const noexcept { return remaining_bytes_count; }

  void consume_bytes(std::size_t bytes) noexcept
  {
    assert(bytes <= remaining_bytes_count);
    remaining_bytes_count -= bytes;
  }

  void finish_current_slice() noexcept
  {
    assert(!empty());
    auto const* const req_slices = slices();
    ++slice_index;
    chunk_cursor = 0;
    byte_cursor  = 0;
    while (slice_index < end_index && req_slices[slice_index].range.size == 0) {
      ++slice_index;
    }
  }
};

}  // namespace kvikio::experimental::detail
