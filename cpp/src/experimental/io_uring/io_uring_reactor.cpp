/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/dynamic_staging.hpp"
#include "experimental/io_uring/gpu_staging_planner.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/worker_cuda_context.hpp"

namespace kvikio::experimental::detail {

namespace {

constexpr std::size_t default_num_slots      = 64;
constexpr std::size_t min_rotation_quantum   = 8;
constexpr std::size_t max_thread_name_length = 15;  // Linux pthread_setname_np limit
constexpr std::chrono::microseconds copy_poll_interval{50};
constexpr std::chrono::milliseconds drain_backoff_initial{1};
constexpr std::chrono::milliseconds drain_backoff_max{100};
constexpr std::uint64_t wake_user_data          = LIBURING_UDATA_TIMEOUT - 1;
constexpr std::uint64_t wake_cancel_user_data   = LIBURING_UDATA_TIMEOUT - 2;
constexpr std::uint32_t wake_awake              = 0;
constexpr std::uint32_t wake_sleeping_has_slots = 1;
constexpr std::uint32_t wake_sleeping_full      = 2;

static_assert(max_slices_per_pass == default_num_slots,
              "max_slices_per_pass must match the reactor's default slot cap");
static_assert(max_events_per_bucket == default_num_slots,
              "max_events_per_bucket must match the reactor's default slot cap");

[[nodiscard]] constexpr bool is_fixed_buffer_error(int errc) noexcept
{
  return errc == EINVAL || errc == EFAULT || errc == ENOBUFS || errc == ENOMEM ||
         errc == EOPNOTSUPP;
}

[[nodiscard]] std::exception_ptr make_cuda_error(CUresult code, std::string_view context) noexcept
{
  try {
    return std::make_exception_ptr(CudaError(code, context));
  } catch (...) {
    return std::current_exception();
  }
}

[[nodiscard]] std::exception_ptr make_invalid_arg_error(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(std::invalid_argument(what));
  } catch (...) {
    return std::current_exception();
  }
}

[[nodiscard]] constexpr std::size_t effective_slices_per_pass(std::size_t configured) noexcept
{
  return configured == 0 ? std::numeric_limits<std::size_t>::max() : configured;
}

[[nodiscard, maybe_unused]] std::string describe(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
  }
  return "unknown error";
}

// Formatting and initializing the logger can throw. Neither may interrupt a drain.
template <typename Log>
void log_best_effort(Log&& log) noexcept
{
  try {
    log();
  } catch (...) {
  }
}

/// Non-atomic worker-private free-list of slot indices (zero allocations after construction;
/// sized to the configured slot capacity at construction).
class LocalSlotPool {
 public:
  explicit LocalSlotPool(std::size_t capacity)
  {
    assert(capacity >= 1);
    _free.reserve(capacity);
    for (std::size_t i = capacity; i > 0; --i) {
      _free.push_back(static_cast<int>(i - 1));
    }
  }

  [[nodiscard]] int try_acquire() noexcept
  {
    if (_free.empty()) return -1;
    int const idx = _free.back();
    _free.pop_back();
    return idx;
  }

  void release(int idx) noexcept
  {
    assert(idx >= 0 && _free.size() < _free.capacity());
    _free.push_back(idx);
  }

  [[nodiscard]] bool empty() const noexcept { return _free.empty(); }

 private:
  std::vector<int> _free;
};

/// Single-threaded intrusive FIFO list of `RequestNode*` (zero heap allocations, O(1) rotation
/// and in-place cancellation sweep).
class IntrusiveNodeList {
 public:
  [[nodiscard]] bool empty() const noexcept { return _head == nullptr; }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }
  [[nodiscard]] RequestNode* front() const noexcept { return _head; }

  void push_front(RequestNode* node) noexcept
  {
    assert(node != nullptr && node->next == nullptr);
    node->next = _head;
    _head      = node;
    if (_tail == nullptr) { _tail = node; }
    ++_size;
  }

  void push_back(RequestNode* node) noexcept
  {
    assert(node != nullptr && node->next == nullptr);
    if (_tail != nullptr) {
      _tail->next = node;
    } else {
      _head = node;
    }
    _tail = node;
    ++_size;
  }

  [[nodiscard]] RequestNode* pop_front() noexcept
  {
    if (_head == nullptr) return nullptr;
    auto* const node = _head;
    _head            = node->next;
    if (_head == nullptr) { _tail = nullptr; }
    node->next = nullptr;
    --_size;
    return node;
  }

  void prepend(IntrusiveNodeList& other) noexcept
  {
    if (other.empty()) return;
    if (empty()) {
      _head = other._head;
      _tail = other._tail;
    } else {
      other._tail->next = _head;
      _head             = other._head;
    }
    _size += other._size;
    other._head = nullptr;
    other._tail = nullptr;
    other._size = 0;
  }

  void append(IntrusiveNodeList& other) noexcept
  {
    if (other.empty()) return;
    if (empty()) {
      _head = other._head;
      _tail = other._tail;
    } else {
      _tail->next = other._head;
      _tail       = other._tail;
    }
    _size += other._size;
    other._head = nullptr;
    other._tail = nullptr;
    other._size = 0;
  }

  template <class Predicate, class OnRemoved>
  void remove_if(Predicate&& predicate, OnRemoved&& on_removed) noexcept
  {
    RequestNode* prev = nullptr;
    RequestNode* curr = _head;
    while (curr != nullptr) {
      RequestNode* const next = curr->next;
      if (predicate(*curr)) {
        if (prev != nullptr) {
          prev->next = next;
        } else {
          _head = next;
        }
        if (curr == _tail) { _tail = prev; }
        curr->next = nullptr;
        --_size;
        on_removed(curr);
      } else {
        prev = curr;
      }
      curr = next;
    }
  }

 private:
  RequestNode* _head{nullptr};
  RequestNode* _tail{nullptr};
  std::size_t _size{0};
};

enum class SlotState : std::uint8_t { IDLE, READING, COPYING };

struct IoSlot {
  explicit IoSlot(int index) : index{index} {}

  int index;
  std::size_t bytes_read{0};
  SlotState state{SlotState::IDLE};
  bool use_resume_iovecs{false};
  IoUringOp op;
  IovecVec resume_iovecs;
  RequestNode* node{nullptr};
  GpuSlotState gpu;

  void reset() noexcept
  {
    op.clear();
    resume_iovecs.clear();
    bytes_read        = 0;
    state             = SlotState::IDLE;
    use_resume_iovecs = false;
    node              = nullptr;
    gpu.reset();
  }

  static void strip_trailing_padding(IovecVec& vec, std::size_t pad) noexcept
  {
    while (pad > 0 && !vec.empty()) {
      auto& back = vec.back();
      if (back.iov_len > pad) {
        back.iov_len -= pad;
        pad = 0;
      } else {
        pad -= back.iov_len;
        vec.truncate(vec.size() - 1);
      }
    }
  }

  void fallback_to_buffered() noexcept
  {
    assert(op.file != nullptr);
    // Strip alignment tail padding before retrying on the buffered descriptor.
    if (op.io_range.size > op.expected_bytes) {
      auto const pad = op.io_range.size - op.expected_bytes;
      strip_trailing_padding(op.iovecs, pad);
      op.io_range.size = op.expected_bytes;
    }
    op.fd            = op.file->buffered_fd();
    op.use_direct_io = false;
  }

  bool prepare_remaining_iovecs(std::size_t submission_cap)
  {
    assert(state == SlotState::READING);
    if (bytes_read == 0 && submission_cap == 0) {
      if (op.iovecs.empty()) {
        throw std::logic_error("io_uring reactor: no buffers remain for an unfinished operation");
      }
      use_resume_iovecs = false;
      return false;
    }
    fill_remaining_iovecs(op.iovecs.span(), bytes_read, resume_iovecs);
    if (resume_iovecs.empty()) {
      throw std::logic_error("io_uring reactor: no buffers remain for an unfinished operation");
    }
    bool fell_back = false;
    if (bytes_read != 0 && op.use_direct_io) {
      ByteRange const remaining{op.io_range.offset + bytes_read, op.io_range.size - bytes_read};
      if (!is_direct_io_compatible(remaining, resume_iovecs.span(), op.file->alignment())) {
        auto const pad = op.io_range.size - op.expected_bytes;
        fallback_to_buffered();
        strip_trailing_padding(resume_iovecs, pad);
        fell_back = true;
      }
    }
    if (auto cap = submission_cap; cap != 0) {
      // Test hook: ask for at most `cap` bytes, as if the kernel had stopped there.
      std::size_t keep = 0;
      for (; keep < resume_iovecs.size() && cap > 0; ++keep) {
        resume_iovecs[keep].iov_len = std::min(resume_iovecs[keep].iov_len, cap);
        cap -= resume_iovecs[keep].iov_len;
      }
      resume_iovecs.truncate(keep);
    }
    use_resume_iovecs = true;
    return fell_back;
  }

  void prepare_sqe(io_uring_sqe* sqe, bool fixed_buffers_registered) noexcept
  {
    assert(sqe != nullptr && state == SlotState::READING);
    auto const iovs = use_resume_iovecs ? resume_iovecs.span() : op.iovecs.span();
    assert(!iovs.empty());
    auto const offset        = op.io_range.offset + bytes_read;
    bool const can_use_fixed = fixed_buffers_registered && gpu.allow_fixed &&
                               gpu.staging_block_indices.size() == 1 && bytes_read == 0 &&
                               iovs.size() == 1;
    if (can_use_fixed) {
      auto const& iov = iovs.front();
      io_uring_prep_read_fixed(sqe,
                               op.fd,
                               iov.iov_base,
                               read_sqe_length(iov.iov_len),
                               static_cast<__u64>(offset),
                               gpu.staging_block_indices.front());
      gpu.used_fixed = true;
    } else if (iovs.size() == 1) {
      auto const& iov = iovs.front();
      io_uring_prep_read(
        sqe, op.fd, iov.iov_base, read_sqe_length(iov.iov_len), static_cast<__u64>(offset));
      gpu.used_fixed = false;
    } else {
      io_uring_prep_readv(
        sqe, op.fd, iovs.data(), static_cast<unsigned>(iovs.size()), static_cast<__u64>(offset));
      gpu.used_fixed = false;
    }
    io_uring_sqe_set_data64(sqe, static_cast<__u64>(index));
  }
};

}  // namespace

/// Stack-allocated per-worker event-loop state; owns the ring, slots, staging free-list,
/// per-device CUDA event pool, and priority scheduler.
class IoUringReactor::Worker {
 public:
  Worker(IoUringReactor& reactor, std::stop_token const& stop_token)
    : _reactor{reactor},
      _stop_token{stop_token},
      _ring{static_cast<unsigned>(2 * default_num_slots)},
      _staged_enabled{!reactor._config.staging_blocks.empty() ||
                      reactor._config.dynamic_staging != nullptr},
      _dynamic_partition{reactor._config.dynamic_staging},
      _cuda_ctx_cache{_staged_enabled ? reactor._config.device_id : -1,
                      /*enable_cache=*/_staged_enabled},
      _event_pool{!_staged_enabled ? std::size_t{0}
                                   : (reactor._config.device_id >= 0 ? std::size_t{1}
                                                                     : max_direct_cached_devices)},
      _slice_device_pool{!_staged_enabled ? std::size_t{0} : default_num_slots * 4},
      _staging_blocks{reactor._config.staging_blocks},
      _staging_block_bytes{reactor._config.dynamic_staging != nullptr
                             ? reactor._config.dynamic_staging->block_bytes()
                             : reactor._config.staging_block_bytes},
      _available_slots{default_num_slots},
      _low_service_interval{reactor._config.low_service_interval},
      _low_preempt_tracker{reactor._config.initial_low_preempt_epoch}
  {
    assert(_staging_blocks.empty() || _dynamic_partition == nullptr);
    if (auto const error = _ring.probe_enter(); error != 0) {
      throw std::system_error(
        error,
        std::generic_category(),
        IoUringRing::init_error_hint(error, "io_uring reactor: io_uring_enter failed"));
    }

    // Host-only workers (`!_staged_enabled`) perform 0 CUDA calls and allocate 0 event
    // buckets regardless of `device_id`. Only staged grouped workers bind eagerly at startup.
    if (_staged_enabled) {
      if (reactor._config.device_id >= 0) {
        if (auto const bind_res = _cuda_ctx_cache.bind_primary(reactor._config.device_id);
            bind_res.rc != CUDA_SUCCESS) {
          throw CudaError(bind_res.rc,
                          "failed to bind grouped reactor worker to target CUDA device");
        }
      }

      if (_dynamic_partition != nullptr) {
        _slot_iov_capacity        = std::min(wide_iovec_capacity, std::size_t{64});
        _fixed_buffers_registered = false;
      } else {
        _slot_iov_capacity =
          std::min(wide_iovec_capacity, std::max<std::size_t>(64, _staging_blocks.size()));
        _staging_free.reserve(_staging_blocks.size());
        for (std::size_t i = _staging_blocks.size(); i > 0; --i) {
          _staging_free.push_back(static_cast<int>(i - 1));
        }

        std::vector<::iovec> reg_iovs;
        reg_iovs.reserve(_staging_blocks.size());
        for (void* block : _staging_blocks) {
          reg_iovs.push_back(::iovec{block, _staging_block_bytes});
        }
        _fixed_buffers_registered = _ring.register_buffers(reg_iovs);
      }

      // Pre-allocate H2D copy and ready-notification scratch buffers so hot-path GPU reads
      // perform 0 heap allocations.
      auto const scratch_cap = wide_iovec_capacity + 1;
      _copy_dsts.reserve(scratch_cap);
      _copy_srcs.reserve(scratch_cap);
      _copy_sizes.reserve(scratch_cap);
      _copy_dst_scratch.resize(scratch_cap);
      _copy_src_scratch.resize(scratch_cap);
      _ready_scratch.reserve(scratch_cap + 1);
    }
    _slots.reserve(default_num_slots);
    for (std::size_t index = 0; index < default_num_slots; ++index) {
      auto& slot = _slots.emplace_back(static_cast<int>(index));
      if (_staged_enabled) {
        slot.op.iovecs.reserve(_slot_iov_capacity);
        slot.resume_iovecs.reserve(_slot_iov_capacity);
        if (_dynamic_partition != nullptr) {
          slot.gpu.staging_block_ptrs.reserve(_slot_iov_capacity);
        } else {
          slot.gpu.staging_block_indices.reserve(_slot_iov_capacity);
        }
      }
    }
    _incomplete.reserve(default_num_slots);
    _prepared.reserve(default_num_slots);
    if (_staged_enabled) { _pending_copies.reserve(default_num_slots); }
  }

  ~Worker() noexcept = default;

  void run()
  {
    if (_dynamic_partition != nullptr) {
      _dynamic_partition->on_worker_start(DynamicStagingPartition::clock::now());
    }
    std::exception_ptr fatal_error;
    try {
      while (!_stop_token.stop_requested()) {
        reap_completions();
        poll_copy_completions();
        if (_stop_token.stop_requested()) break;
        resubmit_incomplete();
        if (_stop_token.stop_requested()) break;
        drain_incoming();
        cancel_stopped_work();
        if (_stop_token.stop_requested()) break;
        expand_work();
        if (_stop_token.stop_requested()) break;
        if (!_prepared.empty()) submit_prepared(_prepared.size());

        // A stopped submit may have left SQEs behind. Never let a regular wait flush them.
        if (_stop_token.stop_requested()) break;
        maybe_reclaim_idle_staging();
        publish_gauges();
        if (!wait_for_events()) break;
      }
    } catch (...) {
      fatal_error = std::current_exception();
    }
    drain_on_exit(fatal_error);
  }

 private:
  [[nodiscard]] StagingPoolView staging_pool_view() noexcept
  {
    return StagingPoolView{_staging_blocks,
                           _staging_block_bytes,
                           _slot_iov_capacity,
                           _reactor._config.use_direct_io,
                           &_staging_free};
  }

  void publish_gauges() noexcept
  {
    constexpr auto relaxed = std::memory_order_relaxed;
    auto const depth       = static_cast<std::uint32_t>(_inflight);
    _reactor._gauge_inflight.store(depth, relaxed);
    if (depth > _reactor._gauge_max_inflight.load(relaxed)) {
      _reactor._gauge_max_inflight.store(depth, relaxed);
    }
    _reactor._gauge_local_queued.store(_local_high.size() + _local_low.size(), relaxed);
    _reactor._gauge_requests_started.store(_requests_started, relaxed);
    _reactor._gauge_bytes_submitted.store(_bytes_submitted, relaxed);
    _reactor._gauge_direct_ops_submitted.store(_direct_ops, relaxed);
    _reactor._gauge_direct_fallbacks.store(_direct_fallbacks, relaxed);
    _reactor._gauge_preemptions.store(_preemptions, relaxed);
    _reactor._gauge_low_service_grants.store(_low_service_grants, relaxed);
    _reactor._gauge_slice_device_pool_in_use.store(
      _slice_device_pool.capacity() - _slice_device_pool.free_count(), relaxed);
  }

  void enqueue_local(RequestNode* node) noexcept
  {
    if (needs_dynamic_staging(*node)) { ++_queued_staged; }
    if (node->priority() == IoPriority::LOW) {
      _local_low.push_back(node);
    } else {
      _local_high.push_back(node);
    }
    ++_requests_started;
    // Another blocked request cannot unblock a stalled queue. Keep it queued until a block
    // returns or runnable work arrives, instead of rescanning the backlog on each arrival.
    if (_stalled_on_staging && !node_is_runnable_now(*node)) { return; }
    _may_expand         = true;
    _stalled_on_staging = false;
  }

  void drain_incoming() noexcept
  {
    auto* fifo = _reactor._incoming.drain_fifo();
    while (fifo != nullptr) {
      auto* const next = fifo->next;
      fifo->next       = nullptr;
      if (!fifo->owner->should_continue()) {
        cancel_node(fifo, canceled_error());
      } else {
        enqueue_local(fifo);
      }
      fifo = next;
    }
  }

  void release_node_worker_credit(RequestNode* node) noexcept
  {
    if (node == nullptr) { return; }
    assert(node->worker_credits > 0);
    if (--node->worker_credits == 0) { node->device_tracker.release_all(&_slice_device_pool); }
  }

  [[nodiscard]] bool needs_dynamic_staging(RequestNode const& node) const noexcept
  {
    if (_dynamic_partition == nullptr || node.empty()) { return false; }
    auto const& slice = node.slices()[node.slice_index];
    return slice.device_buffer != nullptr && slice.host_buffer == nullptr &&
           slice.host_chunks.empty();
  }

  void maybe_reclaim_idle_staging() noexcept
  {
    if (_dynamic_partition == nullptr) { return; }
    if (_dynamic_partition->poll_idle_reclaim(_queued_staged != 0U)) {
      _cuda_ctx_cache.mark_user_callback_ran();
    }
  }

  void release_staging_blocks(IoSlot& slot) noexcept
  {
    if (_dynamic_partition != nullptr) {
      if (slot.gpu.staging_block_ptrs.empty()) { return; }
      _dynamic_partition->release_blocks(slot.gpu.staging_block_ptrs);
      slot.gpu.staging_block_ptrs.clear();
      if (!_dynamic_partition->is_parked_and_waiting()) {
        _stalled_on_staging = false;
        _may_expand         = true;
      }
      return;
    }
    if (slot.gpu.staging_block_indices.empty()) { return; }
    for (int const blk_idx : slot.gpu.staging_block_indices) {
      assert(blk_idx >= 0 && static_cast<std::size_t>(blk_idx) < _staging_blocks.size());
      assert(_staging_free.size() < _staging_blocks.size());
      _staging_free.push_back(blk_idx);
    }
    slot.gpu.staging_block_indices.clear();
    _stalled_on_staging = false;
    _may_expand         = true;
  }

  CUresult release_copy_event(IoSlot& slot,
                              bool destroy_event = false,
                              bool driver_dead   = false) noexcept
  {
    CUevent const ev = std::exchange(slot.gpu.copy_event, nullptr);
    if (ev == nullptr || driver_dead) { return CUDA_SUCCESS; }
    if (!destroy_event && !slot.gpu.copy_event_owned) {
      _event_pool.release(std::max(0, slot.gpu.copy_device_id), ev);
      return CUDA_SUCCESS;
    }
    if (slot.gpu.copy_ctx != nullptr) {
      auto const bind = _cuda_ctx_cache.bind_context(slot.gpu.copy_ctx, slot.gpu.copy_device_id);
      if (bind.rc != CUDA_SUCCESS) { return bind.rc; }
    }
    try {
      return kvikio::cudaAPI::instance().EventDestroy(ev);
    } catch (...) {
      return CUDA_ERROR_UNKNOWN;
    }
  }

  CUresult release_slot_context(IoSlot& slot, bool driver_dead) noexcept
  {
    if (driver_dead) { _cuda_ctx_cache.clear_cache_without_release(); }
    if (!std::exchange(slot.gpu.owns_primary_ctx, false)) { return CUDA_SUCCESS; }
    CUcontext const ctx = std::exchange(slot.gpu.copy_ctx, nullptr);
    if (driver_dead) { return CUDA_SUCCESS; }
    return _cuda_ctx_cache.release_slot_primary(ctx, slot.gpu.copy_device);
  }

  void suppress_slot_device(IoSlot& slot) noexcept
  {
    if (!slot.gpu.needs_h2d || slot.gpu.device_settled || slot.node == nullptr ||
        slot.op.slice == nullptr || slot.op.observer == nullptr) {
      return;
    }
    slot.gpu.device_settled = true;
    auto const expected     = slot.op.slice->device_range.value_or(slot.op.slice->range).size;
    auto const failed       = slot.gpu.device_copy_range.size;
    slot.node->device_tracker.suppress_device_slice(
      slot.op.slice_index, expected, failed, &_slice_device_pool);
  }

  void release_slot(IoSlot& slot) noexcept
  {
    assert(slot.state != SlotState::IDLE);
    release_copy_event(slot);
    release_slot_context(slot, /*driver_dead=*/false);
    release_staging_blocks(slot);
    int const idx = slot.index;
    slot.reset();
    _available_slots.release(idx);
  }

  /// Emit completed valid `HOST` targets for a dual-target slot (and optionally `DEVICE` if
  /// @p notify_device is true) in a single `on_ready_batch` callback wherever possible.
  void emit_device_or_dual_ready(IoSlot& slot, bool emit_host, bool notify_device) noexcept
  {
    if (slot.op.observer == nullptr || slot.op.slice == nullptr) { return; }
    auto const& slice      = *slot.op.slice;
    auto const slice_index = slot.op.slice_index;

    if (!emit_host) {
      if (notify_device) {
        _ready_scratch.clear();
        _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice));
        slot.op.observer->on_ready_batch(_ready_scratch);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      return;
    }

    if (slice.host_chunks.empty()) {
      bool const whole_slice = (slot.gpu.logical_range.size == slice.range.size);
      if (!whole_slice) {
        slot.op.observer->on_slice_progress(slice_index, slice, slot.gpu.logical_range, {}, true);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      _ready_scratch.clear();
      if (whole_slice) {
        _ready_scratch.push_back(
          ReadyChunk{slice_index, slice.id, slice.range, MemoryKind::HOST, slice.host_buffer});
      }
      if (notify_device) { _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice)); }
      if (!_ready_scratch.empty()) {
        slot.op.observer->on_ready_batch(_ready_scratch);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      return;
    }

    // Scatter `host_chunks`: batch all unpublished chunks of this op plus optional `DEVICE`.
    _ready_scratch.clear();
    auto const first = slot.op.published_chunks;
    auto const count = slot.op.chunks.count;
    for (std::size_t offset = first; offset < count; ++offset) {
      auto const& chunk = slice.host_chunks[slot.op.chunks.begin + offset];
      _ready_scratch.push_back(
        ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data});
    }
    slot.op.published_chunks = count;
    if (notify_device) { _ready_scratch.push_back(make_device_ready_chunk(slice_index, slice)); }
    if (!_ready_scratch.empty()) {
      slot.op.observer->on_ready_batch(_ready_scratch);
      _cuda_ctx_cache.mark_user_callback_ran();
    }
  }

  /// Fail a slot whose disk read never launched H2D (no GPU work accesses its buffers).
  void settle_slot_reading_error(IoSlot& slot,
                                 ErrorType const& error,
                                 bool publish_filled_host = true) noexcept
  {
    if (slot.state == SlotState::IDLE) { return; }
    if (slot.gpu.needs_h2d) { suppress_slot_device(slot); }
    if (slot.gpu.has_host_target && slot.gpu.needs_h2d && publish_filled_host &&
        slot.bytes_read > 0) {
      slot.op.publish_filled_chunks(slot.bytes_read);
    }
    release_copy_event(slot);
    release_slot_context(slot, /*driver_dead=*/false);
    release_staging_blocks(slot);
    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    slot.op.finish_error(error);
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
  }

  /// Complete a pure-device or dual-target slot once its H2D copy has landed on the GPU and its
  /// event/context cleanup has succeeded without error.
  void finish_device_copy_success(IoSlot& slot) noexcept
  {
    release_staging_blocks(slot);

    bool notify_device = false;
    if (slot.gpu.needs_h2d && !slot.gpu.device_settled && slot.op.slice != nullptr &&
        slot.op.observer != nullptr) {
      slot.gpu.device_settled = true;
      auto const expected     = slot.op.slice->device_range.value_or(slot.op.slice->range).size;
      if (slot.node != nullptr) {
        notify_device = slot.node->device_tracker.record_device_bytes_copied(
          slot.op.slice_index, expected, slot.gpu.device_copy_range.size, &_slice_device_pool);
      } else {
        notify_device = (slot.gpu.device_copy_range.size >= expected);
      }
    }

    emit_device_or_dual_ready(slot, /*emit_host=*/slot.gpu.has_host_target, notify_device);

    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    slot.op.settle_success_no_notify();
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
    _may_expand = true;
  }

  // Stop siblings on first failure, but keep this slot's credit until DMA has stopped.
  // Repeated poll failures must not allocate an exception on every tick.
  bool record_copy_error(IoSlot& slot, CUresult rc, char const* context) noexcept
  {
    if (rc == CUDA_SUCCESS) { return false; }
    bool const fatal = is_fatal_report_cuda_error(rc);
    if (slot.gpu.copy_error != CUDA_SUCCESS &&
        (!fatal || is_fatal_report_cuda_error(slot.gpu.copy_error))) {
      return false;
    }
    slot.gpu.copy_error = rc;
    suppress_slot_device(slot);
    slot.op.coordinator->record_error(make_cuda_error(rc, context), fatal);
    return true;
  }

  // Notify only while the copy is still outstanding, outside the coordinator's error lock.
  // A user callback may change the worker's CUDA context. Rebind before the next CUDA query.
  bool report_pending_fault(IoSlot& slot, CUresult rc, char const* context) noexcept
  {
    if (!record_copy_error(slot, rc, context)) { return false; }
    auto const& callback = _reactor._config.on_cuda_fault;
    if (callback.invoke == nullptr) { return false; }
    callback.invoke(slot.gpu.copy_device_id, rc, callback.user_data);
    _cuda_ctx_cache.mark_user_callback_ran();
    return true;
  }

  /// Called before any DMA, or once the target event, stream or driver proves DMA has stopped.
  /// Merge cleanup errors before publishing DEVICE or retiring the final credit.
  void settle_device_copy(IoSlot& slot, CUresult rc, char const* context) noexcept
  {
    record_copy_error(slot, rc, context);
    bool const driver_dead = is_driver_dead_cuda_error(rc);
    bool const destroy     = slot.gpu.copy_error != CUDA_SUCCESS;
    auto const event_rc    = release_copy_event(slot, destroy, driver_dead);
    record_copy_error(slot, event_rc, "release copy event");
    auto const detach_rc =
      release_slot_context(slot, driver_dead || is_driver_dead_cuda_error(event_rc));
    record_copy_error(slot, detach_rc, "release slot CUDA context");
    if (slot.gpu.copy_error == CUDA_SUCCESS) {
      finish_device_copy_success(slot);
      return;
    }

    release_staging_blocks(slot);

    if (slot.gpu.has_host_target) {
      emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
    }

    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    slot.op.finish_recorded_error();
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
    _may_expand = true;
  }

  /// Complete a dual-target slot rejected before H2D launch (e.g. unpinned caller host buffer).
  void finish_device_copy_invalid_arg(IoSlot& slot, char const* msg) noexcept
  {
    suppress_slot_device(slot);
    release_copy_event(slot);
    auto const detach_rc = release_slot_context(slot, /*driver_dead=*/false);
    release_staging_blocks(slot);
    if (slot.gpu.has_host_target) {
      emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
    }
    auto* const req_node = std::exchange(slot.node, nullptr);
    release_node_worker_credit(req_node);
    if (is_fatal_report_cuda_error(detach_rc)) {
      slot.op.finish_error(make_cuda_error(detach_rc, "release slot CUDA context"),
                           /*fatal_cuda_error=*/true);
    } else {
      slot.op.finish_error(make_invalid_arg_error(msg));
    }
    _cuda_ctx_cache.mark_user_callback_ran();
    release_slot(slot);
    _may_expand = true;
  }

  /// Transition a completed `READING` slot with `slot.gpu.needs_h2d == true` into async H2D copy.
  void start_device_copy(IoSlot& slot) noexcept
  {
    if (_stop_token.stop_requested() || !slot.op.coordinator->should_continue()) {
      suppress_slot_device(slot);
      release_staging_blocks(slot);
      if (slot.gpu.has_host_target) {
        emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
      }
      auto* const req_node = std::exchange(slot.node, nullptr);
      release_node_worker_credit(req_node);
      slot.op.finish_error(canceled_error());
      _cuda_ctx_cache.mark_user_callback_ran();
      release_slot(slot);
      _may_expand = true;
      return;
    }

    int const device_id   = slot.gpu.copy_device_id >= 0 ? slot.gpu.copy_device_id : 0;
    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      settle_device_copy(slot, CUDA_ERROR_NO_DEVICE, "cudaAPI");
      return;
    }

    // Pre-launch: bind target device primary context and validate stream/capture/pinnedness.
    auto const primary = _cuda_ctx_cache.acquire_primary(device_id);
    if (primary.rc != CUDA_SUCCESS) {
      settle_device_copy(slot, primary.rc, "cuDevicePrimaryCtxRetain");
      return;
    }

    bool const named_stream   = !kvikio::is_default_cuda_stream(slot.gpu.copy_stream);
    slot.gpu.copy_ctx         = primary.ctx;
    slot.gpu.copy_device      = primary.device;
    slot.gpu.owns_primary_ctx = primary.slot_owned;
    slot.gpu.copy_event_owned = primary.slot_owned;
    auto const bind_res =
      _cuda_ctx_cache.bind_context(primary.ctx, device_id, /*verify_current=*/!named_stream);
    if (bind_res.rc != CUDA_SUCCESS) {
      settle_device_copy(slot, bind_res.rc, "bind worker CUDA context");
      return;
    }

    if (named_stream) {
      CUcontext stream_ctx{nullptr};
      auto const ctx_rc = cuda->StreamGetCtx(slot.gpu.copy_stream, &stream_ctx);
      if (ctx_rc != CUDA_SUCCESS) {
        settle_device_copy(slot, ctx_rc, "cuStreamGetCtx");
        return;
      }
      if (stream_ctx != primary.ctx) {
        settle_device_copy(
          slot,
          CUDA_ERROR_INVALID_CONTEXT,
          "cuStreamGetCtx: named stream must belong to target device primary context");
        return;
      }
    }

    if (auto const cap_rc = check_stream_not_capturing(*cuda, slot.gpu.copy_stream);
        cap_rc != CUDA_SUCCESS) {
      settle_device_copy(slot, cap_rc, "cuStreamIsCapturing");
      return;
    }

    build_h2d_segments(slot.op, slot.gpu, _copy_dsts, _copy_srcs, _copy_sizes);
    if (slot.gpu.has_host_target) {
      if (auto const pin_rc = check_h2d_srcs_pinned(*cuda, _copy_srcs, _copy_sizes);
          pin_rc != CUDA_SUCCESS) {
        if (pin_rc == CUDA_ERROR_INVALID_VALUE) {
          finish_device_copy_invalid_arg(
            slot, "kvikio: dual-target slice requires CUDA page-locked (pinned) host memory");
        } else {
          settle_device_copy(slot, pin_rc, "cuMemHostGetFlags");
        }
        return;
      }
    }

    CUevent ev{nullptr};
    CUresult const ev_rc = slot.gpu.copy_event_owned
                             ? cuda->EventCreate(&ev, CU_EVENT_DISABLE_TIMING)
                             : _event_pool.acquire(device_id, ev);
    if (ev_rc != CUDA_SUCCESS) {
      settle_device_copy(slot, ev_rc, "cuEventCreate");
      return;
    }

    // Alias translation may fail before the first driver copy. Only a copy attempt can leave
    // this slot's buffers in use, including a partially submitted batch on the fallback path.
    slot.gpu.copy_event = ev;
    bool attempted{};
    auto copy_rc = kvikio::detail::submit_memcpy_batch(_copy_dsts,
                                                       _copy_srcs,
                                                       _copy_sizes,
                                                       slot.gpu.copy_stream,
                                                       _copy_dst_scratch,
                                                       _copy_src_scratch,
                                                       attempted,
                                                       primary.needs_host_alias);
    if (!attempted) {
      settle_device_copy(slot, copy_rc, "prepare CUDA copy");
      return;
    }
    char const* copy_op = "cuMemcpyBatchAsync";
    if (copy_rc == CUDA_SUCCESS) {
      copy_op = "cuEventRecord";
      try {
        copy_rc = cuda->EventRecord(ev, slot.gpu.copy_stream);
      } catch (...) {
        copy_rc = CUDA_ERROR_UNKNOWN;
      }
    }
    slot.state = SlotState::COPYING;
    if (copy_rc == CUDA_SUCCESS) {
      slot.gpu.copy_poll_mode = CopyPollMode::EVENT_QUERY;
    } else {
      if (is_fatal_cuda_error(copy_rc)) {
        settle_device_copy(slot, copy_rc, copy_op);
        return;
      }
      if (copy_rc == CUDA_ERROR_INVALID_CONTEXT) { _cuda_ctx_cache.mark_user_callback_ran(); }
      slot.gpu.copy_poll_mode = CopyPollMode::STREAM_QUERY;
      report_pending_fault(slot, copy_rc, copy_op);
    }
    _pending_copies.push_back(slot.index);
  }

  /// Poll one `COPYING` slot; returns true iff the slot settled and was released.
  [[nodiscard]] bool try_complete_copy_slot(IoSlot& slot) noexcept
  {
    // Another slot can consume the worker-wide dirty flag between polls of this event.
    bool const verify_current = kvikio::is_default_cuda_stream(slot.gpu.copy_stream) ||
                                slot.gpu.copy_poll_mode == CopyPollMode::RECHECK_EVENT;
    auto const bind_res =
      _cuda_ctx_cache.bind_context(slot.gpu.copy_ctx, slot.gpu.copy_device_id, verify_current);
    if (bind_res.rc != CUDA_SUCCESS) {
      // A failed switch can report an asynchronous error from the previous context.
      // Only driver-wide death proves that this slot's DMA has stopped here.
      if (bind_res.driver_dead) {
        settle_device_copy(slot, bind_res.rc, "bind worker CUDA context");
        return true;
      }
      report_pending_fault(slot, bind_res.rc, "bind worker CUDA context");
      return false;
    }

    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      return false;
    }

    if (slot.gpu.copy_poll_mode != CopyPollMode::STREAM_QUERY) {
      slot.gpu.copy_poll_mode = CopyPollMode::EVENT_QUERY;
      auto const ev_rc        = cuda->EventQuery(slot.gpu.copy_event);
      if (ev_rc == CUDA_ERROR_NOT_READY) { return false; }
      if (ev_rc == CUDA_SUCCESS || is_fatal_cuda_error(ev_rc)) {
        settle_device_copy(slot, ev_rc, "cuEventQuery");
        return true;
      }
      if (ev_rc == CUDA_ERROR_INVALID_CONTEXT) {
        _cuda_ctx_cache.mark_user_callback_ran();
        if (!bind_res.freshly_bound) {
          slot.gpu.copy_poll_mode = CopyPollMode::RECHECK_EVENT;
          return false;
        }
      }
      // Keep polling the recorded event. The stream may contain unrelated later work.
      // If the event keeps failing, a successful query of the same stream also proves safety.
      if (report_pending_fault(slot, ev_rc, "cuEventQuery")) { return false; }
    }

    auto const stream_rc = cuda->StreamQuery(slot.gpu.copy_stream);
    if (stream_rc == CUDA_SUCCESS || is_fatal_cuda_error(stream_rc)) {
      settle_device_copy(slot, stream_rc, "cuStreamQuery");
      return true;
    }
    if (stream_rc != CUDA_ERROR_NOT_READY) {
      report_pending_fault(slot, stream_rc, "cuStreamQuery");
    }
    if (stream_rc == CUDA_ERROR_INVALID_CONTEXT) { _cuda_ctx_cache.mark_user_callback_ran(); }
    return false;
  }

  void poll_copy_completions() noexcept
  {
    if (_pending_copies.empty()) { return; }
    std::size_t write_idx = 0;
    for (std::size_t read_idx = 0; read_idx < _pending_copies.size(); ++read_idx) {
      int const slot_idx = _pending_copies[read_idx];
      auto& slot         = _slots[static_cast<std::size_t>(slot_idx)];
      if (slot.state != SlotState::COPYING) { continue; }
      if (!try_complete_copy_slot(slot)) { _pending_copies[write_idx++] = slot_idx; }
    }
    _pending_copies.resize(write_idx);
  }

  void cancel_node(RequestNode* node, ErrorType const& error, bool fatal = false) noexcept
  {
    auto const bytes  = node->remaining_bytes();
    auto* const owner = node->owner;
    _reactor._queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);

    if (node->observer() != nullptr && !node->empty() &&
        (node->chunk_cursor != 0 || node->byte_cursor != 0)) {
      auto const& slice = node->slices()[node->slice_index];
      if (slice.device_buffer != nullptr) {
        std::size_t const rem_begin =
          !slice.host_chunks.empty()
            ? (slice.host_chunks[node->chunk_cursor].range.offset + node->byte_cursor)
            : (slice.range.offset + node->byte_cursor);
        std::size_t const rem_end = slice.range.end();
        auto const dev_range      = slice.device_range.value_or(slice.range);
        auto const isect_begin    = std::max(rem_begin, dev_range.offset);
        auto const isect_end      = std::min(rem_end, dev_range.end());
        if (isect_end > isect_begin) {
          node->device_tracker.suppress_device_slice(
            node->slice_index, dev_range.size, isect_end - isect_begin, &_slice_device_pool);
        }
      }
    }

    if (_dynamic_partition != nullptr && node == _dynamic_wait_node) {
      _dynamic_wait_node = nullptr;
      _dynamic_partition->cancel_parked_head();
    }

    release_node_worker_credit(node);
    // Settling the node's single credit may destroy `Operation` immediately; touch nothing on
    // `node` afterwards.
    owner->report_error(error, fatal);
    _cuda_ctx_cache.mark_user_callback_ran();
  }

  void clear_low_grant() noexcept
  {
    _low_grant_node     = nullptr;
    _low_grant_ops_left = 0;
  }

  void clear_low_queue_state() noexcept
  {
    clear_low_grant();
    _low_preempt_tracker.reset_empty();
    _low_pass_blocker    = nullptr;
    _high_turns_over_low = 0;
  }

  [[nodiscard]] bool staging_available_now() const noexcept
  {
    if (_dynamic_partition != nullptr) { return !_dynamic_partition->is_parked_and_waiting(); }
    return !_staging_free.empty();
  }

  [[nodiscard]] bool node_is_runnable_now(RequestNode const& node) const noexcept
  {
    if (!_staged_enabled || node.empty()) { return true; }
    if (_dynamic_partition != nullptr) {
      if (!_dynamic_partition->is_parked_and_waiting() &&
          (_dynamic_wait_node == nullptr || _dynamic_wait_node == &node)) {
        return true;
      }
    } else if (!_staging_free.empty()) {
      return true;
    }
    auto const& cur_slice = node.slices()[node.slice_index];
    bool const has_host_target =
      (cur_slice.host_buffer != nullptr || !cur_slice.host_chunks.empty());
    return has_host_target || cur_slice.device_buffer == nullptr;
  }

  void cancel_stopped_work() noexcept
  {
    auto const epoch = _reactor._stop_epoch.load(std::memory_order_seq_cst);
    if (epoch == _scanned_stop_epoch) return;
    // Record the observed epoch before sweeping so a stop arriving concurrently bumps `_stop_epoch`
    // past `_scanned_stop_epoch` and triggers another pass.
    _scanned_stop_epoch = epoch;

    bool removed_runnable_high  = false;
    bool any_runnable_high_left = false;
    bool any_runnable_low_left  = false;
    bool removed_grant_owner    = false;
    bool removed_low_blocker    = false;
    bool removed_dynamic_wait   = false;

    auto const stopped = [](RequestNode const& node) noexcept {
      return !node.owner->should_continue();
    };
    _local_high.remove_if(
      [&](RequestNode const& node) noexcept {
        if (stopped(node)) { return true; }
        if (!any_runnable_high_left && node_is_runnable_now(node)) {
          any_runnable_high_left = true;
        }
        return false;
      },
      [&](RequestNode* node) noexcept {
        if (needs_dynamic_staging(*node)) { --_queued_staged; }
        if (node == _dynamic_wait_node) { removed_dynamic_wait = true; }
        if (!removed_runnable_high && node_is_runnable_now(*node)) { removed_runnable_high = true; }
        cancel_node(node, canceled_error());
      });
    _local_low.remove_if(
      [&](RequestNode const& node) noexcept {
        if (stopped(node)) { return true; }
        if (!any_runnable_low_left && node_is_runnable_now(node)) { any_runnable_low_left = true; }
        return false;
      },
      [&](RequestNode* node) noexcept {
        // Compare tracked pointers and clear preemption marks before `cancel_node` may destroy
        // `node`.
        if (needs_dynamic_staging(*node)) { --_queued_staged; }
        if (node == _dynamic_wait_node) { removed_dynamic_wait = true; }
        if (node == _low_grant_node) {
          removed_grant_owner = true;
          clear_low_grant();
        }
        if (node == _low_pass_blocker) {
          removed_low_blocker = true;
          _low_pass_blocker   = nullptr;
        }
        _low_preempt_tracker.clear_mark(*node);
        cancel_node(node, canceled_error());
      });
    if (_local_low.empty()) { clear_low_queue_state(); }

    if (removed_dynamic_wait && _dynamic_partition != nullptr) {
      if (_queued_staged == 0U) {
        _dynamic_partition->flush_unused_reservation();
      } else {
        // Only a queued staging successor gained a new chance to run.
        _may_expand         = true;
        _stalled_on_staging = false;
      }
    }

    bool const no_runnable_high_left = !any_runnable_high_left;
    bool const low_runnable_now =
      any_runnable_low_left &&
      (no_runnable_high_left ||
       (_low_service_interval != 0 && _high_turns_over_low >= _low_service_interval));
    if (_low_pass_blocker == nullptr &&
        ((removed_runnable_high && no_runnable_high_left && any_runnable_low_left) ||
         ((removed_low_blocker || removed_grant_owner) && low_runnable_now))) {
      _may_expand         = true;
      _stalled_on_staging = false;
    }
  }

  void drain_wake_fd() noexcept
  {
    std::uint64_t value = 0;
    for (;;) {
      auto const rc = ::read(_reactor._wake_fd.get(), &value, sizeof(value));
      if (rc >= 0 || errno != EINTR) break;
    }
  }

  void reap_completions(bool failed = false) noexcept
  {
    auto const count = _ring.peek(_cqes);
    for (auto* cqe : std::span{_cqes.data(), count}) {
      auto const user_data = io_uring_cqe_get_data64(cqe);
      auto const result    = cqe->res;
      _ring.seen(cqe);

      // Defensive guard for internal timeout CQEs; holds no inflight credit.
      if (user_data == LIBURING_UDATA_TIMEOUT) continue;
      // Internal eventfd poll wakeup; holds no inflight credit and must not trigger extra
      // expansion on its own (`drain_incoming()` enables expansion when new work can progress).
      if (user_data == wake_user_data) {
        _wake_armed = false;
        drain_wake_fd();
        continue;
      }

      if (user_data >= _slots.size()) continue;
      auto& slot = _slots[user_data];
      if (slot.state != SlotState::READING || _inflight == 0) continue;
      --_inflight;
      // A partial submit can leave both accepted and unsubmitted slots. After a fatal error
      // keep them all until the last read CQE, even if a late read completed successfully.
      if (failed) continue;
      _may_expand      = true;
      auto const index = slot.index;

      if (result < 0) {
        auto const errc = -result;
        if (errc == EINTR) {
          _incomplete.push_back(index);
        } else if (slot.op.use_direct_io && is_direct_io_runtime_error(errc)) {
          // The file system refused this O_DIRECT read: read it again through the page cache.
          slot.fallback_to_buffered();
          ++_direct_fallbacks;
          if (slot.gpu.used_fixed) { slot.gpu.allow_fixed = false; }
          _incomplete.push_back(index);
        } else if (slot.gpu.used_fixed && is_fixed_buffer_error(errc)) {
          // Kernel rejected READ_FIXED on buffered fd; disable fixed buffers for this ring.
          _fixed_buffers_registered = false;
          slot.gpu.allow_fixed      = false;
          _incomplete.push_back(index);
        } else {
          settle_slot_reading_error(slot, std::error_code{errc, std::generic_category()});
        }
        continue;
      }

      auto const completed = static_cast<std::size_t>(result);
      auto const remaining = slot.op.io_range.size - slot.bytes_read;
      if (completed > remaining) {
        settle_slot_reading_error(
          slot, std::make_error_code(std::errc::io_error), /*publish_filled_host=*/false);
        continue;
      }
      slot.bytes_read += completed;

      if (slot.bytes_read >= slot.op.expected_bytes) {
        bool const is_contiguous_dual = slot.gpu.has_host_target && slot.op.slice != nullptr &&
                                        slot.op.slice->device_buffer != nullptr &&
                                        slot.op.slice->host_chunks.empty();
        if (slot.gpu.needs_h2d) {
          start_device_copy(slot);
        } else if (is_contiguous_dual) {
          emit_device_or_dual_ready(slot, /*emit_host=*/true, /*notify_device=*/false);
          auto* const req_node = std::exchange(slot.node, nullptr);
          release_node_worker_credit(req_node);
          slot.op.settle_success_no_notify();
          _cuda_ctx_cache.mark_user_callback_ran();
          release_slot(slot);
        } else {
          auto* const req_node = std::exchange(slot.node, nullptr);
          release_node_worker_credit(req_node);
          slot.op.finish_success();
          _cuda_ctx_cache.mark_user_callback_ran();
          release_slot(slot);
        }
        continue;
      }
      // Never publish HOST chunks early for an op intersecting `device_range` (GPU will still read
      // them during H2D).
      if (completed > 0 && !slot.gpu.needs_h2d) {
        slot.op.publish_filled_chunks(slot.bytes_read);
        _cuda_ctx_cache.mark_user_callback_ran();
      }
      if (completed == 0) {
        // EOF before the range is filled: the file was truncated after it was opened.
        settle_slot_reading_error(slot, std::make_error_code(std::errc::io_error));
        continue;
      }

      _incomplete.push_back(index);
    }
  }

  void resubmit_incomplete()
  {
    std::size_t submitted_count = 0;
    auto input                  = _incomplete.begin();
    while (input != _incomplete.end() && !_stop_token.stop_requested()) {
      auto& slot = _slots[static_cast<std::size_t>(*input)];
      if (slot.state != SlotState::READING) {
        ++input;
        continue;
      }
      if (!slot.op.coordinator->should_continue()) {
        settle_slot_reading_error(slot, canceled_error());
        ++input;
        continue;
      }
      try {
        // Rebuilding a direct read's suffix can allocate. Keep it inside the slot's error
        // boundary, never in CQE processing (which also runs during shutdown).
        if (slot.prepare_remaining_iovecs(_reactor._config.submission_cap)) { ++_direct_fallbacks; }
        auto* sqe = _ring.get_sqe();
        if (sqe == nullptr) break;
        slot.prepare_sqe(sqe, _fixed_buffers_registered);
        ++submitted_count;
      } catch (...) {
        settle_slot_reading_error(slot, std::current_exception());
      }
      ++input;
    }
    _incomplete.erase(_incomplete.begin(), input);
    if (submitted_count != 0) submit_prepared(submitted_count);
  }

  void submit_prepared(std::size_t count)
  {
    auto const before   = _inflight;
    auto const error    = _ring.submit(count, _inflight, _stop_token);
    auto const accepted = std::min(_inflight - before, _prepared.size());
    // Only initial reads contribute to the gauges (retries leave `_prepared` empty).
    for (std::size_t i = 0; i < accepted; ++i) {
      auto const& op = _slots[static_cast<std::size_t>(_prepared[i])].op;
      _bytes_submitted += op.io_range.size;
      if (op.use_direct_io) { ++_direct_ops; }
    }
    _prepared.clear();
    if (error != 0) {
      throw std::system_error(error, std::generic_category(), "io_uring reactor: io_uring_submit");
    }
  }

  struct ExpandPassResult {
    bool kept{false};
    std::size_t ops_done{0};
    bool stalled_on_staging{false};
  };

  // Expand up to `op_limit` physical operations of `node` directly into free slots. Counting
  // physical ops (rather than only finished slices) ensures large scatter or multi-GiB slices
  // still obey `slices_per_pass` and `low_service_quantum`. `kept` is true while `node` retains
  // remaining work (and its 1 credit); false once `node` is fully consumed or cancelled (caller
  // must not touch `node` afterwards).
  ExpandPassResult expand_node_pass(RequestNode* node, std::size_t op_limit) noexcept
  {
    std::size_t ops_done = 0;
    while (ops_done < op_limit && !_available_slots.empty() && !_stop_token.stop_requested()) {
      if (!node->owner->should_continue()) {
        cancel_node(node, canceled_error());
        return {false, ops_done, false};
      }
      if (node->empty()) {
        auto* const owner = node->owner;
        release_node_worker_credit(node);
        owner->on_complete();
        _cuda_ctx_cache.mark_user_callback_ran();
        return {false, ops_done, false};
      }

      auto const& cur_slice = node->slices()[node->slice_index];
      bool const has_host_target =
        (cur_slice.host_buffer != nullptr || !cur_slice.host_chunks.empty());
      bool const has_device_target = (cur_slice.device_buffer != nullptr);
      if (has_device_target && (!_staged_enabled || _staging_block_bytes == 0)) {
        cancel_node(node, std::make_error_code(std::errc::operation_not_supported));
        return {false, ops_done, false};
      }
      bool const is_pure_device = (!has_host_target && has_device_target);
      if (is_pure_device) {
        if (_dynamic_partition != nullptr) {
          if (_dynamic_partition->is_parked_and_waiting() ||
              (_dynamic_wait_node != nullptr && _dynamic_wait_node != node)) {
            return {true, ops_done, true};
          }
        } else if (_staging_free.empty()) {
          // Backpressure: all staging blocks are held by in-flight reads/H2D copies; yield so
          // host-only / dual-target requests can still make progress while copies drain.
          return {true, ops_done, true};
        }
      }

      int const slot_idx = _available_slots.try_acquire();
      assert(slot_idx >= 0);
      auto& slot = _slots[static_cast<std::size_t>(slot_idx)];
      assert(slot.state == SlotState::IDLE);

      auto const backlog =
        std::max(_reactor._queued_bytes.load(std::memory_order_relaxed), node->remaining_bytes());
      PlanStep step{};
      if (is_pure_device) {
        if (_dynamic_partition != nullptr) {
          struct BindArg {
            WorkerCudaContextCache* cache;
            int device_id;
          } bind_arg{&_cuda_ctx_cache,
                     _reactor._config.device_id >= 0
                       ? _reactor._config.device_id
                       : ((node->device_id() >= 0 &&
                           node->device_id() < static_cast<int>(max_direct_cached_devices))
                            ? node->device_id()
                            : 0)};
          auto const bind_fn = [](void* raw) noexcept -> CUresult {
            auto* const arg = static_cast<BindArg*>(raw);
            return arg->cache->bind_primary(arg->device_id, /*verify_current=*/true).rc;
          };
          auto const dyn = plan_staged_device_op_dynamic(*node,
                                                         slot.op,
                                                         slot.gpu,
                                                         *_dynamic_partition,
                                                         _slot_iov_capacity,
                                                         _reactor._config.use_direct_io,
                                                         backlog,
                                                         bind_fn,
                                                         &bind_arg);
          if (dyn.status == DynamicPlanStatus::PARK) {
            // allocate_blocks ran without the successful refill's context rebind.
            _cuda_ctx_cache.mark_user_callback_ran();
            _dynamic_wait_node = node;
            slot.gpu.reset();
            slot.op.clear();
            _available_slots.release(slot_idx);
            return {true, ops_done, true};
          }
          if (dyn.status == DynamicPlanStatus::FAILED) {
            if (_dynamic_wait_node == node) { _dynamic_wait_node = nullptr; }
            slot.gpu.reset();
            slot.op.clear();
            _available_slots.release(slot_idx);
            cancel_node(node, dyn.error, fatal_staging_error(dyn.error));
            return {false, ops_done, false};
          }
          if (_dynamic_wait_node == node) { _dynamic_wait_node = nullptr; }
          step = dyn.step;
        } else {
          auto staging = staging_pool_view();
          try {
            step = plan_staged_device_op(*node, slot.op, slot.gpu, staging, backlog);
          } catch (...) {
            release_staging_blocks(slot);
            slot.gpu.reset();
            slot.op.clear();
            _available_slots.release(slot_idx);
            cancel_node(node, std::current_exception());
            return {false, ops_done, false};
          }
        }
      } else {
        try {
          step = plan_next_op_into(*node, slot.op, _reactor._config.use_direct_io, backlog);
        } catch (...) {
          slot.op.clear();
          _available_slots.release(slot_idx);
          // `node` still owns its 1 credit, so `cancel_node` safely settles it with the error.
          cancel_node(node, std::current_exception());
          return {false, ops_done, false};
        }
        slot.gpu.logical_range   = ByteRange{slot.op.io_range.offset, slot.op.expected_bytes};
        slot.gpu.has_host_target = true;
        slot.gpu.allow_fixed     = false;
        slot.gpu.used_fixed      = false;
        slot.gpu.device_settled  = false;
        configure_slot_device_intersection(slot.gpu, *node, cur_slice);
      }

      _reactor._queued_bytes.fetch_sub(step.bytes, std::memory_order_relaxed);
      ++ops_done;
      if (node->priority() != IoPriority::LOW) { ++node->quantum_ops_used; }

      bool const node_done = node->empty();
      if (!node_done) {
        // Node retains its 1 credit; mint 1 new credit for this slot before publishing the SQE.
        ++node->worker_credits;
        node->owner->add_tasks(1);
      }
      // If `node_done`, this slot inherits `node`'s 1 credit directly; never touch `node` below.

      slot.node       = node;
      slot.state      = SlotState::READING;
      slot.bytes_read = 0;
      try {
        if (slot.prepare_remaining_iovecs(_reactor._config.submission_cap)) { ++_direct_fallbacks; }
        auto* sqe = _ring.get_sqe();
        if (sqe == nullptr) {
          _incomplete.push_back(slot_idx);
          return {!node_done, ops_done, false};
        }
        slot.prepare_sqe(sqe, _fixed_buffers_registered);
        _prepared.push_back(slot_idx);
      } catch (...) {
        settle_slot_reading_error(slot, std::current_exception(), /*publish_filled_host=*/false);
        if (!node_done) { cancel_node(node, canceled_error()); }
        return {false, ops_done, false};
      }

      if (node_done) { return {false, ops_done, false}; }
    }
    return {true, ops_done, false};
  }

  void expand_work() noexcept
  {
    if (!_may_expand) return;
    // Clear `_low_pass_blocker` only after passing `!_may_expand` so a pure `wake()` early return
    // never erases the blocker recorded by the previous pass.
    _low_pass_blocker = nullptr;

    // Visit each distinct queued HIGH request at most once per pass so concurrent HIGH requests
    // fill free slots and rotate after `_rotation_quantum`. LOW requests drain strictly FIFO at
    // `_local_low.front()` unless staging blocks progress. A due grant promotes the first
    // runnable LOW to the front. A stalled owner can depend on an older LOW spending a ready
    // reservation. Otherwise at most one LOW can bypass per pass, only without runnable HIGH.
    IntrusiveNodeList deferred_high;
    IntrusiveNodeList rotated_high;
    IntrusiveNodeList deferred_low;
    bool bypass_low_ran            = false;
    bool any_low_stalled_this_pass = false;
    bool any_expanded              = false;
    bool any_stalled_on_staging    = false;
    bool any_high_runnable_left    = false;
    bool retry_low                 = false;

    while (!_available_slots.empty() && !_stop_token.stop_requested()) {
      // Restore the whole deferred FIFO in O(1) only when a slot is available.
      // Retrying just its head would move it behind its peers if it parks again.
      if (retry_low) { _local_low.prepend(deferred_low); }
      bool const any_high = !_local_high.empty() || !deferred_high.empty() || !rotated_high.empty();
      bool const any_low  = !_local_low.empty() || !deferred_low.empty();
      if (!any_high && !any_low) {
        clear_low_queue_state();
        break;
      }
      if (!any_low) { clear_low_queue_state(); }

      bool const low_head_ran     = _low_pass_blocker != nullptr;
      bool const continuing_grant = _low_grant_node != nullptr && any_low;
      bool const trigger_grant    = !continuing_grant && any_low && _low_service_interval != 0 &&
                                 _high_turns_over_low >= _low_service_interval;
      bool const want_low = continuing_grant || trigger_grant || !any_high;

      bool serve_low           = want_low;
      bool serving_grant_owner = false;
      bool staging_bypass      = false;
      if (serve_low) {
        if (continuing_grant) {
          if (!low_head_ran && !_local_low.empty() && _local_low.front() == _low_grant_node) {
            serving_grant_owner = true;
          } else if (any_low_stalled_this_pass && _dynamic_wait_node != nullptr &&
                     _local_low.front() == _dynamic_wait_node &&
                     _dynamic_partition->reserved_ready()) {
            // A mixed LOW may hold a grant after its HOST slice bypassed an older
            // parked LOW. Spend the older reservation once so the grant can resume
            // even under continuous HIGH HOST traffic. Preserve the owner's credit.
            staging_bypass = true;
          } else if (!_local_high.empty()) {
            // Grant owner already tried/stalled this pass; let runnable HIGH go first.
            serve_low = false;
          } else if (!any_high_runnable_left && any_low_stalled_this_pass && !low_head_ran &&
                     !bypass_low_ran && !_local_low.empty()) {
            // No runnable HIGH remains and grant owner stalled on staging: allow at most one
            // subsequent host-only LOW to bypass without touching the owner's grant.
            staging_bypass = true;
          } else {
            break;
          }
        } else if (trigger_grant) {
          // No grant owner yet. Skip staging-blocked nodes until one actually makes progress.
          if (!low_head_ran && !bypass_low_ran && !_local_low.empty()) {
            serving_grant_owner = true;
          } else if (!_local_high.empty()) {
            serve_low = false;
          } else {
            break;
          }
        } else {
          if (!low_head_ran && !bypass_low_ran && !_local_low.empty()) {
            staging_bypass = any_low_stalled_this_pass;
          } else {
            break;
          }
        }
      } else if (_local_high.empty()) {
        // Every remaining HIGH request is stalled on staging blocks (none remain runnable): do not
        // let staging-stalled HIGH device requests starve LOW host-only requests while ring slots
        // are free.
        if (!any_high_runnable_left && !low_head_ran && !bypass_low_ran && !_local_low.empty()) {
          serve_low      = true;
          staging_bypass = true;
        } else {
          break;
        }
      }

      auto& queue             = serve_low ? _local_low : _local_high;
      bool const grant_active = serve_low && serving_grant_owner;
      std::size_t limit       = _reactor._slices_per_pass;
      if (grant_active) {
        std::size_t const grant_budget =
          continuing_grant ? _low_grant_ops_left : _reactor._low_service_quantum;
        limit = std::min(limit, grant_budget);
      }

      auto* const node = queue.pop_front();
      // Cache tracked identity and preemption mark before `expand_node_pass` because `!result.kept`
      // may destroy `node` before returning; never read or compare `node` when `!result.kept`.
      bool const was_grant_owner    = (node == _low_grant_node);
      bool const was_preempt_marked = serve_low && _low_preempt_tracker.is_marked(*node);
      bool const had_staging        = staging_available_now();
      if (needs_dynamic_staging(*node)) { --_queued_staged; }
      bool const was_waiter = node == _dynamic_wait_node;
      if (was_waiter && _queued_staged != 0U) {
        // Spend this reservation, then let the scheduler choose the next waiter.
        // Re-parking in the same pass would defeat rotation and protected LOW grants.
        limit = 1U;
      }
      auto const result = expand_node_pass(node, limit);
      if (result.kept && needs_dynamic_staging(*node)) { ++_queued_staged; }
      if (result.ops_done > 0) { any_expanded = true; }
      if (result.stalled_on_staging) { any_stalled_on_staging = true; }

      // The due LOW may already have been deferred behind this reservation.
      // Give it first chance at the next one before another HIGH device parks.
      retry_low = was_waiter && _dynamic_wait_node == nullptr && !was_grant_owner &&
                  any_low_stalled_this_pass && !deferred_low.empty() &&
                  (continuing_grant || (trigger_grant && !serve_low));

      // A later op can take the last block after an earlier node reached its pass limit.
      // Recheck only on that transition. Every node deferred before it used at least one slot.
      if (had_staging && !staging_available_now() && !_local_low.empty()) {
        if (_low_pass_blocker != nullptr && !node_is_runnable_now(*_low_pass_blocker)) {
          _low_pass_blocker         = nullptr;
          any_low_stalled_this_pass = true;
        }
        if (any_high_runnable_left) {
          auto const has_runnable = [&](RequestNode const* it) {
            for (; it != nullptr; it = it->next) {
              if (node_is_runnable_now(*it)) { return true; }
            }
            return false;
          };
          any_high_runnable_left =
            has_runnable(deferred_high.front()) || has_runnable(rotated_high.front());
        }
      }

      if (serve_low) {
        if (!result.kept) {
          if (was_grant_owner) { clear_low_grant(); }
          if (was_preempt_marked) { _low_preempt_tracker.on_consumed_marked(); }
        }
        if (result.ops_done > 0) {
          if (!staging_bypass) { _high_turns_over_low = 0; }
          if (grant_active) {
            if (trigger_grant) {
              ++_low_service_grants;
              auto const rem = _reactor._low_service_quantum -
                               std::min(_reactor._low_service_quantum, result.ops_done);
              if (result.kept && rem > 0) {
                _low_grant_node     = node;
                _low_grant_ops_left = rem;
              } else {
                clear_low_grant();
              }
            } else {
              _low_grant_ops_left -= std::min(_low_grant_ops_left, result.ops_done);
              if (!result.kept || _low_grant_ops_left == 0) { clear_low_grant(); }
            }
          }
          if (staging_bypass || any_low_stalled_this_pass) { bypass_low_ran = true; }
          // Only positive progress updates preemption marks (zero-progress grant attempts preserve
          // any prior non-grant mark).
          if (result.kept) {
            if (grant_active) {
              _low_preempt_tracker.clear_mark(*node);
            } else {
              _low_preempt_tracker.mark(*node);
            }
          }
        }
        if (!result.kept) continue;

        if (node == _low_grant_node) {
          deferred_low.push_front(node);
        } else {
          deferred_low.push_back(node);
        }
        // Reaching the op limit can hide a staging stall at the very next slice.
        if (retry_low || result.stalled_on_staging ||
            (!_local_low.empty() && !node_is_runnable_now(*node))) {
          any_low_stalled_this_pass = true;
        } else {
          _low_pass_blocker = node;
        }
      } else {
        if (result.ops_done > 0) {
          if (_low_preempt_tracker.on_high_progress(_local_low.front(), deferred_low.front())) {
            ++_preemptions;
          }
          if (any_low) { ++_high_turns_over_low; }
        }
        if (!result.kept) continue;
        if (!result.stalled_on_staging && !any_high_runnable_left && !_local_low.empty()) {
          any_high_runnable_left = node_is_runnable_now(*node);
        }
        if (node->quantum_ops_used >= _reactor._rotation_quantum) {
          node->quantum_ops_used = 0;
          rotated_high.push_back(node);
        } else {
          deferred_high.push_back(node);
        }
      }
    }

    _local_high.prepend(deferred_high);
    _local_high.append(rotated_high);
    _local_low.prepend(deferred_low);
    assert(_low_grant_node == nullptr || _local_low.front() == _low_grant_node);
    if (_local_low.empty()) { clear_low_queue_state(); }
    if (_dynamic_partition != nullptr && _queued_staged == 0U) {
      _dynamic_partition->flush_unused_reservation();
    }
    _stalled_on_staging = any_stalled_on_staging && !any_expanded;
  }

  [[nodiscard]] bool can_expand_local_work() const noexcept
  {
    if (_local_high.empty() && _local_low.empty()) { return false; }
    if (_available_slots.empty()) { return false; }
    return !_stalled_on_staging || staging_available_now();
  }

  [[nodiscard]] static int poll_wake_fd(int wake_fd,
                                        std::optional<std::chrono::nanoseconds> timeout,
                                        bool& readable) noexcept
  {
    readable = false;
    ::pollfd pfd{};
    pfd.fd     = wake_fd;
    pfd.events = POLLIN;
    ::timespec ts{};
    ::timespec const* ts_ptr = nullptr;
    if (timeout.has_value()) {
      auto const clamped_ns = timeout->count() > 0 ? timeout->count() : 0LL;
      ts.tv_sec             = static_cast<decltype(ts.tv_sec)>(clamped_ns / 1'000'000'000LL);
      ts.tv_nsec            = static_cast<decltype(ts.tv_nsec)>(clamped_ns % 1'000'000'000LL);
      ts_ptr                = &ts;
    }
    auto const rc = ::ppoll(&pfd, 1, ts_ptr, nullptr);
    if (rc < 0) { return errno == EINTR ? 0 : errno; }
    if (rc == 0) { return 0; }
    if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0) {
      return (pfd.revents & POLLNVAL) != 0 ? EBADF : EIO;
    }
    readable = (pfd.revents & POLLIN) != 0;
    return 0;
  }

  bool wait_for_events()
  {
    if (!_incomplete.empty()) {
      if (_inflight != 0 && _ring.has_pending_taskwork()) {
        if (auto const error = _ring.run_deferred_taskwork(); error != 0) {
          throw std::system_error(
            error, std::generic_category(), "io_uring reactor: io_uring_get_events");
        }
      }
      _may_expand = true;
      return true;
    }
    if (_inflight == 0 && can_expand_local_work()) {
      // Nothing in flight on disk and local work can expand immediately (e.g. a pass only
      // cancelled stopped work or copies just freed staging): keep making progress without sleep.
      _may_expand = true;
      return true;
    }

    // Clear `_may_expand` while waiting on in-flight disk/GPU ops so spurious wakeups cannot
    // expand additional passes; a real CQE (`reap_completions()`), finished copy
    // (`poll_copy_completions()`), or new arrival (`drain_incoming()`) re-enables expansion.
    if (_inflight != 0 || !_pending_copies.empty()) { _may_expand = false; }

    for (;;) {
      poll_copy_completions();
      drain_incoming();
      cancel_stopped_work();
      maybe_reclaim_idle_staging();
      if (_stop_token.stop_requested() || !_reactor._incoming.is_open()) { return false; }

      // Flush pending DEFER_TASKRUN taskwork / CQ overflow with zero submission before any early
      // return, `cq_ready()` check, or `_stop_epoch` loop so continuous inline page-cache
      // completions or cross-reactor stop bursts cannot starve async O_DIRECT completions.
      if (_inflight != 0 && _ring.has_pending_taskwork()) {
        if (auto const error = _ring.run_deferred_taskwork(); error != 0) {
          throw std::system_error(
            error, std::generic_category(), "io_uring reactor: io_uring_get_events");
        }
      }

      if (!_incomplete.empty() || (_may_expand && can_expand_local_work())) { return true; }
      if (_inflight == 0 && _pending_copies.empty() &&
          (!_local_high.empty() || !_local_low.empty()) &&
          (_dynamic_partition == nullptr || !_dynamic_partition->is_parked_and_waiting())) {
        _may_expand         = true;
        _stalled_on_staging = false;
        return true;
      }

      if (_ring.cq_ready() != 0) {
        reap_completions();
        if (_may_expand || !_incomplete.empty() || (_inflight == 0 && _pending_copies.empty())) {
          return true;
        }
        continue;
      }

      auto const stop_epoch = _reactor._stop_epoch.load(std::memory_order_seq_cst);
      auto const sat_epoch  = _reactor._saturated_wake_epoch.load(std::memory_order_seq_cst);
      if (stop_epoch != _seen_stop_epoch || sat_epoch != _seen_saturated_wake_epoch) {
        _seen_stop_epoch           = stop_epoch;
        _seen_saturated_wake_epoch = sat_epoch;
        continue;
      }

      bool const idle_no_io = (_inflight == 0 && _pending_copies.empty());
      if (idle_no_io && _wake_armed) {
        // Disarm any residual `POLL_ADD(wake_fd)` BEFORE publishing sleep state so no subsequent
        // wakeup can be stolen by the old poll CQE; then re-loop to re-check incoming/stop/epochs.
        if (auto const disarm_err =
              _ring.disarm_wake_poll(wake_user_data, wake_cancel_user_data, _wake_armed);
            disarm_err != 0) {
          throw std::system_error(
            disarm_err, std::generic_category(), "io_uring reactor: disarm wake poll");
        }
        drain_wake_fd();
        continue;
      }

      // When all slots are in use (`!has_free_slots`), new requests cannot be submitted until a
      // CQE or H2D copy frees a slot; publish `wake_sleeping_full` so `enqueue()` avoids useless
      // `eventfd` wakeups under saturation while `request_stop()` / `close()` still wakes right
      // away.
      bool const has_free_slots = !_available_slots.empty();
      assert(has_free_slots || _inflight != 0 || !_pending_copies.empty());
      std::uint32_t const sleep_state =
        has_free_slots ? wake_sleeping_has_slots : wake_sleeping_full;

      // Flush gauges updated by `poll_copy_completions()` / `reap_completions()` /
      // `cancel_stopped_work()` inside this wait loop before blocking.
      publish_gauges();

      // Pair the sleep publication and queue/epoch rechecks with producers publishing work or
      // bumping an epoch before loading `_wake` (seq_cst). Closing the queue signals
      // unconditionally.
      _reactor._wake.store(sleep_state, std::memory_order_seq_cst);
      auto const state = _reactor._incoming.peek_state_seq_cst();
      if (state == IntrusiveMpscQueue<RequestNode>::State::CLOSED) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        return false;
      }
      if (has_free_slots && state == IntrusiveMpscQueue<RequestNode>::State::NON_EMPTY) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        continue;
      }
      if (_reactor._stop_epoch.load(std::memory_order_seq_cst) != _seen_stop_epoch ||
          _reactor._saturated_wake_epoch.load(std::memory_order_seq_cst) !=
            _seen_saturated_wake_epoch) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        continue;
      }
      if (_stop_token.stop_requested()) {
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        return false;
      }

      std::optional<std::chrono::nanoseconds> wait_timeout;
      if (!_pending_copies.empty()) { wait_timeout = copy_poll_interval; }
      if (_dynamic_partition != nullptr && _dynamic_partition->has_pending_reclaim_timer()) {
        auto const rem =
          _dynamic_partition->time_until_reclaim(DynamicStagingPartition::clock::now());
        if (rem.has_value()) {
          if (*rem <= std::chrono::nanoseconds{0}) {
            _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
            maybe_reclaim_idle_staging();
            continue;
          }
          wait_timeout = wait_timeout.has_value() ? std::min(*wait_timeout, *rem) : *rem;
        }
      }
      if (_dynamic_partition != nullptr && _dynamic_partition->is_peer_waiting()) {
        auto const rem =
          _dynamic_partition->time_until_peer_wait_recheck(DynamicStagingPartition::clock::now());
        if (rem.has_value()) {
          if (*rem <= std::chrono::nanoseconds{0}) {
            _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
            _may_expand         = true;
            _stalled_on_staging = false;
            return true;
          }
          wait_timeout = wait_timeout.has_value() ? std::min(*wait_timeout, *rem) : *rem;
        }
      }

      if (idle_no_io) {
        // Truly idle (0 disk SQEs in flight, 0 pending H2D copies, wake poll disarmed): block in
        // `::ppoll` on `_wake_fd` instead of `io_uring_submit_and_wait`. Avoids Linux's
        // `io_uring` `in_iowait` accounting across all kernels with zero extra fds, zero locks,
        // and exact nanosecond deadlines.
        bool wake_readable = false;
        auto const error   = poll_wake_fd(_reactor._wake_fd.get(), wait_timeout, wake_readable);
        _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
        if (error != 0) {
          throw std::system_error(error, std::generic_category(), "io_uring reactor: ppoll");
        }
        if (wake_readable) { drain_wake_fd(); }
        maybe_reclaim_idle_staging();
        if (wake_readable) { return true; }
        continue;
      }

      int error = 0;
      if (!wait_timeout.has_value()) {
        error = _ring.wait_cqe(_reactor._wake_fd.get(), wake_user_data, _wake_armed);
      } else {
        // Bound the ring wait with the earliest pending deadline (CUDA copy poll interval and/or
        // dynamic staging idle-reclaim deadline) while keeping `wake_fd` armed for immediate
        // wakeup on new requests or shutdown (zero extra epoll/timerfd).
        error = _ring.wait_cqe_timeout(
          _reactor._wake_fd.get(), wake_user_data, _wake_armed, *wait_timeout);
      }
      _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
      if (error != 0) {
        throw std::system_error(
          error, std::generic_category(), "io_uring reactor: io_uring_submit_and_wait");
      }
      reap_completions();
      maybe_reclaim_idle_staging();
      if (_pending_copies.empty() || _may_expand || !_incomplete.empty()) { return true; }
    }
  }

  void cancel_inflight_best_effort() noexcept
  {
    if (_inflight == 0) return;
    // Best-effort hint to abort poll/io-wq work early. IORING_REGISTER_SYNC_CANCEL neither cancels
    // already-dispatched block/NVMe DMA nor reaps CQEs, so never zero `_inflight` here — every
    // kernel-visible SQE must still deliver its CQE before caller buffers or slot iovecs are freed.
    auto const rc = _ring.cancel_all_sync();
    // With a zero timeout, `-ETIME` / `-EALREADY` only mean in-flight work is still cancelling.
    if (rc < 0 && rc != -ENOENT && rc != -ETIME && rc != -EALREADY) {
      log_best_effort([&] {
        KVIKIO_LOG_WARN("io_uring reactor: synchronous cancel-all failed (errno %d)", -rc);
      });
    }
  }

  void drain_on_exit(std::exception_ptr fatal_error) noexcept
  {
    RequestNode* stranded = nullptr;
    {
      std::lock_guard lock(_reactor._lifecycle_mutex);
      _reactor.close_admission_locked(fatal_error);
      stranded = std::exchange(_reactor._closed_drain, nullptr);
    }
    // A fully expanded request may have no queued node left. Stop its siblings now, but
    // retain every read credit and buffer until all accepted SQEs have completed.
    auto const record_read_failure = [&] {
      for (auto const& slot : _slots) {
        if (slot.state == SlotState::READING) { slot.op.coordinator->record_error(fatal_error); }
      }
    };
    if (fatal_error != nullptr) {
      record_read_failure();
      log_best_effort([&] {
        KVIKIO_LOG_ERROR("io_uring reactor %s: worker failed: %s",
                         _reactor._name.c_str(),
                         describe(fatal_error).c_str());
      });
    }

    ErrorType terminal_error =
      fatal_error != nullptr ? ErrorType{fatal_error} : ErrorType{canceled_error()};
    while (auto* node = _local_high.pop_front()) {
      cancel_node(node, terminal_error);
    }
    while (auto* node = _local_low.pop_front()) {
      cancel_node(node, terminal_error);
    }
    clear_low_queue_state();
    _reactor.cancel_node_chain(stranded, terminal_error);
    _cuda_ctx_cache.mark_user_callback_ran();

    // During shutdown no new work can be launched. A completion on either side resets
    // the delay, including while both a kernel read and a CUDA copy are still pending.
    auto const pending  = [&] { return _inflight + _pending_copies.size(); };
    auto const back_off = [&](std::size_t before, auto& delay, auto initial) {
      if (pending() < before || (_inflight != 0 && _ring.cq_ready() != 0)) {
        delay = initial;
        return;
      }
      std::this_thread::sleep_for(delay);
      delay = std::min(delay * 2, std::chrono::duration_cast<decltype(initial)>(drain_backoff_max));
    };
    auto copy_backoff = copy_poll_interval;
    if (fatal_error == nullptr) {
      try {
        while (_inflight != 0) {
          if (_pending_copies.empty()) {
            if (auto const error = _ring.wait_without_submit(); error != 0) {
              throw std::system_error(
                error, std::generic_category(), "io_uring reactor: drain failed");
            }
            reap_completions();
          } else {
            auto const before = pending();
            if (auto const error = _ring.run_deferred_taskwork(); error != 0) {
              throw std::system_error(
                error, std::generic_category(), "io_uring reactor: drain failed");
            }
            reap_completions();
            poll_copy_completions();
            back_off(before, copy_backoff, copy_poll_interval);
          }
        }
      } catch (...) {
        fatal_error    = std::current_exception();
        terminal_error = fatal_error;
        record_read_failure();
        {
          std::lock_guard lock(_reactor._lifecycle_mutex);
          if (_reactor._rejection_error == nullptr) { _reactor._rejection_error = fatal_error; }
        }
      }
    }

    // Even a permanent enter error is not proof that the kernel released the buffers. Keep
    // this worker and its slots alive, and never flush the unaccepted suffix of a partial SQ.
    if (fatal_error != nullptr) cancel_inflight_best_effort();
    bool logged  = false;
    auto backoff = drain_backoff_initial;
    while (_inflight != 0) {
      auto const before = pending();
      if (auto const error = _ring.run_deferred_taskwork(); error != 0 && !logged) {
        log_best_effort([&] {
          KVIKIO_LOG_ERROR(
            "io_uring reactor %s: GETEVENTS failed (errno %d); waiting for %zu reads",
            _reactor._name.c_str(),
            error,
            _inflight);
        });
        logged = true;
      }
      reap_completions(/*failed=*/true);
      poll_copy_completions();
      back_off(before, backoff, drain_backoff_initial);
    }

    // Settle any remaining `READING` slots (unsubmitted SQEs or partial reads from `_incomplete` /
    // fatal exit); none of these have an active GPU copy.
    _incomplete.clear();
    for (auto& slot : _slots) {
      if (slot.state == SlotState::READING) { settle_slot_reading_error(slot, terminal_error); }
    }

    // Drain every already-launched GPU H2D copy before releasing staging blocks, destroying
    // CUDA events, popping contexts, or unregistering fixed buffers (progressive backoff on
    // stalled copies so safety-first T1 isolation does not burn CPU).
    while (!_pending_copies.empty()) {
      auto const before = pending();
      poll_copy_completions();
      back_off(before, copy_backoff, copy_poll_interval);
    }

    assert(_inflight == 0 && _pending_copies.empty());
    if (_dynamic_partition != nullptr) {
      _dynamic_wait_node = nullptr;
      _dynamic_partition->on_worker_exit();
      _cuda_ctx_cache.mark_user_callback_ran();
    } else {
      assert(_staging_free.size() == _staging_blocks.size());
    }
    assert(_slice_device_pool.free_count() == _slice_device_pool.capacity());

    _event_pool.destroy_all(_cuda_ctx_cache);
    _cuda_ctx_cache.release_all();
    _ring.unregister_buffers();
    _fixed_buffers_registered = false;
    publish_gauges();
  }

  IoUringReactor& _reactor;
  std::stop_token const& _stop_token;
  IoUringRing _ring;
  bool const _staged_enabled{false};
  DynamicStagingPartition* _dynamic_partition{nullptr};
  RequestNode* _dynamic_wait_node{nullptr};
  // Count queued cursors needing a lease so polling does not rescan a HOST backlog.
  std::size_t _queued_staged{0};
  WorkerCudaContextCache _cuda_ctx_cache;
  WorkerEventPool _event_pool;
  SliceDeviceStatePool _slice_device_pool;
  std::span<void* const> _staging_blocks;
  std::size_t _staging_block_bytes{0};
  std::size_t _slot_iov_capacity{inline_iovec_capacity};
  std::vector<int> _staging_free;
  bool _fixed_buffers_registered{false};
  LocalSlotPool _available_slots;
  std::vector<IoSlot> _slots;
  std::array<io_uring_cqe*, default_num_slots> _cqes{};
  std::vector<int> _incomplete;
  // Initial reads in SQ order; gauges advance only for the prefix accepted by `io_uring_submit`.
  std::vector<int> _prepared;
  std::vector<int> _pending_copies;
  // Pre-allocated H2D copy & ready-batch scratch buffers (zero hot-path allocations).
  std::vector<void*> _copy_dsts;
  std::vector<void const*> _copy_srcs;
  std::vector<std::size_t> _copy_sizes;
  std::vector<CUdeviceptr> _copy_dst_scratch;
  std::vector<CUdeviceptr> _copy_src_scratch;
  std::vector<ReadyChunk> _ready_scratch;
  IntrusiveNodeList _local_high;
  IntrusiveNodeList _local_low;
  std::size_t _inflight{0};
  bool _may_expand{true};
  bool _stalled_on_staging{false};
  bool _wake_armed{false};
  std::uint64_t _seen_stop_epoch{0};
  std::uint64_t _seen_saturated_wake_epoch{0};
  std::uint64_t _scanned_stop_epoch{0};
  std::size_t const _low_service_interval;
  std::size_t _high_turns_over_low{0};
  std::size_t _low_grant_ops_left{0};
  RequestNode* _low_grant_node{nullptr};
  LowPreemptTracker _low_preempt_tracker;
  RequestNode* _low_pass_blocker{nullptr};
  std::uint64_t _requests_started{0};
  std::uint64_t _bytes_submitted{0};
  std::uint64_t _direct_ops{0};
  std::uint64_t _direct_fallbacks{0};
  std::uint64_t _preemptions{0};
  std::uint64_t _low_service_grants{0};
};

// -------------------------------------------------------------------------------------------------
// IoUringReactor

IoUringReactor::IoUringReactor(ReactorConfig config,
                               std::string_view name,
                               WorkerExitListener* on_exit)
  : _config{std::move(config)},
    _name{name},
    _on_exit{on_exit},
    _slices_per_pass{effective_slices_per_pass(_config.slices_per_pass)},
    _low_service_quantum{std::min(_slices_per_pass, max_slices_per_pass)},
    _rotation_quantum{std::max(_low_service_quantum, min_rotation_quantum)}
{
}

IoUringReactor::~IoUringReactor() { shutdown(); }

std::string IoUringReactor::init_error_hint(int errc) { return IoUringRing::init_error_hint(errc); }

IoUringReactor::Gauges IoUringReactor::take_gauges() noexcept
{
  Gauges out;
  auto const inflight = _gauge_inflight.load(std::memory_order_relaxed);
  // The worker raises the max with a plain load/store, so a reset racing it can lose one pass's
  // peak; max with `_gauge_inflight` keeps the window at least the live in-flight depth.
  out.max_inflight_ops =
    std::max(_gauge_max_inflight.exchange(0, std::memory_order_relaxed), inflight);
  out.queued_requests =
    _incoming.size_approx() + _gauge_local_queued.load(std::memory_order_relaxed);
  out.requests_started         = _gauge_requests_started.load(std::memory_order_relaxed);
  out.bytes_submitted          = _gauge_bytes_submitted.load(std::memory_order_relaxed);
  out.direct_ops_submitted     = _gauge_direct_ops_submitted.load(std::memory_order_relaxed);
  out.direct_fallbacks         = _gauge_direct_fallbacks.load(std::memory_order_relaxed);
  out.preemptions              = _gauge_preemptions.load(std::memory_order_relaxed);
  out.low_service_grants       = _gauge_low_service_grants.load(std::memory_order_relaxed);
  out.slice_device_pool_in_use = _gauge_slice_device_pool_in_use.load(std::memory_order_relaxed);
  out.sleeping                 = _wake.load(std::memory_order_acquire) != wake_awake;
  return out;
}

void IoUringReactor::start()
{
  // Keep the promise here until the thread actually starts. If launching fails, destroy all
  // futures first so abandoning the promise cannot allocate a broken_promise during OOM unwind.
  std::optional<std::promise<void>> startup;
  std::shared_future<void> ring_ready;
  {
    std::lock_guard lock(_lifecycle_mutex);
    if (_shutdown_called) {
      throw std::logic_error("io_uring reactor: cannot restart after shutdown");
    }
    if (_started) {
      ring_ready = _ready_future;
    } else {
      FileDescriptor wake_fd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
      if (!wake_fd) {
        int const error = errno;
        throw std::system_error(error, std::generic_category(), "io_uring reactor: eventfd");
      }
      // Allocate all startup control state before publishing `_wake_fd` / `_started` so an OOM
      // leaves the reactor cleanly unstarted with no leaked descriptor.
      auto ready_future = startup.emplace().get_future().share();
      std::stop_source stop_source;

      _wake_fd         = std::move(wake_fd);
      ring_ready       = ready_future;
      _ready_future    = std::move(ready_future);
      _stop_source     = std::move(stop_source);
      _rejection_error = nullptr;
      _started         = true;
      try {
        _worker = std::jthread(
          [this, &startup](std::stop_token stop_token) {
            // start() waits on ring_ready, so the move precedes destruction of its stack frame.
            auto ready = std::move(*startup);
            worker_loop(stop_token, ready);
          },
          _stop_source.get_token());
      } catch (...) {
        _started      = false;
        _ready_future = {};
        _stop_source  = std::stop_source{std::nostopstate};
        _wake_fd      = FileDescriptor{};
        throw;
      }
      if (!_name.empty()) {
        std::array<char, max_thread_name_length + 1> thread_name{};
        auto const len = std::min(_name.size(), max_thread_name_length);
        std::copy_n(_name.data(), len, thread_name.data());
        std::ignore = ::pthread_setname_np(_worker.native_handle(), thread_name.data());
      }
    }
  }

  // Every concurrent caller waits on the shared readiness future and observes ring init failures;
  // on failure, every caller joins the exiting worker before rethrowing so no listener or reactor
  // state can be torn down while `worker_loop` is still running.
  try {
    ring_ready.get();
  } catch (...) {
    {
      std::lock_guard join_lock(_join_mutex);
      if (_worker.joinable()) { _worker.join(); }
    }
    {
      std::lock_guard lock(_lifecycle_mutex);
      _shutdown_called = true;
    }
    throw;
  }
}

void IoUringReactor::signal_wake_fd() noexcept
{
  int const fd = _wake_fd.get();
  if (fd < 0) return;
  std::uint64_t const one = 1;
  // EAGAIN means POLLIN is already ready. A thread-local denial leaves other callers free to
  // signal independently.
  while (::write(fd, &one, sizeof(one)) < 0 && errno == EINTR) {}
}

void IoUringReactor::notify_worker_for_work() noexcept
{
  // Clearing the sleep state here would hide the worker from other producers and stop requests
  // if this thread stalls or its write fails.
  if (_wake.load(std::memory_order_seq_cst) == wake_sleeping_has_slots) { signal_wake_fd(); }
}

void IoUringReactor::notify_worker_if_sleeping() noexcept
{
  if (_wake.load(std::memory_order_seq_cst) != wake_awake) { signal_wake_fd(); }
}

void IoUringReactor::close_admission_locked(std::exception_ptr fatal_error) noexcept
{
  if (fatal_error != nullptr && _rejection_error == nullptr) { _rejection_error = fatal_error; }
  if (auto* stranded = _incoming.close(); stranded != nullptr) {
    assert(_closed_drain == nullptr && "admission can only close from open once");
    _closed_drain = stranded;
  }
  // Signal even if admission was already closed by a thread that could not write the eventfd.
  signal_wake_fd();
}

void IoUringReactor::reject_closed(RequestNode* request) noexcept
{
  ErrorType error{canceled_error()};
  {
    std::lock_guard lock(_lifecycle_mutex);
    if (_rejection_error != nullptr) { error = _rejection_error; }
  }
  // Cancel outside the lock so inline completions can re-enter enqueue(). Touch nothing on
  // `request` after settling its credit.
  request->owner->report_error(error);
}

void IoUringReactor::cancel_node_chain(RequestNode* head, ErrorType const& error) noexcept
{
  while (head != nullptr) {
    // Capture fields before settling the credit, which may destroy `Operation` immediately.
    auto* const next  = head->next;
    auto const bytes  = head->remaining_bytes();
    auto* const owner = head->owner;
    head->next        = nullptr;
    _queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    owner->report_error(error);
    head = next;
  }
}

void IoUringReactor::request_stop() noexcept
{
  std::lock_guard lock(_lifecycle_mutex);
  _stop_source.request_stop();
  close_admission_locked(nullptr);
}

void IoUringReactor::shutdown() noexcept
{
  {
    std::lock_guard lock(_lifecycle_mutex);
    _shutdown_called = true;
    _stop_source.request_stop();
    close_admission_locked(nullptr);
  }
  {
    std::lock_guard join_lock(_join_mutex);
    if (_worker.joinable()) {
      assert(!on_worker_thread() && "a reactor cannot join its own worker");
      _worker.join();
      return;
    }
  }
  RequestNode* stranded = nullptr;
  {
    std::lock_guard lock(_lifecycle_mutex);
    stranded = std::exchange(_closed_drain, nullptr);
  }
  cancel_node_chain(stranded, canceled_error());
}

void IoUringReactor::wake() noexcept
{
  _stop_epoch.fetch_add(1, std::memory_order_seq_cst);
  notify_worker_if_sleeping();
}

void IoUringReactor::request_idle_staging_reclaim() noexcept
{
  if (_config.dynamic_staging == nullptr || !_incoming.is_open()) { return; }
  _config.dynamic_staging->request_immediate_reclaim();
  notify_worker_if_sleeping();
}

void IoUringReactor::enqueue(RequestNode* request) noexcept
{
  if (request == nullptr) return;
  if (!_incoming.is_open()) {
    reject_closed(request);
    return;
  }

  // Sample `_stop_epoch` before checking `should_continue()` so if a concurrent `request_stop()`
  // -> `wake()` races between the check and `try_push()`, the post-push epoch check detects it and
  // re-signals `wake()` (even if the worker is sleeping saturated in `wake_sleeping_full`).
  auto const stop_epoch_before = _stop_epoch.load(std::memory_order_seq_cst);
  if (!request->owner->should_continue()) {
    request->owner->report_error(canceled_error());
    return;
  }

  auto const bytes = request->remaining_bytes();
  // Add before pushing so the worker cannot steal and subtract first (preventing underflow);
  // roll back if a concurrent close rejected the push.
  _queued_bytes.fetch_add(bytes, std::memory_order_relaxed);
  if (!_incoming.try_push(request)) {
    _queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    reject_closed(request);
    return;
  }
  if (_stop_epoch.load(std::memory_order_seq_cst) != stop_epoch_before) {
    // A real stop raced with `try_push()`; wake even a saturated worker so `drain_incoming()`
    // intercepts this node without bumping `_stop_epoch` (which would cascade into concurrent
    // producers and trigger repeated full `_local_*` cancel sweeps).
    _saturated_wake_epoch.fetch_add(1, std::memory_order_seq_cst);
    notify_worker_if_sleeping();
  } else {
    notify_worker_for_work();
  }
}

void IoUringReactor::worker_loop(std::stop_token const& stop_token, std::promise<void>& ready)
{
  // Clear `_worker_id` and the global reactor-worker marker after `_on_exit->worker_exited()`
  // returns so inline `close()` callbacks running on this thread still observe both flags.
  ScopedReactorWorkerMarker const worker_marker{};
  struct WorkerIdGuard {
    std::atomic<std::thread::id>& slot;
    ~WorkerIdGuard() noexcept { slot.store(std::thread::id{}, std::memory_order_relaxed); }
  } const worker_id_guard{_worker_id};
  _worker_id.store(std::this_thread::get_id(), std::memory_order_relaxed);

  bool ring_ready = false;
  try {
    if (!_config.cpus.empty()) {
      cpu_set_t mask{};
      CPU_ZERO(&mask);
      for (int const cpu : _config.cpus) {
        if (cpu < 0 || cpu >= CPU_SETSIZE) {
          throw_invalid("io_uring reactor: cpu id is out of valid range [0, CPU_SETSIZE)");
        }
        CPU_SET(static_cast<std::size_t>(cpu), &mask);
      }
      if (int const rc = ::pthread_setaffinity_np(::pthread_self(), sizeof(mask), &mask); rc != 0) {
        throw std::system_error(
          rc, std::generic_category(), "io_uring reactor: pthread_setaffinity_np");
      }
    }
    Worker worker{*this, stop_token};
    {
      std::lock_guard lock(_lifecycle_mutex);
      if (!stop_token.stop_requested()) { _incoming.open(); }
    }
    ring_ready = true;
    ready.set_value();
    worker.run();
  } catch (...) {
    auto const error = std::current_exception();
    log_best_effort([&] {
      KVIKIO_LOG_ERROR("io_uring reactor %s: %s: %s",
                       _name.c_str(),
                       ring_ready ? "worker failed" : "cannot set up its io_uring",
                       describe(error).c_str());
    });
    RequestNode* stranded = nullptr;
    {
      std::lock_guard lock(_lifecycle_mutex);
      close_admission_locked(error);
      stranded = std::exchange(_closed_drain, nullptr);
    }
    cancel_node_chain(stranded, error);
    if (!ring_ready) ready.set_exception(error);
  }
  if (_on_exit != nullptr) { _on_exit->worker_exited(); }
}

}  // namespace kvikio::experimental::detail
