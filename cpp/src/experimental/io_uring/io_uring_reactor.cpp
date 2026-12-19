/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pthread.h>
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

#include <kvikio/logger.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"

namespace kvikio::experimental::detail {

namespace {

constexpr std::size_t default_num_slots      = 64;
constexpr std::size_t min_rotation_quantum   = 8;
constexpr std::size_t max_thread_name_length = 15;  // Linux pthread_setname_np limit
constexpr std::chrono::milliseconds drain_backoff_initial{1};
constexpr std::chrono::milliseconds drain_backoff_max{100};
constexpr std::uint64_t wake_user_data          = LIBURING_UDATA_TIMEOUT - 1;
constexpr std::uint32_t wake_awake              = 0;
constexpr std::uint32_t wake_sleeping_has_slots = 1;
constexpr std::uint32_t wake_sleeping_full      = 2;

static_assert(max_slices_per_pass == default_num_slots,
              "max_slices_per_pass must match the reactor's default slot cap");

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

enum class SlotState : std::uint8_t { IDLE, READING };

struct IoSlot {
  explicit IoSlot(int index) : index{index} {}

  int index;
  std::size_t bytes_read{0};
  SlotState state{SlotState::IDLE};
  bool use_resume_iovecs{false};
  IoUringOp op;
  IovecVec resume_iovecs;

  void reset() noexcept
  {
    op.clear();
    resume_iovecs.clear();
    bytes_read        = 0;
    state             = SlotState::IDLE;
    use_resume_iovecs = false;
  }

  void fallback_to_buffered() noexcept
  {
    assert(op.file != nullptr);
    // Strip EOF-tail alignment padding before retrying on the buffered descriptor.
    if (op.io_range.size > op.expected_bytes) {
      auto const pad = op.io_range.size - op.expected_bytes;
      assert(op.iovecs.back().iov_len > pad);
      op.iovecs.back().iov_len -= pad;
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
        resume_iovecs.back().iov_len -= pad;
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

  void prepare_sqe(io_uring_sqe* sqe) noexcept
  {
    assert(sqe != nullptr && state == SlotState::READING);
    auto const iovs = use_resume_iovecs ? resume_iovecs.span() : op.iovecs.span();
    assert(!iovs.empty());
    auto const offset = op.io_range.offset + bytes_read;
    if (iovs.size() == 1) {
      auto const& iov = iovs.front();
      io_uring_prep_read(
        sqe, op.fd, iov.iov_base, read_sqe_length(iov.iov_len), static_cast<__u64>(offset));
    } else {
      io_uring_prep_readv(
        sqe, op.fd, iovs.data(), static_cast<unsigned>(iovs.size()), static_cast<__u64>(offset));
    }
    io_uring_sqe_set_data64(sqe, static_cast<__u64>(index));
  }
};

}  // namespace

/// Stack-allocated per-worker event-loop state; owns the ring, slots, and priority scheduler.
class IoUringReactor::Worker {
 public:
  Worker(IoUringReactor& reactor, std::stop_token const& stop_token)
    : _reactor{reactor},
      _stop_token{stop_token},
      _ring{static_cast<unsigned>(2 * default_num_slots)},
      _available_slots{default_num_slots},
      _low_service_interval{reactor._config.low_service_interval}
  {
    if (auto const error = _ring.probe_enter(); error != 0) {
      throw std::system_error(
        error,
        std::generic_category(),
        IoUringRing::init_error_hint(error, "io_uring reactor: io_uring_enter failed"));
    }
    _slots.reserve(default_num_slots);
    for (std::size_t index = 0; index < default_num_slots; ++index) {
      _slots.emplace_back(static_cast<int>(index));
    }
    _incomplete.reserve(default_num_slots);
    _prepared.reserve(default_num_slots);
  }

  void run()
  {
    std::exception_ptr fatal_error;
    try {
      while (!_stop_token.stop_requested()) {
        reap_completions();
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
        publish_gauges();
        if (!wait_for_events()) break;
      }
    } catch (...) {
      fatal_error = std::current_exception();
    }
    drain_on_exit(fatal_error);
  }

 private:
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
  }

  void enqueue_local(RequestNode* node) noexcept
  {
    if (node->priority == IoPriority::LOW) {
      _local_low.push_back(node);
    } else {
      _local_high.push_back(node);
    }
    ++_requests_started;
    _may_expand = true;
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

  void release_slot(IoSlot& slot) noexcept
  {
    assert(slot.state != SlotState::IDLE);
    int const idx = slot.index;
    slot.reset();
    _available_slots.release(idx);
  }

  void settle_slot_error(IoSlot& slot, ErrorType const& error) noexcept
  {
    if (slot.state != SlotState::IDLE) {
      slot.op.finish_error(error);
      release_slot(slot);
    }
  }

  void cancel_node(RequestNode* node, ErrorType const& error) noexcept
  {
    auto const bytes  = node->remaining_bytes();
    auto* const owner = node->owner;
    _reactor._queued_bytes.fetch_sub(bytes, std::memory_order_relaxed);
    // Settling the node's single credit may destroy `Operation` immediately; touch nothing on
    // `node` afterwards.
    owner->report_error(error);
  }

  void clear_low_grant() noexcept
  {
    _low_grant_node     = nullptr;
    _low_grant_ops_left = 0;
  }

  void clear_low_queue_state() noexcept
  {
    clear_low_grant();
    _low_in_progress_node = nullptr;
    _low_pass_blocker     = nullptr;
    _high_turns_over_low  = 0;
  }

  void cancel_stopped_work() noexcept
  {
    auto const epoch = _reactor._stop_epoch.load(std::memory_order_seq_cst);
    if (epoch == _scanned_stop_epoch) return;
    // Record the observed epoch before sweeping so a stop arriving concurrently bumps `_stop_epoch`
    // past `_scanned_stop_epoch` and triggers another pass.
    _scanned_stop_epoch = epoch;

    bool const had_high      = !_local_high.empty();
    bool removed_grant_owner = false;
    bool removed_low_blocker = false;

    auto const stopped = [](RequestNode const& node) noexcept {
      return !node.owner->should_continue();
    };
    auto const on_cancel =
      [this, &removed_grant_owner, &removed_low_blocker](RequestNode* node) noexcept {
        // Compare tracked pointers before `cancel_node` settles the credit and may destroy `node`.
        if (node == _low_grant_node) {
          removed_grant_owner = true;
          clear_low_grant();
        }
        if (node == _low_pass_blocker) {
          removed_low_blocker = true;
          _low_pass_blocker   = nullptr;
        }
        if (node == _low_in_progress_node) { _low_in_progress_node = nullptr; }
        cancel_node(node, canceled_error());
      };
    _local_high.remove_if(stopped, on_cancel);
    _local_low.remove_if(stopped, on_cancel);
    if (_local_low.empty()) { clear_low_queue_state(); }

    bool const low_runnable_now =
      !_local_low.empty() &&
      (_local_high.empty() ||
       (_low_service_interval != 0 && _high_turns_over_low >= _low_service_interval));
    if ((had_high && _local_high.empty() && !_local_low.empty()) ||
        ((removed_low_blocker || removed_grant_owner) && low_runnable_now)) {
      _may_expand = true;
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
      // expansion on its own (`drain_incoming()` sets `_may_expand` if a request actually arrived).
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
          _incomplete.push_back(index);
        } else {
          settle_slot_error(slot, std::error_code{errc, std::generic_category()});
        }
        continue;
      }

      auto const completed = static_cast<std::size_t>(result);
      auto const remaining = slot.op.io_range.size - slot.bytes_read;
      if (completed > remaining) {
        settle_slot_error(slot, std::make_error_code(std::errc::io_error));
        continue;
      }
      slot.bytes_read += completed;

      if (slot.bytes_read >= slot.op.expected_bytes) {
        slot.op.finish_success();
        release_slot(slot);
        continue;
      }
      if (completed > 0) { slot.op.publish_filled_chunks(slot.bytes_read); }
      if (completed == 0) {
        // EOF before the range is filled: the file was truncated after it was opened.
        settle_slot_error(slot, std::make_error_code(std::errc::io_error));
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
        settle_slot_error(slot, canceled_error());
        ++input;
        continue;
      }
      try {
        // Rebuilding a direct read's suffix can allocate. Keep it inside the slot's error
        // boundary, never in CQE processing (which also runs during shutdown).
        if (slot.prepare_remaining_iovecs(_reactor._config.submission_cap)) { ++_direct_fallbacks; }
        auto* sqe = _ring.get_sqe();
        if (sqe == nullptr) break;
        slot.prepare_sqe(sqe);
        ++submitted_count;
      } catch (...) {
        settle_slot_error(slot, std::current_exception());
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
        return {false, ops_done};
      }
      if (node->empty()) {
        auto* const owner = node->owner;
        owner->on_complete();
        return {false, ops_done};
      }

      int const slot_idx = _available_slots.try_acquire();
      assert(slot_idx >= 0);
      auto& slot = _slots[static_cast<std::size_t>(slot_idx)];
      assert(slot.state == SlotState::IDLE);

      auto const backlog =
        std::max(_reactor._queued_bytes.load(std::memory_order_relaxed), node->remaining_bytes());
      PlanStep step{};
      try {
        step = plan_next_op_into(*node, slot.op, _reactor._config.use_direct_io, backlog);
      } catch (...) {
        slot.op.clear();
        _available_slots.release(slot_idx);
        // `node` still owns its 1 credit, so `cancel_node` safely settles it with the error.
        cancel_node(node, std::current_exception());
        return {false, ops_done};
      }

      _reactor._queued_bytes.fetch_sub(step.bytes, std::memory_order_relaxed);
      ++ops_done;
      ++node->quantum_ops_used;

      bool const node_done = node->empty();
      if (!node_done) {
        // Node retains its 1 credit; mint 1 new credit for this slot before publishing the SQE.
        node->owner->add_tasks(1);
      }
      // If `node_done`, this slot inherits `node`'s 1 credit directly; never touch `node` below.

      slot.state      = SlotState::READING;
      slot.bytes_read = 0;
      try {
        if (slot.prepare_remaining_iovecs(_reactor._config.submission_cap)) { ++_direct_fallbacks; }
        auto* sqe = _ring.get_sqe();
        if (sqe == nullptr) {
          _incomplete.push_back(slot_idx);
          return {!node_done, ops_done};
        }
        slot.prepare_sqe(sqe);
        _prepared.push_back(slot_idx);
      } catch (...) {
        settle_slot_error(slot, std::current_exception());
        if (!node_done) { cancel_node(node, canceled_error()); }
        return {false, ops_done};
      }

      if (node_done) { return {false, ops_done}; }
    }
    return {true, ops_done};
  }

  void expand_work() noexcept
  {
    if (!_may_expand) return;
    // Clear `_low_pass_blocker` only after passing `!_may_expand` so a pure `wake()` early return
    // never erases the blocker recorded by the previous pass.
    _low_pass_blocker = nullptr;

    // Visit each distinct queued HIGH request at most once per pass so concurrent HIGH requests
    // fill free slots and rotate after `_rotation_quantum`. LOW requests drain strictly FIFO at
    // `_local_low.front()` without interleaving or rotating behind younger LOW requests.
    IntrusiveNodeList deferred_high;
    IntrusiveNodeList rotated_high;
    IntrusiveNodeList deferred_low;
    bool low_head_ran = false;

    while (!_available_slots.empty() && !_stop_token.stop_requested()) {
      bool const any_high = !_local_high.empty() || !deferred_high.empty() || !rotated_high.empty();
      bool const any_low  = !_local_low.empty() || !deferred_low.empty();
      if (!any_high && !any_low) {
        clear_low_queue_state();
        break;
      }
      if (!any_low) { clear_low_queue_state(); }

      bool const continuing_grant = _low_grant_node != nullptr && any_low;
      bool const trigger_grant    = !continuing_grant && any_low && _low_service_interval != 0 &&
                                 _high_turns_over_low >= _low_service_interval;
      bool const want_low = continuing_grant || trigger_grant || !any_high;

      bool serve_low = want_low;
      if (serve_low) {
        bool const low_available = !low_head_ran && !_local_low.empty() &&
                                   (!continuing_grant || _local_low.front() == _low_grant_node);
        if (!low_available) {
          // The front LOW request already ran this pass (or is deferred). Keep grant/turn state
          // for the next pass instead of stranding queued HIGH requests while ring slots are free.
          if (_local_high.empty()) break;
          serve_low = false;
        }
      } else if (_local_high.empty()) {
        break;
      }

      auto& queue             = serve_low ? _local_low : _local_high;
      bool const grant_active = serve_low && (continuing_grant || trigger_grant);
      std::size_t limit       = _reactor._slices_per_pass;
      if (grant_active) {
        std::size_t const grant_budget =
          continuing_grant ? _low_grant_ops_left : _reactor._low_service_quantum;
        limit = std::min(limit, grant_budget);
      }

      auto* const node = queue.pop_front();
      // Cache tracked pointer identity before `expand_node_pass` because `!result.kept` may
      // destroy `node` before returning; never read or compare `node` when `!result.kept`.
      bool const was_grant_owner      = (node == _low_grant_node);
      bool const was_in_progress_node = (node == _low_in_progress_node);
      auto const result               = expand_node_pass(node, limit);

      if (serve_low) {
        if (!result.kept) {
          if (was_grant_owner) { clear_low_grant(); }
          if (was_in_progress_node) { _low_in_progress_node = nullptr; }
        }
        if (result.ops_done > 0) {
          _high_turns_over_low = 0;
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
          } else if (continuing_grant) {
            _low_grant_ops_left -= std::min(_low_grant_ops_left, result.ops_done);
            if (!result.kept || _low_grant_ops_left == 0) { clear_low_grant(); }
          }
          if (result.kept) {
            if (!grant_active && _low_in_progress_node == nullptr) {
              _low_in_progress_node = node;
            } else if (grant_active) {
              _low_in_progress_node = nullptr;
            }
          }
        }
        if (!result.kept) continue;
        deferred_low.push_back(node);
        low_head_ran      = true;
        _low_pass_blocker = node;
      } else {
        if (result.ops_done > 0) {
          if (_low_in_progress_node != nullptr) {
            ++_preemptions;
            _low_in_progress_node = nullptr;
          }
          if (any_low) { ++_high_turns_over_low; }
        }
        if (!result.kept) continue;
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
    if (_local_low.empty()) { clear_low_queue_state(); }
  }

  bool wait_for_events()
  {
    if (_inflight == 0 && (!_incomplete.empty() || !_local_high.empty() || !_local_low.empty())) {
      // Nothing in flight, yet local work remains (e.g. a pass only cancelled stopped work):
      // keep making progress without sleeping.
      _may_expand = true;
      return true;
    }

    // Clear `_may_expand` while waiting on in-flight ops so spurious wakeups cannot expand
    // additional passes; a real CQE (`reap_completions()`) or new arrival (`drain_incoming()`)
    // re-enables expansion.
    if (_inflight != 0) { _may_expand = false; }

    for (;;) {
      drain_incoming();
      cancel_stopped_work();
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

      if (!_incomplete.empty() || (_may_expand && !_available_slots.empty() &&
                                   (!_local_high.empty() || !_local_low.empty()))) {
        return true;
      }

      if (_ring.cq_ready() != 0) {
        reap_completions();
        if (!_incomplete.empty() || _may_expand || _inflight == 0) { return true; }
        continue;
      }

      auto const stop_epoch = _reactor._stop_epoch.load(std::memory_order_seq_cst);
      auto const sat_epoch  = _reactor._saturated_wake_epoch.load(std::memory_order_seq_cst);
      if (stop_epoch != _seen_stop_epoch || sat_epoch != _seen_saturated_wake_epoch) {
        _seen_stop_epoch           = stop_epoch;
        _seen_saturated_wake_epoch = sat_epoch;
        continue;
      }

      // When all slots are in flight (`!has_free_slots`), new requests cannot be submitted until a
      // CQE frees a slot; publish `wake_sleeping_full` so `enqueue()` avoids useless `eventfd`
      // wakeups under saturation while `request_stop()` / `close()` still wakes immediately.
      bool const has_free_slots = !_available_slots.empty();
      assert(has_free_slots || _inflight != 0);
      std::uint32_t const sleep_state =
        has_free_slots ? wake_sleeping_has_slots : wake_sleeping_full;

      // Publish sleeping state before seq_cst re-checking `_incoming`, `_stop_epoch`,
      // `_saturated_wake_epoch`, and `stop_token` (Dekker pairs with `try_push` / `wake()` /
      // `close` + `_wake.load(seq_cst)`).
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

      auto const error = _ring.wait_cqe(_reactor._wake_fd.get(), wake_user_data, _wake_armed);
      _reactor._wake.store(wake_awake, std::memory_order_seq_cst);
      if (error != 0) {
        throw std::system_error(
          error, std::generic_category(), "io_uring reactor: io_uring_submit_and_wait");
      }
      reap_completions();
      return true;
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
    if (fatal_error != nullptr) {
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

    if (fatal_error == nullptr) {
      try {
        while (_inflight != 0) {
          if (auto const error = _ring.wait_without_submit(); error != 0) {
            throw std::system_error(
              error, std::generic_category(), "io_uring reactor: drain failed");
          }
          reap_completions();
        }
      } catch (...) {
        fatal_error    = std::current_exception();
        terminal_error = fatal_error;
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
      auto const before = _inflight;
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
      if (_inflight == before) {
        std::this_thread::sleep_for(backoff);
        backoff = std::min(backoff * 2, drain_backoff_max);
      } else {
        backoff = drain_backoff_initial;
      }
    }

    // Settle any remaining slots (leftover unsubmitted SQEs or partial reads from a fatal exit).
    for (auto& slot : _slots) {
      if (slot.state != SlotState::IDLE) settle_slot_error(slot, terminal_error);
    }
    publish_gauges();
  }

  IoUringReactor& _reactor;
  std::stop_token const& _stop_token;
  IoUringRing _ring;
  LocalSlotPool _available_slots;
  std::vector<IoSlot> _slots;
  std::array<io_uring_cqe*, default_num_slots> _cqes{};
  std::vector<int> _incomplete;
  // Initial reads in SQ order; gauges advance only for the prefix accepted by `io_uring_submit`.
  std::vector<int> _prepared;
  IntrusiveNodeList _local_high;
  IntrusiveNodeList _local_low;
  std::size_t _inflight{0};
  bool _may_expand{true};
  bool _wake_armed{false};
  std::uint64_t _seen_stop_epoch{0};
  std::uint64_t _seen_saturated_wake_epoch{0};
  std::uint64_t _scanned_stop_epoch{0};
  std::size_t const _low_service_interval;
  std::size_t _high_turns_over_low{0};
  std::size_t _low_grant_ops_left{0};
  RequestNode* _low_grant_node{nullptr};
  RequestNode* _low_in_progress_node{nullptr};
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
  : _config{config},
    _name{name},
    _on_exit{on_exit},
    _slices_per_pass{effective_slices_per_pass(config.slices_per_pass)},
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
  out.requests_started     = _gauge_requests_started.load(std::memory_order_relaxed);
  out.bytes_submitted      = _gauge_bytes_submitted.load(std::memory_order_relaxed);
  out.direct_ops_submitted = _gauge_direct_ops_submitted.load(std::memory_order_relaxed);
  out.direct_fallbacks     = _gauge_direct_fallbacks.load(std::memory_order_relaxed);
  out.preemptions          = _gauge_preemptions.load(std::memory_order_relaxed);
  out.low_service_grants   = _gauge_low_service_grants.load(std::memory_order_relaxed);
  out.sleeping             = _wake.load(std::memory_order_acquire) != wake_awake;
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

bool IoUringReactor::signal_wake_fd() noexcept
{
  int const fd = _wake_fd.get();
  if (fd < 0) return true;
  std::uint64_t const one = 1;
  for (;;) {
    auto const rc = ::write(fd, &one, sizeof(one));
    if (rc >= 0) return true;
    int const error = errno;
    if (error == EINTR) continue;
    // EAGAIN on a non-blocking eventfd means the counter is already saturated and POLLIN is ready.
    return error == EAGAIN || error == EWOULDBLOCK;
  }
}

void IoUringReactor::notify_worker_for_work() noexcept
{
  // Use CAS from `wake_sleeping_has_slots` -> `wake_awake` so a racing transition to
  // `wake_sleeping_full` is never clobbered to `wake_awake` (which could hide a concurrent stop).
  std::uint32_t expected = wake_sleeping_has_slots;
  if (_wake.load(std::memory_order_seq_cst) == expected &&
      _wake.compare_exchange_strong(
        expected, wake_awake, std::memory_order_acq_rel, std::memory_order_relaxed)) {
    if (!signal_wake_fd()) {
      // Restore the previous sleeping state if `write(eventfd)` failed (e.g. thread-scoped seccomp
      // EPERM) so a permitted caller can still wake the sleeping worker.
      std::uint32_t awake = wake_awake;
      _wake.compare_exchange_strong(
        awake, wake_sleeping_has_slots, std::memory_order_acq_rel, std::memory_order_relaxed);
    }
  }
}

void IoUringReactor::notify_worker_if_sleeping() noexcept
{
  // Observe without modifying `_wake` so `wake_sleeping_full` remains exclusively written by the
  // worker thread; otherwise a failed `write(eventfd)` restoring a stale `wake_sleeping_full` could
  // mask a later `wake_sleeping_has_slots` from a healthy `enqueue()` (ABA).
  if (_wake.load(std::memory_order_seq_cst) != wake_awake) { std::ignore = signal_wake_fd(); }
}

void IoUringReactor::close_admission_locked(std::exception_ptr fatal_error) noexcept
{
  if (fatal_error != nullptr && _rejection_error == nullptr) { _rejection_error = fatal_error; }
  if (auto* stranded = _incoming.close(); stranded != nullptr) {
    assert(_closed_drain == nullptr && "admission can only close from open once");
    _closed_drain = stranded;
  }
  // Unconditionally signal `eventfd` on shutdown/fatal close so a healthy caller never skips
  // waking the worker even if an earlier restricted thread cleared `_wake` before failing `write`.
  _wake.store(wake_awake, std::memory_order_seq_cst);
  std::ignore = signal_wake_fd();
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
  // Clear `_worker_id` after `_on_exit->worker_exited()` returns so `on_worker_thread()` still
  // detects inline `close()` callbacks running on this thread.
  struct WorkerIdGuard {
    std::atomic<std::thread::id>& slot;
    ~WorkerIdGuard() noexcept { slot.store(std::thread::id{}, std::memory_order_relaxed); }
  } const worker_id_guard{_worker_id};
  _worker_id.store(std::this_thread::get_id(), std::memory_order_relaxed);

  bool ring_ready = false;
  try {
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
