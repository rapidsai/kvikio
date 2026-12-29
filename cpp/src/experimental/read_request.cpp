/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <variant>

#include "experimental/async_utils.hpp"
#include "experimental/read_request.hpp"

namespace kvikio::experimental::detail {

namespace {

#ifndef NDEBUG
void mix_u64(std::uint64_t& hash, std::uint64_t value) noexcept
{
  hash ^= value + 0x9E3779B97F4A7C15ULL + (hash << 6U) + (hash >> 2U);
}
#endif

}  // namespace

#ifndef NDEBUG
std::uint64_t hash_read_slices(std::span<ReadSlice const> slices) noexcept
{
  std::uint64_t hash = 0xCBF29CE484222325ULL;
  mix_u64(hash, slices.size());
  for (auto const& slice : slices) {
    mix_u64(hash, slice.range.offset);
    mix_u64(hash, slice.range.size);
    mix_u64(hash, reinterpret_cast<std::uintptr_t>(slice.host_buffer));
    mix_u64(hash, slice.host_chunks.size());
    mix_u64(hash, reinterpret_cast<std::uintptr_t>(slice.host_chunks.data()));
    mix_u64(hash, reinterpret_cast<std::uintptr_t>(slice.device_buffer));
    mix_u64(hash, slice.id);
    mix_u64(hash, slice.device_range.has_value() ? 1U : 0U);
    if (slice.device_range.has_value()) {
      mix_u64(hash, slice.device_range->offset);
      mix_u64(hash, slice.device_range->size);
    }
    for (auto const& chunk : slice.host_chunks) {
      mix_u64(hash, chunk.range.offset);
      mix_u64(hash, chunk.range.size);
      mix_u64(hash, reinterpret_cast<std::uintptr_t>(chunk.data));
      mix_u64(hash, chunk.id);
      mix_u64(hash, chunk.capacity);
    }
  }
  return hash;
}
#endif

BytesRequestDesc prepare_read_desc(Transport& transport,
                                   SubmitGate* gate,
                                   std::shared_ptr<ObjectImpl const> object,
                                   std::span<ReadSlice const> slices,
                                   bool copy_single_slice,
                                   IoPriority priority,
                                   ReadyChunkCallback on_chunk_ready,
                                   DirectIoPolicy direct_io,
                                   GdsPolicy gds)
{
  switch (priority) {
    case IoPriority::AUTO:
    case IoPriority::HIGH:
    case IoPriority::LOW: break;
    default: throw_invalid("unknown IoPriority value");
  }
  switch (direct_io) {
    case DirectIoPolicy::AUTO: break;
    case DirectIoPolicy::BUFFERED:
    case DirectIoPolicy::PREFER:
    case DirectIoPolicy::REQUIRE:
      throw NotImplementedError(
        "kvikio: per-request DirectIoPolicy overrides on read() are not implemented yet");
    default: throw_invalid("unknown DirectIoPolicy value");
  }
  switch (gds) {
    case GdsPolicy::AUTO:
    case GdsPolicy::PREFER: break;
    case GdsPolicy::REQUIRE:
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: GPUDirect Storage (GdsPolicy::REQUIRE) is not supported by this transport");
    default: throw_invalid("unknown GdsPolicy value");
  }
  auto const size         = object->size();
  auto const max_op_bytes = transport.max_contiguous_read_op_bytes();
  assert(max_op_bytes != 0);
  std::size_t bytes           = 0;
  std::size_t non_empty       = 0;
  bool needs_multi_op_tracker = false;

  for (std::size_t i = 0; i < slices.size(); ++i) {
    auto const& slice = slices[i];
    check_range(slice.range, size, "read");
    if (copy_single_slice && !slice.host_chunks.empty()) {
      throw_invalid("single-slice read() does not accept scatter host_chunks; use batch_read()");
    }
    if (slice.device_range.has_value()) {
      if (slice.device_buffer == nullptr ||
          (slice.host_buffer == nullptr && slice.host_chunks.empty())) {
        throw_invalid("slice " + std::to_string(i) +
                      " sets device_range without both a host target and a device_buffer");
      }
      auto const& dev_range = *slice.device_range;
      if (dev_range.size > std::numeric_limits<std::size_t>::max() - dev_range.offset ||
          dev_range.offset < slice.range.offset || dev_range.end() > slice.range.end()) {
        throw_invalid("slice " + std::to_string(i) + " device_range must lie within slice.range");
      }
      if (!slice.range.empty() && dev_range.empty()) {
        throw_invalid("slice " + std::to_string(i) +
                      " device_range must be non-empty for a non-empty slice");
      }
    }
    if (slice.host_buffer != nullptr && !slice.host_chunks.empty()) {
      throw_invalid("a slice has both a contiguous and a scatter host target");
    }
    if (slice.device_buffer != nullptr) {
      throw NotImplementedError(
        "kvikio: reads into device memory are not implemented yet by the io_uring transport");
    }
    if (slice.range.size == 0) {
      if (!slice.host_chunks.empty()) {
        throw_invalid("slice " + std::to_string(i) + " is empty but has scatter chunks");
      }
      continue;
    }
    if (slice.host_buffer == nullptr && slice.host_chunks.empty()) {
      throw_invalid("slice " + std::to_string(i) + " has no target");
    }
    auto expected = slice.range.offset;
    for (auto const& chunk : slice.host_chunks) {
      if (chunk.data == nullptr || chunk.range.size == 0 || chunk.range.offset != expected ||
          chunk.range.size > slice.range.end() - expected) {
        throw_invalid("the chunks of slice " + std::to_string(i) +
                      " must be non-empty, non-null and cover its range in order without gaps");
      }
      if (chunk.capacity != 0 && chunk.capacity < chunk.range.size) {
        throw_invalid("chunk capacity of slice " + std::to_string(i) +
                      " must be 0 or at least chunk.range.size");
      }
      expected += chunk.range.size;
    }
    if (!slice.host_chunks.empty() && expected != slice.range.end()) {
      throw_invalid("the chunks of slice " + std::to_string(i) + " do not cover its range");
    }
    if (slice.range.size > std::numeric_limits<std::size_t>::max() - bytes) {
      throw_invalid("byte count overflows");
    }
    if (on_chunk_ready && slice.host_chunks.empty() && slice.range.size > max_op_bytes) {
      needs_multi_op_tracker = true;
    }
    bytes += slice.range.size;
    ++non_empty;
  }

  BytesRequestDesc desc;
  desc.emplace          = &ReadOp::emplace_into;
  desc.transport        = &transport;
  desc.gate             = gate;
  desc.object           = std::move(object);
  desc.on_chunk_ready   = on_chunk_ready;
  desc.total_bytes      = bytes;
  desc.non_empty_slices = non_empty;
  desc.priority         = priority;
  desc.direct_io        = direct_io;
  desc.gds              = gds;

  if (needs_multi_op_tracker) {
    desc.slice_delivered = std::make_unique<std::atomic<std::size_t>[]>(slices.size());
    for (std::size_t i = 0; i < slices.size(); ++i) {
      desc.slice_delivered[i].store(0, std::memory_order_relaxed);
    }
  }

  if (copy_single_slice) {
    assert(slices.size() == 1);
    assert(slices.front().host_chunks.empty());
    desc.payload.emplace<ReadSlice>(slices.front());
  } else {
    desc.payload.emplace<std::span<ReadSlice const>>(slices);
#ifndef NDEBUG
    desc.debug_hash      = hash_read_slices(slices);
    desc.verify_borrowed = true;
#endif
  }
  return desc;
}

static_assert(sizeof(ReadOp) <= bytes_inline_op_size,
              "ReadOp exceeds BytesSender inline SBO buffer");
static_assert(alignof(ReadOp) <= alignof(std::max_align_t),
              "ReadOp alignment exceeds std::max_align_t");

ReadOp::ReadOp(BytesRequestDesc&& desc) noexcept
  : _transport{desc.transport},
    _gate{desc.gate},
    _object{std::move(desc.object)},
    _on_chunk_ready{desc.on_chunk_ready},
    _slice_delivered{std::move(desc.slice_delivered)},
    _bytes{desc.total_bytes},
    _non_empty_slices{desc.non_empty_slices},
    _priority{desc.priority}
#ifndef NDEBUG
    ,
    _debug_hash{desc.debug_hash},
    _verify_borrowed{desc.verify_borrowed}
#endif
{
  if (auto const* single = std::get_if<ReadSlice>(&desc.payload)) {
    _inline_slice = *single;
    _slices       = std::span<ReadSlice const>{&_inline_slice, 1};
  } else if (auto const* borrowed = std::get_if<std::span<ReadSlice const>>(&desc.payload)) {
    _slices = *borrowed;
  }
  // Initialize request state before `Operation::start()` arms the receiver's stop callback.
  reset_core(_bytes, 0);
}

ReadOp::~ReadOp() = default;

InlineOp* ReadOp::emplace_into(BytesRequestDesc&& desc,
                               void* storage,
                               std::size_t storage_size) noexcept
{
  assert(storage != nullptr && storage_size >= sizeof(ReadOp));
  (void)storage_size;
  return ::new (storage) ReadOp{std::move(desc)};
}

void ReadOp::on_stop() noexcept
{
  // Seq-cst Dekker pair with `start_bytes()` (`_active_in_transport.store(true, seq_cst)` ->
  // `should_continue()`): either `start_bytes()` sees the stop and aborts before submit,
  // or the first stop sees an active request and wakes the transport.
  if (_active_in_transport.load(std::memory_order_seq_cst) && _transport != nullptr) {
    _transport->wake();
  }
}

void ReadOp::start_bytes(Waiter<std::size_t>& waiter) noexcept
{
  assert(_waiter == nullptr && "a ReadOp can only be started once");
#ifndef NDEBUG
  assert((!_verify_borrowed || hash_read_slices(_slices) == _debug_hash) &&
         "borrowed ReadSlice or HostChunk descriptors were modified before start()");
#endif
  _waiter = &waiter;

  // Copy `_gate` onto the stack so `leave_submit()` never touches `this` if a worker completes and
  // destroys `Operation` before `Transport::submit()` returns.
  struct SubmitGuard {
    SubmitGate* gate{nullptr};
#ifndef NDEBUG
    SubmitGate const* prev_gate{nullptr};
    explicit SubmitGuard(SubmitGate* active_gate) noexcept
      : gate{active_gate},
        prev_gate{active_gate != nullptr
                    ? std::exchange(SubmitGate::current_thread_gate(), active_gate)
                    : nullptr}
    {
    }
#endif
    ~SubmitGuard() noexcept { release_early(); }
    void release_early() noexcept
    {
      if (auto* active = std::exchange(gate, nullptr); active != nullptr) {
#ifndef NDEBUG
        SubmitGate::current_thread_gate() = prev_gate;
#endif
        active->leave_submit();
      }
    }
  };

  auto* const gate = _gate;
  if (!should_continue() || (gate != nullptr && !gate->try_enter_submit())) {
    waiter.result = Outcome::STOPPED;
    waiter.notify(&waiter);
    return;
  }
  SubmitGuard guard{gate};

  if (_non_empty_slices == 0) {
    guard.release_early();
    resolve();
    return;
  }

  _active_in_transport.store(true, std::memory_order_seq_cst);
  if (!should_continue()) {
    // Keep `SubmitGuard` held across `notify()` so a concurrent `request_stop()` that already
    // observed `_active_in_transport == true` finishes touching `_transport` before the gate
    // drains.
    waiter.result = Outcome::STOPPED;
    waiter.notify(&waiter);
    return;
  }
  try {
    _transport->submit(*this,
                       *_object,
                       _on_chunk_ready ? this : nullptr,
                       _slices,
                       _bytes,
                       _non_empty_slices,
                       _priority,
                       std::span<RequestNode>{_nodes});
  } catch (...) {
    // Nothing was enqueued (Transport::submit throws only before queueing any node). Keep
    // `SubmitGuard` held across `notify()` so a concurrent `request_stop()` sees a live transport.
    waiter.result = Outcome::ERROR;
    waiter.error  = std::current_exception();
    waiter.notify(&waiter);
  }
}

void ReadOp::on_slice_progress(std::size_t slice_index,
                               ReadSlice const& slice,
                               ByteRange done,
                               ChunkRange chunks,
                               bool success) noexcept
{
  if (!success || !_on_chunk_ready) return;

  if (slice.host_chunks.empty()) {
    if (done.size < slice.range.size) {
      assert(_slice_delivered != nullptr);
      auto const delivered =
        _slice_delivered[slice_index].fetch_add(done.size, std::memory_order_acq_rel) + done.size;
      if (delivered < slice.range.size) return;
    }
    ReadyChunk const ready{slice_index, slice.id, slice.range, MemoryKind::HOST, slice.host_buffer};
    _on_chunk_ready(std::span<ReadyChunk const>{&ready, 1});
    return;
  }

  constexpr std::size_t max_batch = 32;
  std::array<ReadyChunk, max_batch> batch{};
  std::size_t count = 0;
  for (std::size_t offset = 0; offset < chunks.count; ++offset) {
    auto const& chunk = slice.host_chunks[chunks.begin + offset];
    batch[count++] = ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data};
    if (count == max_batch) {
      _on_chunk_ready(std::span<ReadyChunk const>{batch.data(), count});
      count = 0;
    }
  }
  if (count != 0) { _on_chunk_ready(std::span<ReadyChunk const>{batch.data(), count}); }
}

void ReadOp::resolved(std::exception_ptr error, bool stopped) noexcept
{
#ifndef NDEBUG
  assert((!_verify_borrowed || hash_read_slices(_slices) == _debug_hash) &&
         "borrowed ReadSlice or HostChunk descriptors were modified before completion");
#endif
  auto* const waiter = _waiter;
  assert(waiter != nullptr);
  if (stopped) {
    waiter->result = Outcome::STOPPED;
  } else if (error != nullptr) {
    waiter->result = Outcome::ERROR;
    waiter->error  = std::move(error);
  } else {
    waiter->result = Outcome::VALUE;
    waiter->value  = _bytes;
  }
  // Do not destroy `this` here: `Operation::on_notify` disarms `_stop_callback` before delivering
  // completion, and `~Operation()` invokes `destroy()`. Touch nothing on `this` after `notify()`.
  waiter->notify(waiter);
}

}  // namespace kvikio::experimental::detail
