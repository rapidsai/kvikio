/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>

#include <kvikio/experimental/detail/async.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "experimental/object.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

#ifndef NDEBUG
/// Named-field 64-bit hash of borrowed read slice and chunk descriptors (avoids reading struct
/// padding). Used in debug builds to detect caller mutation between call and completion.
[[nodiscard]] std::uint64_t hash_read_slices(std::span<ReadSlice const> slices) noexcept;
#endif

/// Validate @p slices synchronously and populate a zero-allocation `BytesRequestDesc` for an
/// inline `ReadOp`. Throws before returning a sender on invalid or unsupported inputs.
[[nodiscard]] BytesRequestDesc prepare_read_desc(Transport& transport,
                                                 SubmitGate* gate,
                                                 std::shared_ptr<ObjectImpl const> object,
                                                 std::span<ReadSlice const> slices,
                                                 bool copy_single_slice,
                                                 IoPriority priority,
                                                 ReadyChunkCallback on_chunk_ready = {},
                                                 DirectIoPolicy direct_io = DirectIoPolicy::AUTO,
                                                 GdsPolicy gds            = GdsPolicy::AUTO,
                                                 CUstream stream          = nullptr,
                                                 int device_id            = -1);

/// In-place lazy operation state for `read` and `batch_read`, constructed directly inside
/// `BasicSender::Operation::_inline_state` at `connect()` time. Strictly nested inside the
/// `Operation` lifetime (destroyed by `~Operation()` after `_stop_callback.reset()`).
class ReadOp final : public InlineOp, public RequestCore, public SliceObserver {
 public:
  explicit ReadOp(BytesRequestDesc&& desc, bool heap_allocated = false) noexcept;

  /// Emplace a `ReadOp` into caller-provided aligned SBO storage, falling back to a non-throwing
  /// heap allocation when @p storage is null, under-sized, or under-aligned (returns `nullptr` on
  /// allocation failure so `Operation::start()` completes with an error instead of overflowing).
  [[nodiscard]] static InlineOp* emplace_into(BytesRequestDesc&& desc,
                                              void* storage,
                                              std::size_t storage_size) noexcept;

  void destroy() noexcept override
  {
    if (_heap_allocated) {
      delete this;
    } else {
      this->~ReadOp();
    }
  }
  void start_bytes(Waiter<std::size_t>& waiter) noexcept override;
  void request_stop() noexcept override { RequestCore::request_stop(); }

  void on_slice_progress(std::size_t slice_index,
                         ReadSlice const& slice,
                         ByteRange done,
                         ChunkRange chunks,
                         bool success) noexcept override;
  void on_ready_batch(std::span<ReadyChunk const> batch) noexcept override;

 protected:
  void on_stop() noexcept override;
  void resolved(std::exception_ptr error, bool stopped) noexcept override;

 private:
  ~ReadOp() = default;

  [[nodiscard]] std::span<ReadSlice const> slices() const noexcept
  {
    return {request_slices(), _slice_count};
  }

  Transport* _transport{nullptr};
  SubmitGate* _gate{nullptr};
  std::shared_ptr<ObjectImpl const> _object;
  ReadSlice _inline_slice{};
  std::array<RequestNode, max_dispatch_fanout> _nodes{};
  ReadyChunkCallback _on_chunk_ready{};
  std::unique_ptr<std::atomic<std::size_t>[]> _slice_delivered{};
  std::size_t _slice_count{0};
  Waiter<std::size_t>* _waiter{nullptr};
  bool _heap_allocated{false};
  std::atomic<bool> _active_in_transport{false};
#ifndef NDEBUG
  bool _verify_borrowed{false};
  std::uint64_t _debug_hash{0};
#endif
};

}  // namespace kvikio::experimental::detail
