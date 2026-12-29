/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/io_uring/io_uring_planner.hpp"

#include <sys/uio.h>

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

namespace {

// When an EOF-ending chunk starts at aligned file/memory offsets and the caller declares enough
// trailing `HostChunk::capacity`, round the physical read length up to `dio_offset_align` so the
// tail stays on `O_DIRECT` (the kernel stops at EOF without touching the page cache).
[[nodiscard]] std::size_t aligned_eof_direct_length(HostChunk const& chunk,
                                                    LocalFile const& file) noexcept
{
  auto const& alignment = file.alignment();
  if (!alignment.supported || alignment.offset_align == 0 || alignment.mem_align == 0) {
    return chunk.range.size;
  }
  auto const offset_align = std::size_t{alignment.offset_align};
  auto const mem_align    = std::size_t{alignment.mem_align};
  auto const bytes        = chunk.range.size;
  if (chunk.range.end() != file.size() || bytes % offset_align == 0) { return bytes; }
  if (chunk.range.offset % offset_align != 0 ||
      reinterpret_cast<std::uintptr_t>(chunk.data) % mem_align != 0) {
    return bytes;
  }
  if (bytes > std::numeric_limits<std::size_t>::max() - (offset_align - 1)) { return bytes; }
  auto const padded = ((bytes + offset_align - 1) / offset_align) * offset_align;
  return chunk.capacity >= padded ? padded : bytes;
}

}  // namespace

ByteRange align_to_physical(ByteRange logical,
                            std::size_t file_size,
                            std::size_t alignment) noexcept
{
  if (logical.size == 0 || logical.offset >= max_file_range_end) { return {0, 0}; }
  auto const clamped_end =
    std::min(saturating_add(logical.offset, logical.size), max_file_range_end);
  auto const begin   = align_down(logical.offset, alignment);
  auto const end_cap = std::min(align_up(file_size, alignment), max_file_range_end);
  auto const end     = std::min(align_up(clamped_end, alignment), end_cap);
  return end > begin ? ByteRange{begin, end - begin} : ByteRange{begin, 0};
}

PlanStep plan_next_op_into(RequestNode& node,
                           IoUringOp& out,
                           bool use_direct_io,
                           std::size_t backlog_bytes)
{
  assert(!node.empty());
  auto const* const file = dynamic_cast<LocalFile const*>(node.object());
  if (file == nullptr) {
    throw std::invalid_argument("io_uring reactor: request holds a foreign object");
  }

  auto const idx    = node.slice_index;
  auto const& slice = node.slices()[idx];
  if (slice.range.empty()) { throw std::invalid_argument("io_uring reactor: zero-sized slice"); }

  out.clear();
  bool const direct_fd = direct_io_available(use_direct_io, file->direct_io_fd());

  if (slice.host_chunks.empty()) {
    auto* const base = static_cast<std::uint8_t*>(slice.host_buffer);
    if (base == nullptr) { throw std::invalid_argument("io_uring reactor: host buffer is null"); }

    auto const end_byte  = slice.range.size;
    auto const remaining = end_byte - node.byte_cursor;
    auto const bytes     = std::min(max_read_sqe_bytes, remaining);
    ByteRange const physical{slice.range.offset + node.byte_cursor, bytes};
    iovec const buffer{base + node.byte_cursor, bytes};
    bool const direct =
      direct_fd &&
      is_direct_io_compatible(physical, std::span<iovec const>{&buffer, 1}, file->alignment());

    out.coordinator    = node.owner;
    out.file           = file;
    out.observer       = node.observer();
    out.slice          = &slice;
    out.slice_index    = idx;
    out.io_range       = physical;
    out.expected_bytes = bytes;
    out.fd             = direct ? file->direct_io_fd() : file->buffered_fd();
    out.use_direct_io  = direct;
    out.iovecs.push_back(buffer);

    node.byte_cursor += bytes;
    node.consume_bytes(bytes);
    bool const finished_slice = node.byte_cursor >= end_byte;
    if (finished_slice) { node.finish_current_slice(); }
    return PlanStep{bytes, finished_slice};
  }

  auto const target     = std::clamp(backlog_bytes, min_dynamic_io_size, max_dynamic_io_size);
  auto const max_iovecs = static_cast<std::size_t>(IOV_MAX);
  auto const chunk_end  = slice.host_chunks.size();

  std::size_t const first_chunk = node.chunk_cursor;
  assert(chunk_end > first_chunk);
  std::size_t cursor        = first_chunk;
  std::size_t current_end   = 0;
  std::size_t logical_bytes = 0;
  bool current_direct       = false;
  bool op_padded            = false;

  while (cursor < chunk_end) {
    auto const& chunk = slice.host_chunks[cursor];
    if (chunk.data == nullptr) {
      throw std::invalid_argument("io_uring reactor: host chunk is null");
    }
    auto const bytes = chunk.range.size;
    if (bytes == 0) { throw std::invalid_argument("io_uring reactor: empty host chunk"); }
    auto const physical_bytes = direct_fd ? aligned_eof_direct_length(chunk, *file) : bytes;
    bool const chunk_padded   = physical_bytes > bytes;
    iovec const iov{chunk.data, physical_bytes};
    ByteRange const chunk_io_range{chunk.range.offset, physical_bytes};
    // Break runs when direct-I/O eligibility flips so an unaligned EOF tail chunk without trailing
    // capacity does not force preceding aligned chunks onto the page cache.
    bool const chunk_direct =
      direct_fd &&
      is_direct_io_compatible(chunk_io_range, std::span<iovec const>{&iov, 1}, file->alignment());

    if (!out.iovecs.empty()) {
      bool const contiguous  = !op_padded && current_end == chunk.range.offset;
      bool const fits_bytes  = physical_bytes <= target - std::min(target, out.io_range.size);
      bool const fits_iovecs = out.iovecs.size() < max_iovecs;
      bool const same_direct = current_direct == chunk_direct;
      if (!contiguous || !fits_bytes || !fits_iovecs || !same_direct) { break; }
    } else {
      out.io_range   = ByteRange{chunk.range.offset, 0};
      current_end    = chunk.range.offset;
      current_direct = chunk_direct;
    }

    out.iovecs.push_back(iov);
    out.io_range.size += physical_bytes;
    logical_bytes += bytes;
    current_end += bytes;
    op_padded = op_padded || chunk_padded;
    ++cursor;
  }

  if (out.iovecs.empty()) {
    throw std::logic_error("io_uring reactor: slice produced no physical operations");
  }

  out.chunks = make_chunk_range(first_chunk, cursor);

  bool const direct =
    direct_fd && is_direct_io_compatible(out.io_range, out.iovecs.span(), file->alignment());
  if (!direct && out.io_range.size > logical_bytes) {
    auto const pad = out.io_range.size - logical_bytes;
    assert(out.iovecs.back().iov_len > pad);
    out.iovecs.back().iov_len -= pad;
    out.io_range.size = logical_bytes;
  }
  out.coordinator    = node.owner;
  out.file           = file;
  out.observer       = node.observer();
  out.slice          = &slice;
  out.slice_index    = idx;
  out.expected_bytes = logical_bytes;
  out.fd             = direct ? file->direct_io_fd() : file->buffered_fd();
  out.use_direct_io  = direct;

  node.chunk_cursor = cursor;
  node.consume_bytes(logical_bytes);
  bool const finished_slice = cursor >= slice.host_chunks.size();
  if (finished_slice) { node.finish_current_slice(); }
  return PlanStep{logical_bytes, finished_slice};
}

}  // namespace kvikio::experimental::detail
