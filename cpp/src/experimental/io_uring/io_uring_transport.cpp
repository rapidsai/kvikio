/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <liburing.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cstddef>
#include <memory>
#include <string>
#include <system_error>
#include <utility>

#include <kvikio/experimental/io_types.hpp>

#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

std::string io_uring_probe_error_hint(int errc)
{
  return IoUringRing::init_error_hint(errc,
                                      "kvikio: io_uring is not usable (io_uring_setup failed)");
}

int probe_io_uring() noexcept
{
  static std::atomic<int> cached{-1};
  if (auto const value = cached.load(std::memory_order_acquire); value >= 0) { return value; }
  // Raw syscall preserves errno directly (liburing's -errno collides with -1 for EPERM).
  io_uring_params params{};
  auto const fd    = ::syscall(__NR_io_uring_setup, 1U, &params);
  int const result = fd < 0 ? errno : 0;
  if (fd >= 0) { ::close(static_cast<int>(fd)); }
  // Cache only success; never cache failures across callers because a thread-specific seccomp
  // policy or transient limit (e.g. EMFILE/ENOMEM) can deny one thread while others are permitted.
  if (result == 0) { cached.store(0, std::memory_order_release); }
  return result;
}

IoUringTransport::IoUringTransport(IoUringOptions const& options, WorkerExitListener* on_exit)
  : _options{options}
{
  ReactorConfig const config{
    options.use_direct_io, options.slices_per_pass, options.low_service_interval};
  _reactors.reserve(options.num_reactors);
  for (std::size_t i = 0; i < options.num_reactors; ++i) {
    _reactors.push_back(
      std::make_unique<IoUringReactor>(config, "kvikio-iour-" + std::to_string(i), on_exit));
  }
  try {
    for (auto& reactor : _reactors) {
      reactor->start();
    }
  } catch (...) {
    for (auto& reactor : _reactors) {
      reactor->shutdown();
    }
    throw;
  }
}

IoUringTransport::~IoUringTransport()
{
  request_stop();
  join();
}

bool IoUringTransport::accepts(ObjectImpl const& object) const noexcept
{
  return object.kind() == ObjectImpl::Kind::LOCAL_FILE &&
         dynamic_cast<LocalFile const*>(&object) != nullptr;
}

std::shared_ptr<ObjectImpl const> IoUringTransport::open(std::string_view path,
                                                         OpenOptions const& options)
{
  if (options.write_mode.has_value()) {
    throw NotImplementedError(
      "kvikio: writable opens of the io_uring transport are not implemented yet");
  }
  return LocalFile::open_read(path, _options.use_direct_io);
}

void IoUringTransport::wake() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->wake();
  }
}

void IoUringTransport::request_stop() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->request_stop();
  }
}

void IoUringTransport::join() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->shutdown();
  }
}

bool IoUringTransport::on_worker_thread() const noexcept
{
  return std::any_of(_reactors.begin(), _reactors.end(), [](auto const& reactor) {
    return reactor->on_worker_thread();
  });
}

void IoUringTransport::submit(RequestCore& owner,
                              ObjectImpl const& object,
                              SliceObserver* observer,
                              std::span<ReadSlice const> slices,
                              std::size_t total_bytes,
                              std::size_t non_empty_slices,
                              IoPriority requested_priority,
                              std::span<RequestNode> inline_nodes,
                              int device_id,
                              CUstream stream,
                              bool has_device_target) noexcept
{
  (void)device_id;
  (void)stream;
  (void)has_device_target;
  assert(non_empty_slices != 0 && total_bytes != 0);
  assert(inline_nodes.size() >= max_dispatch_fanout);

  auto const priority =
    requested_priority == IoPriority::AUTO ? IoPriority::HIGH : requested_priority;

  // Pick up to max_dispatch_fanout least-backlogged accepting reactors; rotating start breaks
  // ties. Skip stopped/faulted reactors unless none remain (one then rejects with its error).
  auto const count    = _reactors.size();
  auto const start    = _next.fetch_add(1, std::memory_order_relaxed) % count;
  auto const selected = std::min(count, max_dispatch_fanout);
  std::array<std::pair<std::size_t, std::size_t>, max_dispatch_fanout> ranked{};
  std::size_t ranked_size = 0;
  for (std::size_t distance = 0; distance < count; ++distance) {
    auto const& reactor = *_reactors[(start + distance) % count];
    if (!reactor.is_accepting()) continue;
    std::pair<std::size_t, std::size_t> const entry{reactor.queued_bytes(), distance};
    std::size_t position = ranked_size < selected ? ranked_size++ : ranked_size;
    while (position > 0 && entry < ranked[position - 1]) {
      if (position < ranked_size) { ranked[position] = ranked[position - 1]; }
      --position;
    }
    if (position < ranked_size) { ranked[position] = entry; }
  }
  if (ranked_size == 0) {
    ranked[0]   = {0, 0};
    ranked_size = 1;
  }

  // Trim leading and trailing zero-byte slices so every enqueued node starts and ends on a
  // non-empty slice and never carries an all-empty range.
  std::size_t first = 0;
  while (first < slices.size() && slices[first].range.size == 0) {
    ++first;
  }
  std::size_t last = slices.size();
  while (last > first && slices[last - 1].range.size == 0) {
    --last;
  }
  assert(first < last);

  if (ranked_size == 1 || non_empty_slices == 1) {
    auto* const reactor = _reactors[(start + ranked[0].second) % count].get();
    inline_nodes[0].init(
      owner, object, observer, slices.data(), first, last, total_bytes, non_empty_slices, priority);
    owner.set_initial_tasks(1);
    reactor->enqueue(&inline_nodes[0]);
    return;
  }

  // Single-pass contiguous range split minimizing max(left_bytes, right_bytes) while keeping at
  // least one non-empty slice in each half.
  std::size_t prefix_bytes     = 0;
  std::size_t prefix_non_empty = 0;
  std::size_t best_mid         = first + 1;
  std::size_t best_left_bytes  = 0;
  std::size_t best_left_count  = 0;
  std::size_t best_peak        = total_bytes;
  for (std::size_t i = first; i < last; ++i) {
    auto const bytes = slices[i].range.size;
    if (bytes == 0) continue;
    prefix_bytes += bytes;
    ++prefix_non_empty;
    if (prefix_non_empty < non_empty_slices) {
      auto const peak = std::max(prefix_bytes, total_bytes - prefix_bytes);
      if (best_left_count == 0 || peak < best_peak) {
        best_peak       = peak;
        best_mid        = i + 1;
        best_left_bytes = prefix_bytes;
        best_left_count = prefix_non_empty;
      }
    }
  }

  // `slices[best_mid - 1]` is guaranteed non-empty; advance `right_begin` past any zero-byte gap.
  std::size_t right_begin = best_mid;
  while (right_begin < last && slices[right_begin].range.size == 0) {
    ++right_begin;
  }
  assert(best_left_count != 0 && best_left_count < non_empty_slices);
  assert(right_begin < last);

  auto* const reactor0 = _reactors[(start + ranked[0].second) % count].get();
  auto* const reactor1 = _reactors[(start + ranked[1].second) % count].get();
  inline_nodes[0].init(owner,
                       object,
                       observer,
                       slices.data(),
                       first,
                       best_mid,
                       best_left_bytes,
                       best_left_count,
                       priority);
  inline_nodes[1].init(owner,
                       object,
                       observer,
                       slices.data(),
                       right_begin,
                       last,
                       total_bytes - best_left_bytes,
                       non_empty_slices - best_left_count,
                       priority);
  // Publish both credits before enqueueing either node so reactor0 completing early cannot
  // destroy `Operation` while reactor1's node is still being enqueued.
  owner.set_initial_tasks(2);
  reactor0->enqueue(&inline_nodes[0]);
  reactor1->enqueue(&inline_nodes[1]);
}

std::unique_ptr<Transport> make_io_uring_transport(IoUringOptions const& options,
                                                   WorkerExitListener* on_exit)
{
  return std::make_unique<IoUringTransport>(options, on_exit);
}

}  // namespace kvikio::experimental::detail
