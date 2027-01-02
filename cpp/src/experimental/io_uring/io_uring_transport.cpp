/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/host_staging.hpp"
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

IoUringTransport::IoUringTransport(IoUringOptions const& io_uring,
                                   HostStagingOptions const& host_staging,
                                   std::span<ReactorGroup const> reactor_groups,
                                   std::shared_ptr<HostStagingAllocator> host_staging_allocator,
                                   CudaFaultCallback on_cuda_fault,
                                   WorkerExitListener* on_exit)
  : _options{io_uring}
{
  if (reactor_groups.empty()) {
    bool staged                       = false;
    DynamicStagingDomain* dyn_domain  = nullptr;
    HostStagingPool const* fixed_pool = nullptr;
    if (host_staging_allocator != nullptr) {
      HostStagingDomainSpec const spec{HostStagingTransportKind::LOCAL, -1, io_uring.num_reactors};
      auto domain =
        DynamicStagingDomain::create(std::move(host_staging_allocator), spec, std::size_t{64});
      if (domain != nullptr) {
        dyn_domain = domain.get();
        staged     = true;
        _dynamic_domains.push_back(std::move(domain));
      }
    } else {
      _staging_pools.reserve(1);
      _staging_pools.push_back(HostStagingPool::create(host_staging, io_uring.num_reactors));
      fixed_pool          = &_staging_pools.back();
      _host_staging_bytes = fixed_pool->total_bytes();
      staged              = !fixed_pool->empty();
    }

    _reactors.reserve(io_uring.num_reactors);
    _all_read_reactors.reserve(io_uring.num_reactors);
    if (staged) { _staged_read_reactors.reserve(io_uring.num_reactors); }
    for (std::size_t i = 0; i < io_uring.num_reactors; ++i) {
      ReactorConfig config{
        io_uring.use_direct_io, io_uring.slices_per_pass, io_uring.low_service_interval};
      config.on_cuda_fault = on_cuda_fault;
      if (dyn_domain != nullptr) {
        config.dynamic_staging = &dyn_domain->partition(i);
      } else if (fixed_pool != nullptr && !fixed_pool->empty()) {
        config.staging_blocks      = fixed_pool->blocks_for_reactor(i);
        config.staging_block_bytes = fixed_pool->block_bytes();
      }
      _reactors.push_back(std::make_unique<IoUringReactor>(
        std::move(config), "kvikio-iour-" + std::to_string(i), on_exit));
      auto* const raw = _reactors.back().get();
      _all_read_reactors.push_back(raw);
      if (staged) { _staged_read_reactors.push_back(raw); }
    }
  } else {
    if (host_staging_allocator == nullptr) {
      if (!host_staging.blocks.empty() || host_staging.blocks_owner != nullptr) {
        throw_invalid(
          "caller-provided host staging blocks must be configured per ReactorGroup, not at top "
          "level");
      }
      // Validate cross-group external staging blocks and CPU affinity for every group before
      // allocating staging pools or starting workers.
      std::vector<HostStagingOptions const*> group_stagings;
      group_stagings.reserve(reactor_groups.size());
      for (auto const& group : reactor_groups) {
        if (group.host_staging.has_value()) { group_stagings.push_back(&*group.host_staging); }
      }
      validate_external_staging_blocks(group_stagings);
    }

    std::vector<std::vector<int>> resolved_cpus;
    resolved_cpus.reserve(reactor_groups.size());
    std::size_t total_reactors = 0;
    std::size_t total_readers  = 0;
    for (auto const& group : reactor_groups) {
      resolved_cpus.push_back(resolve_group_cpus(group.cpus));
      total_reactors += group.num_read_reactors + group.num_write_reactors;
      total_readers += group.num_read_reactors;
    }

    _num_groups = reactor_groups.size();
    _groups     = std::make_unique<GroupState[]>(_num_groups);
    if (host_staging_allocator != nullptr) {
      _dynamic_domains.reserve(_num_groups);
    } else {
      _staging_pools.reserve(_num_groups);
    }
    _reactors.reserve(total_reactors);
    _all_read_reactors.reserve(total_readers);
    _staged_read_reactors.reserve(total_readers);

    for (std::size_t g = 0; g < _num_groups; ++g) {
      auto const& group                 = reactor_groups[g];
      auto const group_reactors         = group.num_read_reactors + group.num_write_reactors;
      DynamicStagingDomain* dyn_domain  = nullptr;
      HostStagingPool const* fixed_pool = nullptr;
      bool group_staged                 = false;

      if (host_staging_allocator != nullptr) {
        HostStagingDomainSpec const spec{
          HostStagingTransportKind::LOCAL, group.device_id, group_reactors};
        auto domain = DynamicStagingDomain::create(host_staging_allocator, spec, std::size_t{64});
        if (domain != nullptr) {
          dyn_domain   = domain.get();
          group_staged = true;
          _dynamic_domains.push_back(std::move(domain));
        }
      } else {
        auto const& effective_staging =
          group.host_staging.has_value() ? *group.host_staging : host_staging;
        _staging_pools.push_back(HostStagingPool::create(effective_staging,
                                                         group_reactors,
                                                         group.device_id,
                                                         resolved_cpus[g],
                                                         /*validate_intervals=*/false));
        fixed_pool = &_staging_pools.back();
        if (fixed_pool->total_bytes() >
            std::numeric_limits<std::size_t>::max() - _host_staging_bytes) {
          throw_invalid("host staging size overflows");
        }
        _host_staging_bytes += fixed_pool->total_bytes();
        group_staged = !fixed_pool->empty();
      }

      auto& state       = _groups[g];
      state.device_id   = group.device_id;
      state.read_begin  = _all_read_reactors.size();
      state.read_count  = group.num_read_reactors;
      state.has_staging = group_staged;

      auto const prefix     = "kv-g" + std::to_string(group.device_id);
      std::size_t pool_slot = 0;
      for (std::size_t r = 0; r < group.num_read_reactors; ++r, ++pool_slot) {
        ReactorConfig config{
          io_uring.use_direct_io, io_uring.slices_per_pass, io_uring.low_service_interval};
        config.on_cuda_fault = on_cuda_fault;
        config.device_id     = group.device_id;
        config.cpus          = resolved_cpus[g];
        if (dyn_domain != nullptr) {
          config.dynamic_staging = &dyn_domain->partition(pool_slot);
        } else if (fixed_pool != nullptr && !fixed_pool->empty()) {
          config.staging_blocks      = fixed_pool->blocks_for_reactor(pool_slot);
          config.staging_block_bytes = fixed_pool->block_bytes();
        }
        _reactors.push_back(std::make_unique<IoUringReactor>(
          std::move(config), prefix + "-r" + std::to_string(r), on_exit));
        auto* const raw = _reactors.back().get();
        _all_read_reactors.push_back(raw);
        if (group_staged) { _staged_read_reactors.push_back(raw); }
      }
      state.write_begin = _reactors.size();
      state.write_count = group.num_write_reactors;
      for (std::size_t w = 0; w < group.num_write_reactors; ++w, ++pool_slot) {
        ReactorConfig config{
          io_uring.use_direct_io, io_uring.slices_per_pass, io_uring.low_service_interval};
        config.on_cuda_fault = on_cuda_fault;
        config.device_id     = group.device_id;
        config.cpus          = resolved_cpus[g];
        if (dyn_domain != nullptr) {
          config.dynamic_staging = &dyn_domain->partition(pool_slot);
        } else if (fixed_pool != nullptr && !fixed_pool->empty()) {
          config.staging_blocks      = fixed_pool->blocks_for_reactor(pool_slot);
          config.staging_block_bytes = fixed_pool->block_bytes();
        }
        _reactors.push_back(std::make_unique<IoUringReactor>(
          std::move(config), prefix + "-w" + std::to_string(w), on_exit));
      }
    }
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
  _reactors.clear();
  _all_read_reactors.clear();
  _staged_read_reactors.clear();
}

bool IoUringTransport::accepts(ObjectImpl const& object) const noexcept
{
  return object.kind() == ObjectImpl::Kind::LOCAL_FILE &&
         dynamic_cast<LocalFile const*>(&object) != nullptr;
}

std::size_t IoUringTransport::host_staging_bytes() const noexcept
{
  if (!_dynamic_domains.empty()) {
    std::size_t total = 0;
    for (auto const& domain : _dynamic_domains) {
      total += domain->held_bytes();
    }
    return total;
  }
  return _host_staging_bytes;
}

bool IoUringTransport::supports_device_reads(int device_id) const noexcept
{
  if (_staged_read_reactors.empty()) { return false; }
  if (_num_groups == 0 || device_id < 0) { return true; }
  for (std::size_t i = 0; i < _num_groups; ++i) {
    if (_groups[i].device_id == device_id) {
      return _groups[i].has_staging && _groups[i].read_count != 0;
    }
  }
  return false;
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

void IoUringTransport::reclaim_idle_staging() noexcept
{
  if (_dynamic_domains.empty()) { return; }
  for (auto& reactor : _reactors) {
    reactor->request_idle_staging_reclaim();
  }
}

bool IoUringTransport::has_pending_staging_reclaim() const noexcept
{
  for (auto const& domain : _dynamic_domains) {
    if (domain != nullptr && domain->has_pending_reclaim_request()) { return true; }
  }
  return false;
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
                              bool has_device_target)
{
  assert(non_empty_slices != 0 && total_bytes != 0);
  assert(inline_nodes.size() >= max_dispatch_fanout);

  auto const priority =
    requested_priority == IoPriority::AUTO ? IoPriority::HIGH : requested_priority;

  std::span<IoUringReactor* const> pool;
  std::atomic<std::size_t>* counter = &_next_host;
  if (!has_device_target) {
    pool = _all_read_reactors;
  } else if (_num_groups == 0) {
    pool = _staged_read_reactors;
  } else {
    GroupState* matched = nullptr;
    for (std::size_t i = 0; i < _num_groups; ++i) {
      if (_groups[i].device_id == device_id) {
        matched = &_groups[i];
        break;
      }
    }
    if (matched == nullptr) {
      throw std::system_error(
        ENOTSUP, std::generic_category(), "kvikio: no reactor group configured for target device");
    }
    if (!matched->has_staging) {
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: target ReactorGroup has no host staging configured for device reads");
    }
    if (matched->read_count == 0) {
      throw std::system_error(ENOTSUP,
                              std::generic_category(),
                              "kvikio: target ReactorGroup has no read reactors configured");
    }
    pool    = {_all_read_reactors.data() + matched->read_begin, matched->read_count};
    counter = &matched->next_read;
  }

  if (pool.empty()) {
    throw std::system_error(ENOTSUP,
                            std::generic_category(),
                            has_device_target
                              ? "kvikio: no staged read reactors configured for device reads"
                              : "kvikio: no read reactors configured");
  }

  // Pick up to max_dispatch_fanout least-backlogged accepting reactors; rotating start breaks
  // ties. Skip stopped/faulted reactors unless none remain (one then rejects with its error).
  auto const count    = pool.size();
  auto const start    = counter->fetch_add(1, std::memory_order_relaxed) % count;
  auto const selected = std::min(count, max_dispatch_fanout);
  std::array<std::pair<std::size_t, std::size_t>, max_dispatch_fanout> ranked{};
  std::size_t ranked_size = 0;
  for (std::size_t distance = 0; distance < count; ++distance) {
    auto const& reactor = *pool[(start + distance) % count];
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
    auto* const reactor = pool[(start + ranked[0].second) % count];
    inline_nodes[0].init(owner,
                         object,
                         observer,
                         slices.data(),
                         first,
                         last,
                         total_bytes,
                         non_empty_slices,
                         priority,
                         device_id,
                         stream);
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

  auto* const reactor0 = pool[(start + ranked[0].second) % count];
  auto* const reactor1 = pool[(start + ranked[1].second) % count];
  inline_nodes[0].init(owner,
                       object,
                       observer,
                       slices.data(),
                       first,
                       best_mid,
                       best_left_bytes,
                       best_left_count,
                       priority,
                       device_id,
                       stream);
  inline_nodes[1].init(owner,
                       object,
                       observer,
                       slices.data(),
                       right_begin,
                       last,
                       total_bytes - best_left_bytes,
                       non_empty_slices - best_left_count,
                       priority,
                       device_id,
                       stream);
  // Publish both credits before enqueueing either node so reactor0 completing early cannot
  // destroy `Operation` while reactor1's node is still being enqueued.
  owner.set_initial_tasks(2);
  reactor0->enqueue(&inline_nodes[0]);
  reactor1->enqueue(&inline_nodes[1]);
}

std::unique_ptr<Transport> make_io_uring_transport(IoContextOptions const& options,
                                                   CudaFaultCallback on_cuda_fault,
                                                   WorkerExitListener* on_exit)
{
  return std::make_unique<IoUringTransport>(options.io_uring,
                                            options.host_staging,
                                            options.reactor_groups,
                                            options.host_staging_allocator,
                                            on_cuda_fault,
                                            on_exit);
}

}  // namespace kvikio::experimental::detail
