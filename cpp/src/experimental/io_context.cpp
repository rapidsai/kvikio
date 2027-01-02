/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <sched.h>

#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/http/uri_parser.hpp"
#include "experimental/io_context_impl.hpp"
#ifdef KVIKIO_IO_URING_FOUND
#include "experimental/io_uring/io_uring_transport.hpp"
#endif
#ifdef KVIKIO_IO_URING_HTTP_FOUND
#include "experimental/http/http_transport.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#endif
#include "experimental/read_request.hpp"

namespace kvikio::experimental {

namespace detail {

[[nodiscard]] std::size_t validate_dynamic_domain_plan(HostStagingDomainSpec const& spec,
                                                       HostStagingDomainPlan const& plan)
{
  // Stealer counts occupy the low 62 bits of `_steal_state` (bit 63 = pause, bit 62 = exit).
  constexpr std::uint64_t k_max_steal_reactors = (std::uint64_t{1} << 62) - 1U;
  if (spec.num_reactors == 0U) { throw_invalid("host staging requires at least one reactor"); }
  if (spec.num_reactors > k_max_steal_reactors) {
    throw_invalid("host staging reactor count exceeds stealer counter capacity");
  }
  if (!plan.enabled) {
    if (plan.initial_blocks_per_reactor != 0U) {
      throw_invalid("disabled dynamic host staging domain cannot request initial blocks");
    }
    return 0U;
  }
  if (plan.block_bytes == 0U || plan.block_bytes % staging_block_alignment != 0U) {
    throw_invalid("the host staging block size must be a non-zero multiple of 4 KiB");
  }
  if (plan.initial_blocks_per_reactor >
      std::numeric_limits<std::size_t>::max() / spec.num_reactors) {
    throw_invalid("host staging block count overflows");
  }
  auto const total_blocks = plan.initial_blocks_per_reactor * spec.num_reactors;
  if (total_blocks > std::numeric_limits<std::size_t>::max() / plan.block_bytes) {
    throw_invalid("host staging size overflows");
  }
  return total_blocks * plan.block_bytes;
}

namespace {

[[nodiscard]] std::uint64_t next_context_id() noexcept
{
  static std::atomic<std::uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] bool has_non_empty_host_staging(HostStagingOptions const& staging) noexcept
{
  return staging.budget_bytes != 0 || !staging.blocks.empty() || staging.blocks_owner != nullptr;
}

void validate_host_staging(HostStagingOptions const& staging)
{
  bool const has_blocks = !staging.blocks.empty() || staging.blocks_owner != nullptr;
  if (staging.budget_bytes != 0 && has_blocks) {
    throw_invalid("host staging cannot set both budget_bytes and caller-provided blocks");
  }
  if (staging.blocks.empty() && staging.blocks_owner != nullptr) {
    throw_invalid("host staging blocks_owner cannot be set without blocks");
  }
  if (staging.budget_bytes != 0 || has_blocks) {
    if (staging.block_bytes == 0 || staging.block_bytes % staging_block_alignment != 0) {
      throw_invalid("the host staging block size must be a non-zero multiple of 4 KiB");
    }
  }
  if (staging.budget_bytes != 0 && staging.budget_bytes < staging.block_bytes) {
    throw_invalid("the host staging budget must be at least one block");
  }
}

[[nodiscard]] std::size_t planned_pool_staging_bytes(HostStagingOptions const& staging,
                                                     std::size_t num_reactors)
{
  if (num_reactors == 0) { throw_invalid("host staging requires at least one reactor"); }
  validate_host_staging(staging);
  if (!staging.blocks.empty()) {
    if (staging.blocks.size() < num_reactors) {
      throw_invalid("caller-provided host staging requires at least one block per reactor");
    }
    if (staging.blocks.size() > std::numeric_limits<std::size_t>::max() / staging.block_bytes) {
      throw_invalid("host staging size overflows");
    }
    return staging.blocks.size() * staging.block_bytes;
  }
  if (staging.budget_bytes != 0) {
    auto const blocks_per_reactor = staging.budget_bytes / staging.block_bytes;
    if (blocks_per_reactor > std::numeric_limits<std::size_t>::max() / num_reactors) {
      throw_invalid("host staging block count overflows");
    }
    auto const total_blocks = blocks_per_reactor * num_reactors;
    if (total_blocks > std::numeric_limits<std::size_t>::max() / staging.block_bytes) {
      throw_invalid("host staging size overflows");
    }
    return total_blocks * staging.block_bytes;
  }
  return 0;
}

void validate_transport_and_groups(IoContextOptions const& options)
{
  switch (options.transport) {
    case TransportPolicy::PREFER_IO_URING:
    case TransportPolicy::IO_URING:
    case TransportPolicy::POSIX_LIBCURL: break;
    default: throw_invalid("unknown IoContext transport policy");
  }
  if (!options.enable_local && !options.http.has_value()) {
    throw_invalid("IoContext must enable at least one transport (enable_local or http)");
  }

  bool const has_dynamic = options.host_staging_allocator != nullptr;
  if (has_dynamic) {
    if (has_non_empty_host_staging(options.host_staging)) {
      throw_invalid("host_staging_allocator cannot be combined with top-level host_staging");
    }
    if (options.http.has_value() && has_non_empty_host_staging(options.http->host_staging)) {
      throw_invalid("host_staging_allocator cannot be combined with http->host_staging");
    }
    if (options.host_staging_allocator->idle_reclaim_timeout() <= std::chrono::milliseconds{0}) {
      throw_invalid("host staging idle_reclaim_timeout must be positive");
    }
    if (options.host_staging_allocator->pressure_idle_reclaim_timeout() <
        std::chrono::milliseconds{0}) {
      throw_invalid("host staging pressure_idle_reclaim_timeout must be non-negative");
    }
  }

  std::vector<HostStagingOptions const*> all_external_stagings;
  if (options.enable_local) {
    if (!has_dynamic) { validate_host_staging(options.host_staging); }
    if (!options.reactor_groups.empty()) {
      if (!has_dynamic &&
          (!options.host_staging.blocks.empty() || options.host_staging.blocks_owner != nullptr)) {
        throw_invalid(
          "caller-provided host staging blocks must be configured per ReactorGroup, not at top "
          "level");
      }
      if (!has_dynamic) {
        all_external_stagings.reserve(options.reactor_groups.size() +
                                      (options.http.has_value() ? 1U : 0U));
      }
      for (std::size_t i = 0; i < options.reactor_groups.size(); ++i) {
        auto const& group = options.reactor_groups[i];
        if (group.device_id < 0) { throw_invalid("ReactorGroup device_id must be non-negative"); }
        for (std::size_t j = 0; j < i; ++j) {
          if (options.reactor_groups[j].device_id == group.device_id) {
            throw_invalid("ReactorGroup device_id must be unique across reactor_groups");
          }
        }
        if (group.num_read_reactors >
            std::numeric_limits<std::size_t>::max() - group.num_write_reactors) {
          throw_invalid("ReactorGroup reactor count overflows");
        }
        if (group.num_read_reactors + group.num_write_reactors == 0) {
          throw_invalid("ReactorGroup needs at least one reactor");
        }
        for (int const cpu : group.cpus) {
          if (cpu < 0 || cpu >= CPU_SETSIZE) {
            throw_invalid("ReactorGroup cpu id is out of valid range [0, CPU_SETSIZE)");
          }
        }
        if (group.host_staging.has_value()) {
          if (has_dynamic) {
            throw_invalid("host_staging_allocator cannot be combined with per-group host_staging");
          }
          validate_host_staging(*group.host_staging);
          all_external_stagings.push_back(&*group.host_staging);
        }
      }
    } else if (!has_dynamic) {
      if (options.http.has_value()) {
        all_external_stagings.push_back(&options.host_staging);
      } else {
        HostStagingOptions const* const top_staging = &options.host_staging;
        validate_external_staging_blocks(std::span{&top_staging, 1U});
      }
    }
  } else {
    if (has_non_empty_host_staging(options.host_staging)) {
      throw_invalid(
        "top-level host_staging cannot be set when enable_local is false; configure "
        "http->host_staging instead");
    }
    if (!options.reactor_groups.empty()) {
      throw_invalid("reactor_groups cannot be set when enable_local is false");
    }
  }

  if (options.http.has_value()) {
    options.http->validate();
    if (!has_dynamic) {
      validate_host_staging(options.http->host_staging);
      all_external_stagings.push_back(&options.http->host_staging);
    }
  }
  if (!all_external_stagings.empty()) { validate_external_staging_blocks(all_external_stagings); }

  if (options.transport == TransportPolicy::POSIX_LIBCURL) {
    throw NotImplementedError(
      "kvikio: the POSIX_LIBCURL transport of IoContext is not implemented yet");
  }
  if (options.enable_local && options.reactor_groups.empty() &&
      options.io_uring.num_reactors == 0) {
    throw_invalid("IoContext needs at least one reactor (io_uring.num_reactors)");
  }
}

[[nodiscard]] std::size_t compute_planned_host_staging_bytes(IoContextOptions const& options)
{
  validate_transport_and_groups(options);
  std::size_t total      = 0;
  auto const add_checked = [&total](std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - total) {
      throw_invalid("planned host staging size overflows");
    }
    total += bytes;
  };
  if (options.host_staging_allocator != nullptr) {
    auto const& alloc = *options.host_staging_allocator;
    if (options.enable_local) {
      if (options.reactor_groups.empty()) {
        HostStagingDomainSpec const spec{
          HostStagingTransportKind::LOCAL, -1, options.io_uring.num_reactors};
        add_checked(validate_dynamic_domain_plan(spec, alloc.plan_domain(spec)));
      } else {
        for (auto const& group : options.reactor_groups) {
          HostStagingDomainSpec const spec{HostStagingTransportKind::LOCAL,
                                           group.device_id,
                                           group.num_read_reactors + group.num_write_reactors};
          add_checked(validate_dynamic_domain_plan(spec, alloc.plan_domain(spec)));
        }
      }
    }
    if (options.http.has_value()) {
#ifdef KVIKIO_IO_URING_HTTP_FOUND
      http::http_placement_config const place_cfg{*options.http};
      auto const http_reactors = http::discover_and_plan_http_reactors(place_cfg).plan.num_reactors;
      HostStagingDomainSpec const spec{HostStagingTransportKind::HTTP, -1, http_reactors};
      auto const plan = alloc.plan_domain(spec);
      if (plan.enabled && !options.http->hold_slot_during_copy) {
        throw_invalid(
          "host_staging_allocator requires http->hold_slot_during_copy to be true when HTTP "
          "dynamic staging is enabled");
      }
      add_checked(validate_dynamic_domain_plan(spec, plan));
#else
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
#endif
    }
    return total;
  }

  if (options.enable_local) {
    if (options.reactor_groups.empty()) {
      total = planned_pool_staging_bytes(options.host_staging, options.io_uring.num_reactors);
    } else {
      for (auto const& group : options.reactor_groups) {
        auto const group_reactors = group.num_read_reactors + group.num_write_reactors;
        auto const& effective_staging =
          group.host_staging.has_value() ? *group.host_staging : options.host_staging;
        add_checked(planned_pool_staging_bytes(effective_staging, group_reactors));
      }
    }
  }
  if (options.http.has_value()) {
#ifdef KVIKIO_IO_URING_HTTP_FOUND
    if (has_non_empty_host_staging(options.http->host_staging) || !options.http->cpus.empty()) {
      http::http_placement_config const place_cfg{*options.http};
      auto const http_reactors = http::discover_and_plan_http_reactors(place_cfg).plan.num_reactors;
      add_checked(planned_pool_staging_bytes(options.http->host_staging, http_reactors));
    }
#else
    throw std::system_error(
      ENOTSUP,
      std::generic_category(),
      "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
#endif
  }
  return total;
}

[[nodiscard]] std::string format_cuda_error(CUresult code, std::string_view context)
{
  char const* err_name = nullptr;
  char const* err_str  = nullptr;
  if (code == CUDA_ERROR_STUB_LIBRARY) {
    err_name = "CUDA_ERROR_STUB_LIBRARY";
    err_str  = "The CUDA driver loaded is a stub library";
  } else {
    try {
      auto const& api = kvikio::cudaAPI::instance();
      if (api.GetErrorName == nullptr || api.GetErrorName(code, &err_name) != CUDA_SUCCESS) {
        err_name = nullptr;
      }
      if (api.GetErrorString == nullptr || api.GetErrorString(code, &err_str) != CUDA_SUCCESS) {
        err_str = nullptr;
      }
    } catch (...) {
      err_name = nullptr;
      err_str  = nullptr;
    }
  }

  std::string message;
  if (!context.empty()) {
    if (!context.starts_with("kvikio:")) { message += "kvikio: "; }
    message.append(context);
    message += ": ";
  } else {
    message += "kvikio: CUDA driver error: ";
  }
  if (err_name != nullptr) {
    message += err_name;
  } else {
    message += "CUresult(" + std::to_string(static_cast<int>(code)) + ")";
  }
  if (err_str != nullptr) {
    message += " (";
    message += err_str;
    message += ")";
  }
  return message;
}

[[nodiscard]] std::size_t count_local_workers(IoContextOptions const& options)
{
  if (!options.enable_local) { return 0; }
  if (options.reactor_groups.empty()) { return options.io_uring.num_reactors; }
  std::size_t total = 0;
  for (auto const& group : options.reactor_groups) {
    auto const group_reactors = group.num_read_reactors + group.num_write_reactors;
    if (group_reactors > std::numeric_limits<std::size_t>::max() - total) {
      throw_invalid("total reactor count overflows");
    }
    total += group_reactors;
  }
  return total;
}

}  // namespace

bool& current_thread_in_reactor_worker() noexcept
{
  thread_local bool in_worker{false};
  return in_worker;
}

bool& current_thread_in_footer_resolve_callback() noexcept
{
  thread_local bool in_callback{false};
  return in_callback;
}

// -------------------------------------------------------------------------------------------------
// AsyncOp: default fallbacks for unsupported operation kinds

void AsyncOp::start_bytes(Waiter<std::size_t>& waiter) noexcept
{
  complete_with_logic_error(waiter, "kvikio: this operation has no byte count");
}

void AsyncOp::start_done(Waiter<void>& waiter) noexcept
{
  complete_with_logic_error(waiter, "kvikio: this operation cannot be drained");
}

// -------------------------------------------------------------------------------------------------
// CloseState

/// Tracks context shutdown; lazily triggers transport stop on `start_done()` and completes waiters
/// once all workers exit. Reference-counted so it can outlive the transports.
class CloseState final : public AsyncSource, public WorkerExitListener, public SubmitGate {
 public:
  CloseState(std::size_t workers, bool enable_http)
    : _close_stop_source{enable_http ? std::stop_source{} : std::stop_source{std::nostopstate}},
      _workers{workers}
  {
  }

  void attach_local_transport(Transport& transport) noexcept { _local_transport = &transport; }
  void attach_remote_transport(Transport& transport) noexcept { _remote_transport = &transport; }

  [[nodiscard]] std::stop_token close_stop_token() const noexcept
  {
    return _close_stop_source.get_token();
  }

  /// Serialize stopping transports once so concurrent `close()` calls and `~IoContextImpl()`
  /// cannot outrun an in-progress `Transport::request_stop()` and destroy a transport early.
  /// Returns true only to the caller that initiated shutdown.
  bool stop_transport_once() noexcept
  {
    bool initiated = false;
    std::call_once(_stop_once, [this, &initiated]() noexcept {
      initiated                       = true;
      bool const no_active_submitters = close_gate();
      _close_stop_source.request_stop();
      if (_local_transport != nullptr) { _local_transport->request_stop(); }
      if (_remote_transport != nullptr) { _remote_transport->request_stop(); }
      if (no_active_submitters) {
        std::lock_guard lock(_mutex);
        _submitters_drained = true;
        _drained_cv.notify_all();
      }
    });
    return initiated;
  }

  /// Block until all in-flight data submissions and blocking control-plane calls have exited.
  void wait_submitters_drained() noexcept
  {
    std::unique_lock lock(_mutex);
    _drained_cv.wait(lock, [this] { return _submitters_drained; });
  }

  void add_ref() noexcept override { _refs.fetch_add(1, std::memory_order_relaxed); }

  void release() noexcept override
  {
    if (_refs.fetch_sub(1, std::memory_order_acq_rel) == 1) { delete this; }
  }

  void start_done(Waiter<void>& waiter) noexcept override
  {
    bool const initiated = stop_transport_once();

    WaiterBase* waiters = nullptr;
    bool done_now       = false;
    {
      std::lock_guard lock(_mutex);
      // A thread-local policy may have denied the first caller's eventfd write. While workers
      // remain, this lock keeps the last worker_exited() and thus transport destruction at bay.
      if (!initiated && _workers != 0) {
        if (_local_transport != nullptr) { _local_transport->wake(); }
        if (_remote_transport != nullptr) { _remote_transport->wake(); }
      }
      _close_requested = true;
      if (can_complete_locked()) {
        waiters  = std::exchange(_waiters, nullptr);
        done_now = true;
      } else {
        push_waiter(_waiters, waiter);
      }
    }
    notify_all<Waiter<void>>(waiters, [](Waiter<void>& queued) { queued.result = Outcome::VALUE; });
    if (done_now) {
      waiter.result = Outcome::VALUE;
      waiter.notify(&waiter);
    }
  }

  void worker_exited() noexcept override
  {
    WaiterBase* waiters = nullptr;
    {
      std::lock_guard lock(_mutex);
      if (_workers != 0) { --_workers; }
      if (can_complete_locked()) { waiters = std::exchange(_waiters, nullptr); }
    }
    notify_all<Waiter<void>>(waiters, [](Waiter<void>& queued) { queued.result = Outcome::VALUE; });
  }

  /// Mark close requested from `~IoContextImpl()` after stopping the transports.
  void mark_closed() noexcept
  {
    stop_transport_once();
    WaiterBase* waiters = nullptr;
    {
      std::lock_guard lock(_mutex);
      _close_requested = true;
      if (can_complete_locked()) { waiters = std::exchange(_waiters, nullptr); }
    }
    notify_all<Waiter<void>>(waiters, [](Waiter<void>& queued) { queued.result = Outcome::VALUE; });
  }

 protected:
  void on_submitters_drained() noexcept override
  {
    WaiterBase* waiters = nullptr;
    {
      std::lock_guard lock(_mutex);
      _submitters_drained = true;
      _drained_cv.notify_all();
      if (can_complete_locked()) { waiters = std::exchange(_waiters, nullptr); }
    }
    // Do not touch `this` after unlocking `_mutex`: `wait_submitters_drained()` may now let
    // `~IoContextImpl()` drop the last reference to `CloseState`.
    notify_all<Waiter<void>>(waiters, [](Waiter<void>& queued) { queued.result = Outcome::VALUE; });
  }

 private:
  ~CloseState() = default;

  [[nodiscard]] bool can_complete_locked() const noexcept
  {
    return _close_requested && _workers == 0 && _submitters_drained;
  }

  std::atomic<std::uint32_t> _refs{1};
  std::once_flag _stop_once;
  std::mutex _mutex;
  std::condition_variable _drained_cv;
  std::stop_source _close_stop_source;
  std::size_t _workers;
  Transport* _local_transport{nullptr};
  Transport* _remote_transport{nullptr};
  bool _close_requested{false};
  bool _submitters_drained{false};
  WaiterBase* _waiters{nullptr};
};

// -------------------------------------------------------------------------------------------------
// IoContextImpl

IoContextImpl::IoContextImpl(IoContextOptions options,
                             [[maybe_unused]] CudaFaultCallback on_cuda_fault)
  : _id{next_context_id()}, _options{std::move(options)}
{
  (void)compute_planned_host_staging_bytes(_options);

  switch (_options.transport) {
    case TransportPolicy::POSIX_LIBCURL:
      throw NotImplementedError(
        "kvikio: the POSIX_LIBCURL transport of IoContext is not implemented yet");
    case TransportPolicy::PREFER_IO_URING:
    case TransportPolicy::IO_URING: {
      if (_options.enable_local) {
#ifndef KVIKIO_IO_URING_FOUND
        throw std::system_error(ENOTSUP,
                                std::generic_category(),
                                "kvikio: built without io_uring support (KvikIO_IO_URING_SUPPORT)");
#endif
      }
      if (_options.http.has_value()) {
#ifndef KVIKIO_IO_URING_HTTP_FOUND
        throw std::system_error(
          ENOTSUP,
          std::generic_category(),
          "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
#endif
      }
#ifdef KVIKIO_IO_URING_FOUND
      if (_options.enable_local) {
        if (auto const error = probe_io_uring(); error != 0) {
          bool const forbidden = error == EPERM || error == EACCES || error == ENOSYS;
          std::string what     = io_uring_probe_error_hint(error);
          if (forbidden && _options.transport == TransportPolicy::PREFER_IO_URING) {
            what += " The POSIX and libcurl fallback of PREFER_IO_URING is not implemented yet.";
          }
          throw std::system_error(error, std::generic_category(), what);
        }
      }
      _transport_kind          = TransportKind::IO_URING;
      auto const local_workers = count_local_workers(_options);
      std::size_t remote_workers{0};
#ifdef KVIKIO_IO_URING_HTTP_FOUND
      std::optional<http::http_pool_placement> http_placement;
      if (_options.http.has_value()) {
        http::http_placement_config const place_cfg{*_options.http};
        http_placement = http::discover_and_plan_http_reactors(place_cfg);
        remote_workers = http_placement->plan.num_reactors;
      }
#endif
      if (remote_workers > std::numeric_limits<std::size_t>::max() - local_workers) {
        throw_invalid("total reactor count overflows");
      }
      bool allocator_bound = false;
      if (_options.host_staging_allocator != nullptr) {
        if (!_options.host_staging_allocator->try_bind()) {
          throw_invalid("HostStagingAllocator instance is already bound to another IoContext");
        }
        allocator_bound = true;
      }
      try {
        _close = new CloseState{local_workers + remote_workers, _options.http.has_value()};
        if (_options.enable_local) {
          _local_transport = make_io_uring_transport(_options, on_cuda_fault, _close);
          _close->attach_local_transport(*_local_transport);
        }
#ifdef KVIKIO_IO_URING_HTTP_FOUND
        if (_options.http.has_value()) {
          _remote_transport = make_http_transport(*_options.http,
                                                  *http_placement,
                                                  _options.host_staging_allocator,
                                                  on_cuda_fault,
                                                  _close,
                                                  _close->close_stop_token());
          _close->attach_remote_transport(*_remote_transport);
        }
#endif
      } catch (...) {
        // Atomic rollback: stop, join, and destroy every already-started transport BEFORE
        // releasing `CloseState` and unbinding the allocator so no worker thread can observe
        // dangling state or leave borrowed blocks behind.
        if (_remote_transport != nullptr) {
          _remote_transport->request_stop();
          _remote_transport->join();
          _remote_transport.reset();
        }
        if (_local_transport != nullptr) {
          _local_transport->request_stop();
          _local_transport->join();
          _local_transport.reset();
        }
        if (_close != nullptr) {
          _close->release();
          _close = nullptr;
        }
        if (allocator_bound) { _options.host_staging_allocator->unbind_on_rollback(); }
        throw;
      }
#endif
      break;
    }
    default: throw_invalid("unknown IoContext transport policy");
  }
}

IoContextImpl::~IoContextImpl()
{
  if (_local_transport == nullptr && _remote_transport == nullptr) {
    if (_close != nullptr) {
      _close->release();
      _close = nullptr;
    }
    return;
  }
  _close->mark_closed();
  bool const on_worker = (_local_transport != nullptr && _local_transport->on_worker_thread()) ||
                         (_remote_transport != nullptr && _remote_transport->on_worker_thread());
  if (on_worker) {
    // Contract violation: a reactor worker cannot join itself. Fail fast in debug builds; in
    // release builds log an error and hand the join to a detached helper thread rather than
    // self-joining (deadlock) or calling std::terminate() inside an embedded host process. A
    // detached thread cannot be joined during process teardown (`exit()`), which is why on-worker
    // destruction is strictly unsupported and callers must use `close()` + off-worker destruction.
    try {
      KVIKIO_LOG_ERROR(
        "kvikio: IoContext destroyed on its own reactor worker thread; call close() and destroy "
        "from another thread");
    } catch (...) {
    }
    assert(false && "IoContext must not be destroyed on its own reactor worker thread");
    auto* const raw_local  = _local_transport.release();
    auto* const raw_remote = _remote_transport.release();
    auto* const raw_close  = std::exchange(_close, nullptr);
    try {
      // Move `_options` (which may retain `host_staging.blocks_owner` / `scheduler` / `authorizer`)
      // into the helper thread so backing memory outlives `join()` and destruction.
      std::thread([raw_local,
                   raw_remote,
                   raw_close,
                   options = std::move(_options)]() mutable noexcept {
        SourceRef const close{raw_close};
        std::unique_ptr<Transport> local{raw_local};
        std::unique_ptr<Transport> remote{raw_remote};
        raw_close->wait_submitters_drained();
        if (remote != nullptr) { remote->join(); }
        if (local != nullptr) { local->join(); }
        remote.reset();
        local.reset();
        (void)options;
      }).detach();
    } catch (...) {
      try {
        KVIKIO_LOG_ERROR("kvikio: cannot start the thread that joins a closed IoContext's workers");
      } catch (...) {
      }
    }
  } else {
    assert(SubmitGate::current_thread_gate() != _close &&
           "IoContext must not be destroyed inside an inline completion on the submitting thread");
    _close->wait_submitters_drained();
    if (_remote_transport != nullptr) { _remote_transport->join(); }
    if (_local_transport != nullptr) { _local_transport->join(); }
    _remote_transport.reset();
    _local_transport.reset();
    _close->release();
    _close = nullptr;
  }
}

void IoContextImpl::check_open() const
{
  if (_close != nullptr && _close->is_closed()) {
    throw std::logic_error("kvikio: the IoContext is closed");
  }
}

void IoContextImpl::reclaim_idle_staging() noexcept
{
  if (_options.host_staging_allocator == nullptr) { return; }
  if (_close == nullptr || _close->is_closed()) { return; }
  if (_options.host_staging_allocator->held_bytes() == 0U) { return; }
  if (_local_transport != nullptr) { _local_transport->reclaim_idle_staging(); }
  if (_remote_transport != nullptr) { _remote_transport->reclaim_idle_staging(); }
}

bool IoContextImpl::has_pending_staging_reclaim() const noexcept
{
  if (_options.host_staging_allocator == nullptr) { return false; }
  if (_close == nullptr || _close->is_closed()) { return false; }
  if (_local_transport != nullptr && _local_transport->has_pending_staging_reclaim()) {
    return true;
  }
  if (_remote_transport != nullptr && _remote_transport->has_pending_staging_reclaim()) {
    return true;
  }
  return false;
}

bool IoContextImpl::supports(std::string_view path) const noexcept
{
  switch (http::classify_uri(path)) {
    case http::uri_scheme_kind::local: return _local_transport != nullptr;
    case http::uri_scheme_kind::s3:
      return _remote_transport != nullptr && _options.http.has_value() &&
             _options.http->authorizer != nullptr;
    case http::uri_scheme_kind::http:
    case http::uri_scheme_kind::https: return _remote_transport != nullptr;
    case http::uri_scheme_kind::unsupported: return false;
  }
  return false;
}

Transport& IoContextImpl::transport_for(ObjectImpl const& impl) const
{
  if (_local_transport != nullptr && _local_transport->accepts(impl)) { return *_local_transport; }
  if (_remote_transport != nullptr && _remote_transport->accepts(impl)) {
    return *_remote_transport;
  }
  throw_invalid("the IoObject was opened by another transport");
}

std::shared_ptr<ObjectImpl const> const& IoContextImpl::object_of(IoObject const& object) const
{
  if (object._impl == nullptr) { throw_invalid("the IoObject is empty"); }
  if (object._owner_id != _id) {
    throw_invalid("the IoObject was opened by a different IoContext");
  }
  (void)transport_for(*object._impl);
  return object._impl;
}

IoObject IoContextImpl::open(std::string_view path, OpenOptions const& options)
{
  if (_close == nullptr || !_close->try_enter_submit()) {
    throw std::logic_error("kvikio: the IoContext is closed");
  }
  struct GateGuard {
    CloseState* gate;
    ~GateGuard() noexcept { gate->leave_submit(); }
  } const gate_guard{_close};

  switch (http::classify_uri(path)) {
    case http::uri_scheme_kind::local: {
      if (_local_transport == nullptr) {
        throw std::system_error(
          ENOTSUP,
          std::generic_category(),
          "kvikio: local file transport is disabled in this IoContext (enable_local == false)");
      }
      if (options.open_hint != OpenHint::NONE || options.known_size.has_value() ||
          !options.etag.empty() || !options.headers.empty()) {
        throw_invalid(
          "remote OpenOptions fields (open_hint, known_size, etag, headers) are not valid for "
          "local paths");
      }
      return IoObject{_local_transport->open(path, options), _id};
    }
    case http::uri_scheme_kind::s3:
    case http::uri_scheme_kind::http:
    case http::uri_scheme_kind::https: {
      if (_remote_transport == nullptr) {
        throw std::system_error(ENOTSUP,
                                std::generic_category(),
                                "kvikio: HTTP/S3 transport is not enabled in this IoContext");
      }
      return IoObject{_remote_transport->open(path, options), _id};
    }
    case http::uri_scheme_kind::unsupported:
      throw NotImplementedError(
        "kvikio: remote object URI scheme is not implemented yet by IoContext");
  }
  throw NotImplementedError("kvikio: remote object URI scheme is not implemented yet by IoContext");
}

BytesRequestDesc IoContextImpl::read(IoObject const& object,
                                     std::span<ReadSlice const> slices,
                                     bool copy_single_slice,
                                     ReadOptions const& options,
                                     ReadyChunkCallback on_chunk_ready)
{
  check_open();
  auto const& impl = object_of(object);
  auto& transport  = transport_for(*impl);
  return prepare_read_desc(transport,
                           _close,
                           impl,
                           slices,
                           copy_single_slice,
                           options.priority,
                           on_chunk_ready,
                           options.direct_io,
                           options.gds,
                           options.stream,
                           options.device_id);
}

SourceRef IoContextImpl::close()
{
  _close->add_ref();
  return SourceRef{_close};
}

void IoContextImpl::warmup(std::string_view bucket_url) noexcept
{
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_close == nullptr || _remote_transport == nullptr || !_close->try_enter_submit()) { return; }
  struct GateGuard {
    CloseState* gate;
    ~GateGuard() noexcept { gate->leave_submit(); }
  } const gate_guard{_close};
  static_cast<HttpTransport*>(_remote_transport.get())->warmup(bucket_url);
#else
  (void)bucket_url;
#endif
}

void IoContextImpl::list_objects_paged(std::string_view bucket,
                                       std::string_view prefix,
                                       std::size_t page_size,
                                       std::function<bool(ListObjectsV2Page const&)> const& sink,
                                       std::optional<std::size_t> max_scanned)
{
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: list_objects_paged() cannot be called from a reactor worker thread");
  }
  if (_close == nullptr || !_close->try_enter_submit()) {
    throw std::logic_error("kvikio: the IoContext is closed");
  }
  struct GateGuard {
    CloseState* gate;
    ~GateGuard() noexcept { gate->leave_submit(); }
  } const gate_guard{_close};

#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport == nullptr) {
    throw std::system_error(ENOTSUP,
                            std::generic_category(),
                            "kvikio: HTTP/S3 transport is not enabled in this IoContext");
  }
  static_cast<HttpTransport*>(_remote_transport.get())
    ->list_objects_paged(bucket, prefix, page_size, sink, max_scanned);
#else
  (void)bucket;
  (void)prefix;
  (void)page_size;
  (void)sink;
  (void)max_scanned;
  throw std::system_error(
    ENOTSUP,
    std::generic_category(),
    "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
#endif
}

std::vector<ListEntry> IoContextImpl::list_objects(std::string_view bucket,
                                                   std::string_view prefix,
                                                   std::size_t page_size,
                                                   std::optional<std::size_t> max_keys,
                                                   std::optional<std::size_t> max_scanned)
{
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error("kvikio: list_objects() cannot be called from a reactor worker thread");
  }
  if (_close == nullptr || !_close->try_enter_submit()) {
    throw std::logic_error("kvikio: the IoContext is closed");
  }
  struct GateGuard {
    CloseState* gate;
    ~GateGuard() noexcept { gate->leave_submit(); }
  } const gate_guard{_close};

#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport == nullptr) {
    throw std::system_error(ENOTSUP,
                            std::generic_category(),
                            "kvikio: HTTP/S3 transport is not enabled in this IoContext");
  }
  return static_cast<HttpTransport*>(_remote_transport.get())
    ->list_objects(bucket, prefix, page_size, max_keys, max_scanned);
#else
  (void)bucket;
  (void)prefix;
  (void)page_size;
  (void)max_keys;
  (void)max_scanned;
  throw std::system_error(
    ENOTSUP,
    std::generic_category(),
    "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
#endif
}

std::size_t IoContextImpl::list_max_matches() const noexcept
{
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport != nullptr) {
    return static_cast<HttpTransport const*>(_remote_transport.get())->list_max_matches();
  }
#endif
  return 0U;
}

void IoContextImpl::resolve_footer_objects(
  std::span<std::string const> paths,
  std::function<void(FooterResolveResult)> const& on_result,
  std::stop_token stop)
{
  if (current_thread_in_footer_resolve_callback()) {
    throw std::logic_error(
      "kvikio: resolve_footer_objects() cannot be called re-entrantly from inside an on_result "
      "callback");
  }
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: resolve_footer_objects() cannot be called from a reactor worker thread");
  }
  if (_close == nullptr || !_close->try_enter_submit()) {
    throw std::logic_error("kvikio: the IoContext is closed");
  }
  struct GateGuard {
    CloseState* gate;
    ~GateGuard() noexcept { gate->leave_submit(); }
  } const gate_guard{_close};

#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport == nullptr) {
    throw std::system_error(ENOTSUP,
                            std::generic_category(),
                            "kvikio: HTTP/S3 transport is not enabled in this IoContext");
  }
  static_cast<HttpTransport*>(_remote_transport.get())
    ->resolve_footer_objects(_id, paths, on_result, std::move(stop));
#else
  (void)paths;
  (void)on_result;
  (void)stop;
  throw std::system_error(
    ENOTSUP,
    std::generic_category(),
    "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
#endif
}

std::size_t IoContextImpl::footer_stash_reserved_bytes() const noexcept
{
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport != nullptr) {
    return static_cast<HttpTransport const*>(_remote_transport.get())
      ->footer_stash_reserved_bytes();
  }
#endif
  return 0U;
}

std::size_t IoContextImpl::footer_stash_reserved_peak_bytes() const noexcept
{
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport != nullptr) {
    return static_cast<HttpTransport const*>(_remote_transport.get())
      ->footer_stash_reserved_peak_bytes();
  }
#endif
  return 0U;
}

HttpTransportStats IoContextImpl::http_stats() const noexcept
{
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  if (_remote_transport != nullptr) {
    return static_cast<HttpTransport const*>(_remote_transport.get())->stats();
  }
#endif
  return HttpTransportStats{};
}

IoContextImpl& IoContextAccess::impl(IoContext& context) { return *context._impl; }

}  // namespace detail

// -------------------------------------------------------------------------------------------------
// HostStagingAllocator

HostStagingAllocator::~HostStagingAllocator() noexcept = default;

// -------------------------------------------------------------------------------------------------
// CudaError

CudaError::CudaError(CUresult code) : CudaError(code, {}) {}

CudaError::CudaError(CUresult code, std::string_view context)
  : std::runtime_error(detail::format_cuda_error(code, context)), _code{code}
{
}

CudaError::~CudaError() noexcept = default;

// -------------------------------------------------------------------------------------------------
// IoObject

IoObject::IoObject(std::shared_ptr<detail::ObjectImpl const> impl, std::uint64_t owner_id) noexcept
  : _impl{std::move(impl)}, _owner_id{owner_id}
{
}

std::size_t IoObject::size() const noexcept { return _impl != nullptr ? _impl->size() : 0; }

bool IoObject::writable() const noexcept { return _impl != nullptr && _impl->writable(); }

std::string_view IoObject::identity() const noexcept
{
  return _impl != nullptr ? _impl->identity() : std::string_view{};
}

std::string_view IoObject::path() const noexcept
{
  return _impl != nullptr ? _impl->path() : std::string_view{};
}

std::string_view IoObject::etag() const noexcept
{
  return _impl != nullptr ? _impl->etag() : std::string_view{};
}

std::size_t IoObject::retained_bytes() const noexcept
{
  return _impl != nullptr ? _impl->retained_bytes() : 0;
}

bool IoObject::host_read_is_local(std::size_t offset, std::size_t size) const noexcept
{
  return _impl != nullptr && _impl->host_read_is_local(offset, size);
}

// -------------------------------------------------------------------------------------------------
// IoContext

IoContext::IoContext(IoContextOptions options) : IoContext{std::move(options), {}} {}

IoContext::IoContext(IoContextOptions options, CudaFaultCallback on_cuda_fault)
  : _impl{std::make_unique<detail::IoContextImpl>(std::move(options), on_cuda_fault)}
{
}

IoContext::~IoContext() = default;

TransportKind IoContext::transport() const noexcept { return _impl->transport_kind(); }

std::size_t IoContext::planned_host_staging_bytes(IoContextOptions const& options)
{
  auto const bytes = detail::compute_planned_host_staging_bytes(options);
  (void)detail::count_local_workers(options);
  for (auto const& group : options.reactor_groups) {
    (void)detail::resolve_group_cpus(group.cpus);
  }
  return bytes;
}

std::size_t IoContext::host_staging_bytes() const noexcept { return _impl->host_staging_bytes(); }

HostStagingStats IoContext::host_staging_stats() const noexcept
{
  return _impl->host_staging_stats();
}

void IoContext::reclaim_idle_staging() noexcept { _impl->reclaim_idle_staging(); }

bool IoContext::has_pending_staging_reclaim() const noexcept
{
  return _impl->has_pending_staging_reclaim();
}

bool IoContext::supports(std::string_view path) const noexcept { return _impl->supports(path); }

IoObject IoContext::open(std::string_view path, OpenOptions const& options)
{
  return _impl->open(path, options);
}

BytesSender IoContext::read(IoObject const& object,
                            ReadSlice const& slice,
                            ReadOptions const& options)
{
  return BytesSender{_impl->read(object, std::span<ReadSlice const>{&slice, 1}, true, options)};
}

BytesSender IoContext::batch_read(IoObject const& object,
                                  std::span<ReadSlice const> slices,
                                  ReadOptions const& options,
                                  ReadyChunkCallback on_chunk_ready)
{
  return BytesSender{_impl->read(object, slices, false, options, on_chunk_ready)};
}

BytesSender IoContext::write(IoObject const& object,
                             WriteSlice const& slice,
                             WriteOptions const& options)
{
  return write(object, std::span<WriteSlice const>{&slice, 1}, options);
}

BytesSender IoContext::write(IoObject const& object,
                             std::span<WriteSlice const>,
                             WriteOptions const&)
{
  _impl->check_open();
  auto const& impl = _impl->object_of(object);
  if (impl->kind() == detail::ObjectImpl::Kind::REMOTE_OBJECT) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: remote objects are read-only");
  }
  throw NotImplementedError("kvikio: writes of the io_uring transport are not implemented yet");
}

DoneSender IoContext::flush(IoObject const& object)
{
  _impl->check_open();
  auto const& impl = _impl->object_of(object);
  if (impl->kind() == detail::ObjectImpl::Kind::REMOTE_OBJECT) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: remote objects are read-only");
  }
  throw NotImplementedError("kvikio: flushes of the io_uring transport are not implemented yet");
}

void IoContext::warmup(std::string_view bucket_url) noexcept { _impl->warmup(bucket_url); }

void IoContext::list_objects_paged(std::string_view bucket,
                                   std::string_view prefix,
                                   std::size_t page_size,
                                   std::function<bool(ListObjectsV2Page const&)> const& sink,
                                   std::optional<std::size_t> max_scanned)
{
  _impl->list_objects_paged(bucket, prefix, page_size, sink, max_scanned);
}

std::vector<ListEntry> IoContext::list_objects(std::string_view bucket,
                                               std::string_view prefix,
                                               std::size_t page_size,
                                               std::optional<std::size_t> max_keys,
                                               std::optional<std::size_t> max_scanned)
{
  return _impl->list_objects(bucket, prefix, page_size, max_keys, max_scanned);
}

std::size_t IoContext::list_max_matches() const noexcept { return _impl->list_max_matches(); }

void IoContext::resolve_footer_objects(std::span<std::string const> paths,
                                       std::function<void(FooterResolveResult)> const& on_result,
                                       std::stop_token stop)
{
  _impl->resolve_footer_objects(paths, on_result, std::move(stop));
}

std::size_t IoContext::footer_stash_reserved_bytes() const noexcept
{
  return _impl->footer_stash_reserved_bytes();
}

std::size_t IoContext::footer_stash_reserved_peak_bytes() const noexcept
{
  return _impl->footer_stash_reserved_peak_bytes();
}

HttpTransportStats IoContext::http_stats() const noexcept { return _impl->http_stats(); }

DoneSender IoContext::close() { return DoneSender{_impl->close()}; }

}  // namespace kvikio::experimental
