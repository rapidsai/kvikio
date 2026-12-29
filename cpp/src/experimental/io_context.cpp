/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <cassert>
#include <cerrno>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_context_impl.hpp"
#ifdef KVIKIO_IO_URING_FOUND
#include "experimental/io_uring/io_uring_transport.hpp"
#endif
#include "experimental/read_request.hpp"

namespace kvikio::experimental {

namespace detail {

namespace {

[[nodiscard]] std::uint64_t next_context_id() noexcept
{
  static std::atomic<std::uint64_t> counter{1};
  return counter.fetch_add(1, std::memory_order_relaxed);
}

[[nodiscard]] bool has_remote_uri_scheme(std::string_view path) noexcept
{
  auto const sep = path.find("://");
  if (sep == std::string_view::npos || sep == 0) return false;
  auto const scheme   = path.substr(0, sep);
  auto const is_alpha = [](char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  };
  auto const is_scheme_char = [&](char c) noexcept {
    return is_alpha(c) || (c >= '0' && c <= '9') || c == '+' || c == '-' || c == '.' || c == '_';
  };
  if (!is_alpha(scheme.front())) return false;
  for (char const c : scheme) {
    if (!is_scheme_char(c)) return false;
  }
  constexpr std::string_view file_scheme = "file";
  if (scheme.size() == file_scheme.size()) {
    bool is_file = true;
    for (std::size_t i = 0; i < file_scheme.size(); ++i) {
      auto const lower = (scheme[i] >= 'A' && scheme[i] <= 'Z')
                           ? static_cast<char>(scheme[i] - 'A' + 'a')
                           : scheme[i];
      if (lower != file_scheme[i]) {
        is_file = false;
        break;
      }
    }
    if (is_file) return false;
  }
  return true;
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

void validate_host_staging(HostStagingOptions const& staging)
{
  bool const has_blocks = !staging.blocks.empty() || staging.blocks_owner != nullptr;
  if (staging.budget_bytes != 0 && has_blocks) {
    throw_invalid("host staging cannot set both budget_bytes and caller-provided blocks");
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

void validate_options(IoContextOptions const& options)
{
  if (options.transport != TransportPolicy::POSIX_LIBCURL && options.reactor_groups.empty() &&
      options.io_uring.num_reactors == 0) {
    throw_invalid("IoContext needs at least one reactor (io_uring.num_reactors)");
  }
  validate_host_staging(options.host_staging);
  for (auto const& group : options.reactor_groups) {
    if (group.host_staging.has_value()) { validate_host_staging(*group.host_staging); }
  }
  if (options.host_staging.budget_bytes != 0) {
    throw NotImplementedError("kvikio: self-allocated host staging is not implemented yet");
  }
  if (!options.reactor_groups.empty()) {
    throw NotImplementedError("kvikio: per-GPU reactor groups are not implemented yet");
  }
  if (!options.host_staging.blocks.empty() || options.host_staging.blocks_owner != nullptr) {
    throw NotImplementedError(
      "kvikio: caller-provided host staging blocks are not implemented yet");
  }
}

}  // namespace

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
/// once all workers exit. Reference-counted so it can outlive the transport.
class CloseState final : public AsyncSource, public WorkerExitListener, public SubmitGate {
 public:
  explicit CloseState(std::size_t workers) noexcept : _workers{workers} {}

  void attach_transport(Transport& transport) noexcept { _transport = &transport; }

  /// Serialize stopping the transport once so concurrent `close()` calls and `~IoContextImpl()`
  /// cannot outrun an in-progress `Transport::request_stop()` and destroy `_transport` early.
  /// Returns true only to the caller that initiated shutdown.
  bool stop_transport_once() noexcept
  {
    bool initiated = false;
    std::call_once(_stop_once, [this, &initiated]() noexcept {
      initiated                       = true;
      bool const no_active_submitters = close_gate();
      if (_transport != nullptr) { _transport->request_stop(); }
      if (no_active_submitters) {
        std::lock_guard lock(_mutex);
        _submitters_drained = true;
        _drained_cv.notify_all();
      }
    });
    return initiated;
  }

  /// Block until all in-flight `ReadOp::start_bytes()` calls have exited `Transport::submit()`.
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
      if (!initiated && _workers != 0) { _transport->wake(); }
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

  /// Mark close requested from `~IoContextImpl()` after stopping the transport.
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
  std::size_t _workers;
  Transport* _transport{nullptr};
  bool _close_requested{false};
  bool _submitters_drained{false};
  WaiterBase* _waiters{nullptr};
};

// -------------------------------------------------------------------------------------------------
// IoContextImpl

IoContextImpl::IoContextImpl(IoContextOptions options)
  : _id{next_context_id()}, _options{std::move(options)}
{
  validate_options(_options);

  switch (_options.transport) {
    case TransportPolicy::POSIX_LIBCURL:
      throw NotImplementedError(
        "kvikio: the POSIX_LIBCURL transport of IoContext is not implemented yet");
    case TransportPolicy::PREFER_IO_URING:
    case TransportPolicy::IO_URING: {
#ifdef KVIKIO_IO_URING_FOUND
      if (auto const error = probe_io_uring(); error != 0) {
        bool const forbidden = error == EPERM || error == EACCES || error == ENOSYS;
        std::string what     = io_uring_probe_error_hint(error);
        if (forbidden && _options.transport == TransportPolicy::PREFER_IO_URING) {
          what += " The POSIX and libcurl fallback of PREFER_IO_URING is not implemented yet.";
        }
        throw std::system_error(error, std::generic_category(), what);
      }
      _transport_kind = TransportKind::IO_URING;
      _close          = new CloseState{_options.io_uring.num_reactors};
      try {
        _transport = make_io_uring_transport(_options.io_uring, _close);
      } catch (...) {
        _close->release();
        throw;
      }
      _close->attach_transport(*_transport);
#else
      throw std::system_error(ENOTSUP,
                              std::generic_category(),
                              "kvikio: built without io_uring support (KvikIO_IO_URING_SUPPORT)");
#endif
      break;
    }
    default: throw_invalid("unknown IoContext transport policy");
  }
}

IoContextImpl::~IoContextImpl()
{
  if (_transport == nullptr) return;
  _close->mark_closed();
  if (_transport->on_worker_thread()) {
    // Contract violation: a reactor worker cannot join itself. Fail fast in debug builds; in
    // release builds log an error and hand the join to a detached helper thread rather than
    // self-joining (deadlock) or calling std::terminate() inside an embedded host process. A
    // detached thread cannot be joined during process teardown (`exit()`), which is why on-worker
    // destruction is strictly unsupported and callers must use `close()` + off-worker destruction.
    KVIKIO_LOG_ERROR(
      "kvikio: IoContext destroyed on its own reactor worker thread; call close() and destroy "
      "from another thread");
    assert(false && "IoContext must not be destroyed on its own reactor worker thread");
    auto* const raw_transport = _transport.release();
    auto* const raw_close     = std::exchange(_close, nullptr);
    try {
      // Move `_options` (which may retain `host_staging.blocks_owner` / `scheduler`) into the
      // helper thread so backing staging memory outlives `transport->join()` and destruction.
      std::thread([raw_transport, raw_close, options = std::move(_options)]() mutable noexcept {
        SourceRef const close{raw_close};
        std::unique_ptr<Transport> transport{raw_transport};
        raw_close->wait_submitters_drained();
        transport->join();
        transport.reset();
        (void)options;
      }).detach();
    } catch (...) {
      KVIKIO_LOG_ERROR("kvikio: cannot start the thread that joins a closed IoContext's workers");
    }
  } else {
    assert(SubmitGate::current_thread_gate() != _close &&
           "IoContext must not be destroyed inside an inline completion on the submitting thread");
    _close->wait_submitters_drained();
    _transport->join();
    _transport.reset();
    _close->release();
  }
}

void IoContextImpl::check_open() const
{
  if (_close != nullptr && _close->is_closed()) {
    throw std::logic_error("kvikio: the IoContext is closed");
  }
}

std::shared_ptr<ObjectImpl const> const& IoContextImpl::object_of(IoObject const& object) const
{
  if (object._impl == nullptr) { throw_invalid("the IoObject is empty"); }
  if (object._owner_id != _id) {
    throw_invalid("the IoObject was opened by a different IoContext");
  }
  if (!_transport->accepts(*object._impl)) {
    throw_invalid("the IoObject was opened by another transport");
  }
  return object._impl;
}

IoObject IoContextImpl::open(std::string_view path, OpenOptions const& options)
{
  check_open();
  if (has_remote_uri_scheme(path)) {
    throw NotImplementedError(
      "kvikio: remote object URI schemes are not implemented yet by IoContext");
  }
  return IoObject{_transport->open(path, options), _id};
}

BytesRequestDesc IoContextImpl::read(IoObject const& object,
                                     std::span<ReadSlice const> slices,
                                     bool copy_single_slice,
                                     ReadOptions const& options,
                                     ReadyChunkCallback on_chunk_ready)
{
  check_open();
  auto const& impl = object_of(object);
  return prepare_read_desc(*_transport,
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

IoContextImpl& IoContextAccess::impl(IoContext& context) { return *context._impl; }

}  // namespace detail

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

// -------------------------------------------------------------------------------------------------
// IoContext

IoContext::IoContext(IoContextOptions options)
  : _impl{std::make_unique<detail::IoContextImpl>(std::move(options))}
{
}

IoContext::~IoContext() = default;

TransportKind IoContext::transport() const noexcept { return _impl->transport_kind(); }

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
  (void)_impl->object_of(object);
  throw NotImplementedError("kvikio: writes of the io_uring transport are not implemented yet");
}

DoneSender IoContext::flush(IoObject const& object)
{
  _impl->check_open();
  (void)_impl->object_of(object);
  throw NotImplementedError("kvikio: flushes of the io_uring transport are not implemented yet");
}

DoneSender IoContext::close() { return DoneSender{_impl->close()}; }

}  // namespace kvikio::experimental
