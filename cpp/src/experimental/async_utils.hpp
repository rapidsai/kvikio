/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sched.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/detail/async.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

namespace kvikio::experimental::detail {

inline constexpr std::size_t staging_block_alignment = 4096;

/// Returns true only for CUDA Driver API errors that prove the target device's context or the
/// driver itself is irrecoverably dead and can no longer perform DMA. Device lookup failures
/// and uncorrectable ECC do not establish that an earlier copy has stopped.
[[nodiscard]] constexpr bool is_fatal_cuda_error(CUresult code) noexcept
{
  switch (code) {
    case CUDA_ERROR_ILLEGAL_ADDRESS:
    case CUDA_ERROR_LAUNCH_TIMEOUT:
    case CUDA_ERROR_LAUNCH_FAILED:
    case CUDA_ERROR_HARDWARE_STACK_ERROR:
    case CUDA_ERROR_ILLEGAL_INSTRUCTION:
    case CUDA_ERROR_MISALIGNED_ADDRESS:
    case CUDA_ERROR_INVALID_ADDRESS_SPACE:
    case CUDA_ERROR_INVALID_PC:
    case CUDA_ERROR_ASSERT:
    case CUDA_ERROR_CONTEXT_IS_DESTROYED:
    case CUDA_ERROR_DEINITIALIZED:
    case CUDA_ERROR_NOT_INITIALIZED:
    case CUDA_ERROR_MPS_CLIENT_TERMINATED: return true;
    default: break;
  }
  // Match newer CUDA driver terminal codes by value so older CUDA 12 headers compile cleanly.
  return static_cast<int>(code) == 226 /* CUDA_ERROR_CONTAINED */ ||
         static_cast<int>(code) == 721 /* CUDA_ERROR_TENSOR_MEMORY_LEAK */;
}

/// Returns true for process-global driver termination errors where teardown must skip further
/// CUDA calls (such as `cuEventDestroy` / `cuDevicePrimaryCtxRelease`).
[[nodiscard]] constexpr bool is_driver_dead_cuda_error(CUresult code) noexcept
{
  return code == CUDA_ERROR_DEINITIALIZED || code == CUDA_ERROR_NOT_INITIALIZED ||
         code == CUDA_ERROR_MPS_CLIENT_TERMINATED;
}

/// Returns true for device-health fatal CUDA errors that should take priority over ordinary errors
/// when multiple credits of one logical request fail.
[[nodiscard]] constexpr bool is_fatal_report_cuda_error(CUresult code) noexcept
{
  if (code == CUDA_ERROR_UNKNOWN || code == CUDA_ERROR_ECC_UNCORRECTABLE) { return true; }
  if (code == CUDA_ERROR_NOT_INITIALIZED || code == CUDA_ERROR_DEINITIALIZED) { return false; }
  return is_fatal_cuda_error(code);
}

static_assert(static_cast<int>(CUDA_ERROR_MPS_CLIENT_TERMINATED) == 810);
static_assert(!is_fatal_cuda_error(CUDA_ERROR_INVALID_CONTEXT));
static_assert(!is_fatal_cuda_error(CUDA_ERROR_UNKNOWN));
static_assert(!is_fatal_cuda_error(static_cast<CUresult>(911)));

/// Checks via `cuStreamIsCapturing` that @p stream is neither actively capturing nor in an
/// invalidated capture state. Must be called with a valid CUDA context current on the calling
/// thread. Returns `CUDA_SUCCESS` only when `cuStreamIsCapturing` succeeds and reports
/// `CU_STREAM_CAPTURE_STATUS_NONE`; returns `CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED` for any
/// non-NONE status (`ACTIVE`, `INVALIDATED`, or future statuses) and propagates query errors
/// directly (e.g. `CUDA_ERROR_STREAM_CAPTURE_IMPLICIT`).
[[nodiscard]] inline CUresult check_stream_not_capturing(kvikio::cudaAPI& cuda,
                                                         CUstream stream) noexcept
{
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  auto const rc                = cuda.StreamIsCapturing(stream, &status);
  if (rc != CUDA_SUCCESS) { return rc; }
  if (status != CU_STREAM_CAPTURE_STATUS_NONE) { return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED; }
  return CUDA_SUCCESS;
}

/// RAII guard that temporarily pushes @p target_ctx onto the calling thread's CUDA context stack
/// (only when `target_ctx != prior_ctx`), optionally releasing a retained primary context for
/// @p release_device on exit.
///
/// Matches KvikIO's `PushAndPopContext`: calls `cuCtxPopCurrent` once with zero speculative retry
/// chains. On normal exit, callers invoke `restore()` to propagate `cuCtxPopCurrent` failures; on
/// abnormal unwind, the destructor logs and releases best-effort without throwing.
class ScopedCudaContextPush {
 public:
  ScopedCudaContextPush(kvikio::cudaAPI& cuda,
                        CUcontext target_ctx,
                        char const* op_desc,
                        bool release_primary    = false,
                        CUdevice release_device = 0)
    : _cuda{cuda},
      _op_desc{op_desc},
      _release_primary{release_primary},
      _release_device{release_device}
  {
    if (auto const rc = _cuda.CtxGetCurrent(&_prior_ctx); rc != CUDA_SUCCESS) {
      release_retained_noexcept();
      throw CudaError(rc, std::string{"cuCtxGetCurrent failed "} + _op_desc);
    }
    if (target_ctx != nullptr && _prior_ctx != target_ctx) {
      if (auto const rc = _cuda.CtxPushCurrent(target_ctx); rc != CUDA_SUCCESS) {
        release_retained_noexcept();
        throw CudaError(rc, std::string{"cuCtxPushCurrent failed "} + _op_desc);
      }
      _pushed = true;
    }
  }

  ScopedCudaContextPush(ScopedCudaContextPush const&)            = delete;
  ScopedCudaContextPush& operator=(ScopedCudaContextPush const&) = delete;

  /// On normal exit propagate pop and retained primary context release failures.
  void restore()
  {
    CUresult pop_rc = CUDA_SUCCESS;
    if (_pushed) {
      _pushed = false;
      CUcontext popped{nullptr};
      pop_rc = _cuda.CtxPopCurrent(&popped);
    }
    auto const release_rc = release_retained_noexcept();
    if (pop_rc != CUDA_SUCCESS) {
      throw CudaError(pop_rc, std::string{"cuCtxPopCurrent failed "} + _op_desc);
    }
    if (release_rc != CUDA_SUCCESS) {
      throw CudaError(release_rc, std::string{"cuDevicePrimaryCtxRelease failed "} + _op_desc);
    }
  }

  ~ScopedCudaContextPush() noexcept
  {
    if (_pushed) {
      _pushed = false;
      CUcontext popped{nullptr};
      if (auto const pop_rc = _cuda.CtxPopCurrent(&popped); pop_rc != CUDA_SUCCESS) {
        (void)pop_rc;
        try {
          KVIKIO_LOG_WARN("kvikio: cuCtxPopCurrent failed during unwind %s (CUresult=%d)",
                          _op_desc != nullptr ? _op_desc : "",
                          static_cast<int>(pop_rc));
        } catch (...) {
        }
      }
    }
    release_retained_noexcept();
  }

 private:
  CUresult release_retained_noexcept() noexcept
  {
    if (!std::exchange(_release_primary, false)) { return CUDA_SUCCESS; }
    return _cuda.DevicePrimaryCtxRelease(_release_device);
  }

  kvikio::cudaAPI& _cuda;
  char const* _op_desc{nullptr};
  CUcontext _prior_ctx{nullptr};
  bool _pushed{false};
  bool _release_primary{false};
  CUdevice _release_device{0};
};

template <class Waiter, class Fill>
void notify_all(WaiterBase* list, Fill&& fill) noexcept
{
  while (list != nullptr) {
    auto* const next = list->next;  // notify may destroy the waiter
    fill(static_cast<Waiter&>(*list));
    list->notify(list);
    list = next;
  }
}

template <class Waiter>
void push_waiter(WaiterBase*& list, Waiter& waiter) noexcept
{
  waiter.next = list;
  list        = &waiter;
}

inline void complete_with_logic_error(WaiterBase& waiter, char const* what) noexcept
{
  try {
    waiter.error = std::make_exception_ptr(std::logic_error(what));
  } catch (...) {
    waiter.error = std::current_exception();
  }
  waiter.result = Outcome::ERROR;
  waiter.notify(&waiter);
}

[[noreturn]] inline void throw_invalid(std::string const& what)
{
  throw std::invalid_argument("kvikio: " + what);
}

[[nodiscard]] inline std::vector<int> resolve_group_cpus(std::span<int const> requested_cpus)
{
  if (requested_cpus.empty()) { return {}; }
  for (int const cpu : requested_cpus) {
    if (cpu < 0 || cpu >= CPU_SETSIZE) {
      throw_invalid("ReactorGroup cpu id is out of valid range [0, CPU_SETSIZE)");
    }
  }
  cpu_set_t inherited{};
  CPU_ZERO(&inherited);
  if (::sched_getaffinity(0, sizeof(inherited), &inherited) != 0) {
    int const error = errno;
    throw std::system_error(error, std::generic_category(), "kvikio: sched_getaffinity failed");
  }
  std::vector<int> effective;
  effective.reserve(requested_cpus.size());
  cpu_set_t seen{};
  CPU_ZERO(&seen);
  for (int const cpu : requested_cpus) {
    auto const idx = static_cast<std::size_t>(cpu);
    if (CPU_ISSET(idx, &inherited) && !CPU_ISSET(idx, &seen)) {
      CPU_SET(idx, &seen);
      effective.push_back(cpu);
    }
  }
  if (effective.empty()) {
    throw_invalid("ReactorGroup cpus have no overlap with the thread's inherited CPU affinity");
  }
  return effective;
}

inline void check_range(ByteRange range, std::size_t size, char const* what)
{
  if (range.size > std::numeric_limits<std::size_t>::max() - range.offset) {
    throw_invalid(std::string{what} + " range overflows");
  }
  if (range.offset + range.size > size) {
    throw_invalid(std::string{what} + " range [" + std::to_string(range.offset) + ", +" +
                  std::to_string(range.size) + ") is past the object's known length of " +
                  std::to_string(size) + " bytes; trim it to size() first");
  }
}

/// Validate caller-supplied external staging block intervals `[addr, addr + block_bytes)` across
/// all @p pools, rejecting null, unaligned, overflowing, duplicate, or overlapping blocks even when
/// different groups configure different `block_bytes`.
inline void validate_external_staging_blocks(std::span<HostStagingOptions const* const> pools)
{
  std::size_t total_blocks = 0;
  for (HostStagingOptions const* const pool : pools) {
    if (pool == nullptr || pool->blocks.empty()) { continue; }
    if (pool->block_bytes == 0 || pool->block_bytes % staging_block_alignment != 0) {
      throw_invalid("the host staging block size must be a non-zero multiple of 4 KiB");
    }
    if (pool->blocks.size() > std::numeric_limits<std::size_t>::max() - total_blocks) {
      throw_invalid("host staging block count overflows");
    }
    total_blocks += pool->blocks.size();
  }
  if (total_blocks == 0) { return; }

  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> intervals;
  intervals.reserve(total_blocks);
  for (HostStagingOptions const* const pool : pools) {
    if (pool == nullptr || pool->blocks.empty()) { continue; }
    auto const block_bytes = pool->block_bytes;
    for (void* const ptr : pool->blocks) {
      if (ptr == nullptr) { throw_invalid("caller-provided host staging block is null"); }
      auto const addr = reinterpret_cast<std::uintptr_t>(ptr);
      if (addr % staging_block_alignment != 0) {
        throw_invalid("caller-provided host staging block must be 4 KiB aligned");
      }
      if (addr > std::numeric_limits<std::uintptr_t>::max() - block_bytes) {
        throw_invalid("caller-provided host staging block address range overflows");
      }
      intervals.emplace_back(addr, addr + block_bytes);
    }
  }
  std::sort(intervals.begin(), intervals.end());
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    if (intervals[i - 1].second > intervals[i].first) {
      throw_invalid("external host staging blocks must not overlap or repeat");
    }
  }
}

}  // namespace kvikio::experimental::detail
