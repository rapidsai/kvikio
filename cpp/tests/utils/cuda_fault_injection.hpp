/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include <cuda.h>

#include <kvikio/shim/cuda.hpp>

namespace kvikio::test {

/// Lock-free fault-injection script shared between test thread and reactor worker threads.
/// Construct RAII guards before submitting GPU work and destroy only after draining/closing.
struct CudaFaultScript {
  std::atomic<int> injected_error{static_cast<int>(CUDA_SUCCESS)};
  std::atomic<std::uintptr_t> target_handle{0};
  std::atomic<void const*> last_handle{nullptr};
  std::atomic<std::size_t> fail_on_call{0};
  std::atomic<std::int64_t> remaining_failures{-1};
  std::atomic<bool> call_real_first{false};
  std::atomic<std::size_t> total_calls{0};
  std::atomic<std::size_t> matched_calls{0};
  std::atomic<std::size_t> injected_calls{0};

  void set_error(CUresult code,
                 std::int64_t max_failures = -1,
                 std::size_t on_call       = 0,
                 bool run_real_first       = false) noexcept
  {
    call_real_first.store(run_real_first, std::memory_order_relaxed);
    fail_on_call.store(on_call, std::memory_order_relaxed);
    remaining_failures.store(max_failures, std::memory_order_relaxed);
    injected_error.store(static_cast<int>(code), std::memory_order_release);
  }

  void set_target_handle(void const* handle) noexcept
  {
    target_handle.store(reinterpret_cast<std::uintptr_t>(handle), std::memory_order_release);
  }

  void clear() noexcept
  {
    injected_error.store(static_cast<int>(CUDA_SUCCESS), std::memory_order_release);
  }

  void reset_counters() noexcept
  {
    total_calls.store(0, std::memory_order_relaxed);
    matched_calls.store(0, std::memory_order_relaxed);
    injected_calls.store(0, std::memory_order_relaxed);
  }

  template <class RealCall>
  [[nodiscard]] CUresult invoke(void const* handle, RealCall&& real_call) noexcept
  {
    last_handle.store(handle, std::memory_order_relaxed);
    total_calls.fetch_add(1, std::memory_order_relaxed);
    auto const filter = target_handle.load(std::memory_order_acquire);
    if (filter != 0 && reinterpret_cast<std::uintptr_t>(handle) != filter) { return real_call(); }
    auto const call_num = matched_calls.fetch_add(1, std::memory_order_acq_rel) + 1;

    auto const err = static_cast<CUresult>(injected_error.load(std::memory_order_acquire));
    if (err == CUDA_SUCCESS) { return real_call(); }

    auto const target_call = fail_on_call.load(std::memory_order_acquire);
    if (target_call != 0 && call_num != target_call) { return real_call(); }

    auto rem = remaining_failures.load(std::memory_order_acquire);
    while (rem > 0) {
      if (remaining_failures.compare_exchange_weak(
            rem, rem - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        break;
      }
    }
    if (rem == 0) { return real_call(); }

    if (call_real_first.load(std::memory_order_acquire)) { (void)real_call(); }
    injected_calls.fetch_add(1, std::memory_order_acq_rel);
    return err;
  }
};

namespace detail {

[[nodiscard]] inline void const* first_handle_ptr() noexcept { return nullptr; }

template <class First, class... Rest>
[[nodiscard]] inline void const* first_handle_ptr(First first, Rest...) noexcept
{
  if constexpr (std::is_pointer_v<First>) {
    return static_cast<void const*>(first);
  } else {
    return nullptr;
  }
}

template <auto MemberPtr, class FnType>
class ScopedCudaFaultImpl;

template <auto MemberPtr, class... Args>
class ScopedCudaFaultImpl<MemberPtr, CUresult(CUDAAPI*)(Args...)> {
 public:
  CudaFaultScript script{};

  ScopedCudaFaultImpl()
  {
    assert(_active == nullptr && "nested CUDA shim hook is not supported");
    auto& slot = kvikio::cudaAPI::instance().*MemberPtr;
    _original  = slot;
    _active    = this;
    slot       = &trampoline;
  }

  ~ScopedCudaFaultImpl()
  {
    kvikio::cudaAPI::instance().*MemberPtr = _original;
    _active                                = nullptr;
  }

  ScopedCudaFaultImpl(ScopedCudaFaultImpl const&)            = delete;
  ScopedCudaFaultImpl& operator=(ScopedCudaFaultImpl const&) = delete;

 private:
  static CUresult CUDAAPI trampoline(Args... args)
  {
    auto* const self = _active;
    return self->script.invoke(first_handle_ptr(args...), [&] { return self->_original(args...); });
  }

  using FnPtr = CUresult(CUDAAPI*)(Args...);
  FnPtr _original{nullptr};
  inline static ScopedCudaFaultImpl* _active{nullptr};
};

}  // namespace detail

/// Generic RAII fault-injection / call-counting guard for any plain function-pointer member of
/// `kvikio::cudaAPI` (e.g. `ScopedCudaFault<&kvikio::cudaAPI::EventQuery>`).
template <auto MemberPtr>
using ScopedCudaFault = detail::ScopedCudaFaultImpl<
  MemberPtr,
  std::remove_reference_t<decltype(std::declval<kvikio::cudaAPI&>().*MemberPtr)>>;

/// RAII fault-injection / call-counting guard for `kvikio::cudaAPI::MemcpyBatchAsync`
/// (`AnyCallable`).
struct ScopedMemcpyBatchAsyncFault {
  CudaFaultScript script{};
  kvikio::detail::AnyCallable original{};

  ScopedMemcpyBatchAsyncFault() : original{kvikio::cudaAPI::instance().MemcpyBatchAsync}
  {
#if CUDA_VERSION >= 12080
    if (!original) { return; }
    auto* const sc   = &script;
    auto* const orig = &original;
#if CUDA_VERSION >= 13000
    kvikio::cudaAPI::instance().MemcpyBatchAsync.set([sc, orig](CUdeviceptr* dsts,
                                                                CUdeviceptr* srcs,
                                                                std::size_t* sizes,
                                                                std::size_t num_copies,
                                                                CUmemcpyAttributes* attrs,
                                                                std::size_t* attrs_idxs,
                                                                std::size_t num_attrs,
                                                                CUstream stream) -> CUresult {
      return sc->invoke(stream, [&] {
        return (*orig)(dsts, srcs, sizes, num_copies, attrs, attrs_idxs, num_attrs, stream);
      });
    });
#else
    kvikio::cudaAPI::instance().MemcpyBatchAsync.set([sc, orig](CUdeviceptr* dsts,
                                                                CUdeviceptr* srcs,
                                                                std::size_t* sizes,
                                                                std::size_t num_copies,
                                                                CUmemcpyAttributes* attrs,
                                                                std::size_t* attrs_idxs,
                                                                std::size_t num_attrs,
                                                                std::size_t* fail_idx,
                                                                CUstream stream) -> CUresult {
      return sc->invoke(stream, [&] {
        return (*orig)(
          dsts, srcs, sizes, num_copies, attrs, attrs_idxs, num_attrs, fail_idx, stream);
      });
    });
#endif
#endif
  }

  ~ScopedMemcpyBatchAsyncFault() { kvikio::cudaAPI::instance().MemcpyBatchAsync = original; }

  ScopedMemcpyBatchAsyncFault(ScopedMemcpyBatchAsyncFault const&)            = delete;
  ScopedMemcpyBatchAsyncFault& operator=(ScopedMemcpyBatchAsyncFault const&) = delete;

  [[nodiscard]] bool has_batch_api() const noexcept { return static_cast<bool>(original); }
};

}  // namespace kvikio::test
