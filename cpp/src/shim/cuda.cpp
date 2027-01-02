/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>
#include <vector>

#include <kvikio/error.hpp>
#include <kvikio/shim/cuda.hpp>

namespace kvikio {

cudaAPI::cudaAPI()
{
  void* lib = load_library("libcuda.so.1");
  // Notice, the API version loaded must match the version used downstream. That is,
  // if a project uses the `_v2` CUDA Driver API or the newest Runtime API, the symbols
  // loaded should also be the `_v2` symbols. Thus, we use KVIKIO_STRINGIFY() to get
  // the name of the symbol through cude.h.
  get_symbol(Init, lib, KVIKIO_STRINGIFY(cuInit));
  get_symbol(MemHostAlloc, lib, KVIKIO_STRINGIFY(cuMemHostAlloc));
  get_symbol(MemFreeHost, lib, KVIKIO_STRINGIFY(cuMemFreeHost));
  get_symbol(MemHostRegister, lib, KVIKIO_STRINGIFY(cuMemHostRegister));
  get_symbol(MemHostUnregister, lib, KVIKIO_STRINGIFY(cuMemHostUnregister));
  get_symbol(MemHostGetDevicePointer, lib, KVIKIO_STRINGIFY(cuMemHostGetDevicePointer));
  get_symbol(MemcpyHtoDAsync, lib, KVIKIO_STRINGIFY(cuMemcpyHtoDAsync));
  get_symbol(MemcpyDtoHAsync, lib, KVIKIO_STRINGIFY(cuMemcpyDtoHAsync));
  get_symbol(MemcpyAsync, lib, KVIKIO_STRINGIFY(cuMemcpyAsync));
  get_symbol(PointerGetAttribute, lib, KVIKIO_STRINGIFY(cuPointerGetAttribute));
  get_symbol(PointerGetAttributes, lib, KVIKIO_STRINGIFY(cuPointerGetAttributes));
  get_symbol(CtxCreate, lib, KVIKIO_STRINGIFY(cuCtxCreate));
  get_symbol(CtxDestroy, lib, KVIKIO_STRINGIFY(cuCtxDestroy));
  get_symbol(CtxPushCurrent, lib, KVIKIO_STRINGIFY(cuCtxPushCurrent));
  get_symbol(CtxPopCurrent, lib, KVIKIO_STRINGIFY(cuCtxPopCurrent));
  get_symbol(CtxGetCurrent, lib, KVIKIO_STRINGIFY(cuCtxGetCurrent));
  get_symbol(CtxGetDevice, lib, KVIKIO_STRINGIFY(cuCtxGetDevice));
  get_symbol(MemGetAddressRange, lib, KVIKIO_STRINGIFY(cuMemGetAddressRange));
  get_symbol(GetErrorName, lib, KVIKIO_STRINGIFY(cuGetErrorName));
  get_symbol(GetErrorString, lib, KVIKIO_STRINGIFY(cuGetErrorString));
  get_symbol(DeviceGet, lib, KVIKIO_STRINGIFY(cuDeviceGet));
  get_symbol(DeviceGetCount, lib, KVIKIO_STRINGIFY(cuDeviceGetCount));
  get_symbol(DeviceGetAttribute, lib, KVIKIO_STRINGIFY(cuDeviceGetAttribute));
  get_symbol(DevicePrimaryCtxRetain, lib, KVIKIO_STRINGIFY(cuDevicePrimaryCtxRetain));
  get_symbol(DevicePrimaryCtxRelease, lib, KVIKIO_STRINGIFY(cuDevicePrimaryCtxRelease));
  get_symbol(StreamSynchronize, lib, KVIKIO_STRINGIFY(cuStreamSynchronize));
  get_symbol(StreamCreate, lib, KVIKIO_STRINGIFY(cuStreamCreate));
  get_symbol(StreamDestroy, lib, KVIKIO_STRINGIFY(cuStreamDestroy));
  get_symbol(DriverGetVersion, lib, KVIKIO_STRINGIFY(cuDriverGetVersion));
  get_symbol(EventSynchronize, lib, KVIKIO_STRINGIFY(cuEventSynchronize));
  get_symbol(EventCreate, lib, KVIKIO_STRINGIFY(cuEventCreate));
  get_symbol(EventDestroy, lib, KVIKIO_STRINGIFY(cuEventDestroy));
  get_symbol(EventRecord, lib, KVIKIO_STRINGIFY(cuEventRecord));
  get_symbol(EventQuery, lib, KVIKIO_STRINGIFY(cuEventQuery));
  get_symbol(LaunchHostFunc, lib, KVIKIO_STRINGIFY(cuLaunchHostFunc));
  get_symbol(StreamQuery, lib, KVIKIO_STRINGIFY(cuStreamQuery));
  get_symbol(MemHostGetFlags, lib, KVIKIO_STRINGIFY(cuMemHostGetFlags));
  get_symbol(CtxSetCurrent, lib, KVIKIO_STRINGIFY(cuCtxSetCurrent));
  get_symbol(StreamGetCtx, lib, KVIKIO_STRINGIFY(cuStreamGetCtx));
  get_symbol(StreamIsCapturing, lib, KVIKIO_STRINGIFY(cuStreamIsCapturing));

  KVIKIO_CUDA_DRIVER_TRY(DriverGetVersion(&driver_version));

#if CUDA_VERSION >= 12080
  // cuMemcpyBatchAsync was introduced in CUDA 12.8, and its parameters were changed in CUDA 13.0.
  try {
    decltype(cuMemcpyBatchAsync)* fp;
    get_symbol(fp, lib, KVIKIO_STRINGIFY(cuMemcpyBatchAsync));
    MemcpyBatchAsync.set(fp);
  } catch (std::runtime_error const&) {
    // Rethrow the exception if the CUDA driver version at runtime is satisfied but
    // cuMemcpyBatchAsync is not found.
    if (driver_version >= 12080) { throw; }
    // If the CUDA driver version at runtime is not satisfied, reset the wrapper. At the call site,
    // use the conventional cuMemcpyXtoXAsync API as the fallback.
    MemcpyBatchAsync.reset();
  }
#endif
}

cudaAPI& cudaAPI::instance()
{
  static cudaAPI _instance;
  return _instance;
}

bool is_cuda_available()
{
  try {
    cudaAPI::instance();
  } catch (std::runtime_error const&) {
    return false;
  }
  return true;
}

CUresult cudaAPI::cuda_memcpy_async(CUdeviceptr dst,
                                    CUdeviceptr src,
                                    std::size_t size,
                                    CUstream stream)
{
  return cuda_memcpy_batch_async({&dst, 1}, {&src, 1}, {&size, 1}, stream);
}

namespace {

#if CUDA_VERSION >= 12080
[[nodiscard]] bool scratch_ranges_overlap(std::span<CUdeviceptr const> a,
                                          std::span<CUdeviceptr const> b) noexcept
{
  auto const* const a_begin = reinterpret_cast<std::byte const*>(a.data());
  auto const* const a_end   = reinterpret_cast<std::byte const*>(a.data() + a.size());
  auto const* const b_begin = reinterpret_cast<std::byte const*>(b.data());
  auto const* const b_end   = reinterpret_cast<std::byte const*>(b.data() + b.size());
  std::less<std::byte const*> const less{};
  return less(a_begin, b_end) && less(b_begin, a_end);
}

CUresult run_memcpy_batch_async(cudaAPI& api,
                                std::span<CUdeviceptr> dst_ptrs,
                                std::span<CUdeviceptr> src_ptrs,
                                std::span<std::size_t const> sizes,
                                CUstream stream,
                                bool& attempted,
                                bool translate_registered_host_ptrs = true)
{
  CUmemcpyAttributes attrs{};
  attrs.srcAccessOrder     = CUmemcpySrcAccessOrder_enum::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
  std::size_t attrs_idxs[] = {0};
  // cuMemcpyBatchAsync does not translate the host address of `cuMemHostRegister`-ed memory to
  // its device address, unlike cuMemcpyAsync. The two differ when
  // CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM is 0 (e.g. on WSL2), so replace
  // pinned host pointers with their device aliases. See nvbug 7047727. Fixed in driver >=620.
  if (translate_registered_host_ptrs) {
    auto const to_device_aliases = [&api](std::span<CUdeviceptr> ptrs) -> CUresult {
      for (auto& ptr : ptrs) {
        CUmemorytype type{};
        auto const attr_result =
          api.PointerGetAttribute(&type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE, ptr);
        // CUDA reports INVALID_VALUE for unknown pointers. Other errors must stop the batch.
        if (attr_result == CUDA_ERROR_INVALID_VALUE) { continue; }
        if (attr_result != CUDA_SUCCESS) { return attr_result; }
        if (type != CU_MEMORYTYPE_HOST) { continue; }
        auto const result = api.MemHostGetDevicePointer(&ptr, reinterpret_cast<void*>(ptr), 0);
        if (result != CUDA_SUCCESS) { return result; }
      }
      return CUDA_SUCCESS;
    };
    if (auto const result = to_device_aliases(dst_ptrs); result != CUDA_SUCCESS) { return result; }
    if (auto const result = to_device_aliases(src_ptrs); result != CUDA_SUCCESS) { return result; }
  }
  attempted = true;
  return api.MemcpyBatchAsync(dst_ptrs.data(),
                              src_ptrs.data(),
                              const_cast<std::size_t*>(sizes.data()),
                              dst_ptrs.size(),
                              &attrs,
                              attrs_idxs,
                              static_cast<std::size_t>(1) /* num_attrs */,
#if CUDA_VERSION < 13000
                              static_cast<std::size_t*>(nullptr),
#endif
                              stream);
}
#endif

}  // namespace

CUresult cudaAPI::cuda_memcpy_batch_async(std::span<CUdeviceptr const> dsts,
                                          std::span<CUdeviceptr const> srcs,
                                          std::span<std::size_t const> sizes,
                                          CUstream stream)
{
  KVIKIO_EXPECT(dsts.size() == srcs.size() && dsts.size() == sizes.size(),
                "dsts, srcs and sizes must have the same length",
                std::invalid_argument);
  if (dsts.empty()) { return CUDA_SUCCESS; }

  auto& api = cudaAPI::instance();
#if CUDA_VERSION >= 12080
  if (api.MemcpyBatchAsync && !is_default_cuda_stream(stream)) {
    std::vector<CUdeviceptr> dst_ptrs(dsts.begin(), dsts.end());
    std::vector<CUdeviceptr> src_ptrs(srcs.begin(), srcs.end());
    bool attempted{};
    return run_memcpy_batch_async(api, dst_ptrs, src_ptrs, sizes, stream, attempted);
  }
#endif

  // Fall back to one conventional copy per entry when the batch API is unavailable, or on a
  // default stream sentinel (nullptr, CU_STREAM_LEGACY, CU_STREAM_PER_THREAD), which
  // cuMemcpyBatchAsync rejects with CUDA_ERROR_INVALID_VALUE.
  for (std::size_t i = 0; i < dsts.size(); ++i) {
    auto const result = api.MemcpyAsync(dsts[i], srcs[i], sizes[i], stream);
    if (result != CUDA_SUCCESS) { return result; }
  }
  return CUDA_SUCCESS;
}

CUresult cudaAPI::cuda_memcpy_batch_async_noexcept(std::span<void* const> dsts,
                                                   std::span<void const* const> srcs,
                                                   std::span<std::size_t const> sizes,
                                                   CUstream stream,
                                                   std::span<CUdeviceptr> dst_scratch,
                                                   std::span<CUdeviceptr> src_scratch) noexcept
{
  bool attempted{};
  return detail::submit_memcpy_batch(
    dsts, srcs, sizes, stream, dst_scratch, src_scratch, attempted);
}

CUresult detail::submit_memcpy_batch(std::span<void* const> dsts,
                                     std::span<void const* const> srcs,
                                     std::span<std::size_t const> sizes,
                                     CUstream stream,
                                     std::span<CUdeviceptr> dst_scratch,
                                     std::span<CUdeviceptr> src_scratch,
                                     bool& attempted,
                                     bool translate_registered_host_ptrs) noexcept
{
  attempted = false;
  if (dsts.size() != srcs.size() || dsts.size() != sizes.size()) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  if (dsts.empty()) { return CUDA_SUCCESS; }

  try {
    auto& api = cudaAPI::instance();
#if CUDA_VERSION >= 12080
    if (api.MemcpyBatchAsync && !is_default_cuda_stream(stream) &&
        dst_scratch.size() >= dsts.size() && src_scratch.size() >= srcs.size()) {
      auto const dst_ptrs = dst_scratch.first(dsts.size());
      auto const src_ptrs = src_scratch.first(srcs.size());
      if (!scratch_ranges_overlap(dst_ptrs, src_ptrs)) {
        for (std::size_t i = 0; i < dsts.size(); ++i) {
          dst_ptrs[i] = reinterpret_cast<CUdeviceptr>(dsts[i]);
          src_ptrs[i] = reinterpret_cast<CUdeviceptr>(srcs[i]);
        }
        return run_memcpy_batch_async(
          api, dst_ptrs, src_ptrs, sizes, stream, attempted, translate_registered_host_ptrs);
      }
    }
#else
    (void)dst_scratch;
    (void)src_scratch;
    (void)translate_registered_host_ptrs;
#endif

    attempted = true;
    for (std::size_t i = 0; i < dsts.size(); ++i) {
      auto const result = api.MemcpyAsync(reinterpret_cast<CUdeviceptr>(dsts[i]),
                                          reinterpret_cast<CUdeviceptr>(srcs[i]),
                                          sizes[i],
                                          stream);
      if (result != CUDA_SUCCESS) { return result; }
    }
    return CUDA_SUCCESS;
  } catch (...) {
    return CUDA_ERROR_UNKNOWN;
  }
}

}  // namespace kvikio
