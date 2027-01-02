/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// GPU-only test utilities. NEVER include this header in NO_GPU CPU test suites.

#include <dlfcn.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>
#include <kvikio/shim/utils.hpp>

#include "io_test_utils.hpp"

namespace kvikio::test {

/// Returns the number of available CUDA GPUs, or 0 if no CUDA driver/device is available.
[[nodiscard]] inline int cuda_gpu_count() noexcept
{
  if (!kvikio::is_cuda_available()) { return 0; }
  try {
    auto& cuda = kvikio::cudaAPI::instance();
    if (cuda.Init == nullptr || cuda.Init(0) != CUDA_SUCCESS) { return 0; }
    int count = 0;
    return (cuda.DeviceGetCount(&count) == CUDA_SUCCESS && count > 0) ? count : 0;
  } catch (...) {
    return 0;
  }
}

[[nodiscard]] inline bool has_cuda_gpu() noexcept { return cuda_gpu_count() > 0; }

template <class Pred>
[[nodiscard]] inline bool wait_until(Pred&& pred,
                                     std::chrono::milliseconds timeout = std::chrono::seconds{5})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return true;
}

/// Retains and pushes a device's primary CUDA context onto the calling thread; pops & releases on
/// scope exit.
struct ScopedPrimaryContext {
  CUdevice device{0};
  CUcontext ctx{nullptr};
  bool active{false};

  explicit ScopedPrimaryContext(int device_id = 0)
  {
    auto& cuda = kvikio::cudaAPI::instance();
    if (cuda.Init(0) != CUDA_SUCCESS || cuda.DeviceGet(&device, device_id) != CUDA_SUCCESS) {
      return;
    }
    if (cuda.DevicePrimaryCtxRetain(&ctx, device) != CUDA_SUCCESS) {
      ctx = nullptr;
      return;
    }
    if (cuda.CtxPushCurrent(ctx) != CUDA_SUCCESS) {
      (void)cuda.DevicePrimaryCtxRelease(device);
      ctx = nullptr;
      return;
    }
    active = true;
  }

  ~ScopedPrimaryContext() noexcept
  {
    if (!active) { return; }
    auto& cuda = kvikio::cudaAPI::instance();
    CUcontext popped{nullptr};
    (void)cuda.CtxPopCurrent(&popped);
    (void)cuda.DevicePrimaryCtxRelease(device);
  }

  ScopedPrimaryContext(ScopedPrimaryContext const&)            = delete;
  ScopedPrimaryContext& operator=(ScopedPrimaryContext const&) = delete;
};

/// Creates and pushes a dedicated non-primary CUDA context on @p device_id; pops and destroys on
/// scope exit.
struct ScopedNonPrimaryContext {
  CUdevice device{0};
  CUcontext ctx{nullptr};
  bool active{false};

  explicit ScopedNonPrimaryContext(int device_id = 0)
  {
    auto& cuda = kvikio::cudaAPI::instance();
    if (auto const rc = cuda.Init(0); rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuInit failed in ScopedNonPrimaryContext");
    }
    if (auto const rc = cuda.DeviceGet(&device, device_id); rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuDeviceGet failed in ScopedNonPrimaryContext");
    }
#if CUDA_VERSION >= 13000
    auto const rc = cuda.CtxCreate(&ctx, nullptr, 0, device);
#else
    auto const rc = cuda.CtxCreate(&ctx, 0, device);
#endif
    if (rc != CUDA_SUCCESS) {
      ctx = nullptr;
      throw kvikio::experimental::CudaError(rc, "cuCtxCreate failed in ScopedNonPrimaryContext");
    }
    active = true;
  }

  ~ScopedNonPrimaryContext() noexcept
  {
    if (!active) { return; }
    auto& cuda = kvikio::cudaAPI::instance();
    CUcontext popped{nullptr};
    (void)cuda.CtxPopCurrent(&popped);
    (void)cuda.CtxDestroy(ctx);
  }

  ScopedNonPrimaryContext(ScopedNonPrimaryContext const&)            = delete;
  ScopedNonPrimaryContext& operator=(ScopedNonPrimaryContext const&) = delete;
};

/// RAII non-blocking CUDA stream created via the KvikIO driver shim.
struct ScopedStream {
  CUstream stream{nullptr};

  ScopedStream()
  {
    if (auto const rc = kvikio::cudaAPI::instance().StreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuStreamCreate failed in test");
    }
  }

  ~ScopedStream() noexcept
  {
    if (stream != nullptr) { (void)kvikio::cudaAPI::instance().StreamDestroy(stream); }
  }

  ScopedStream(ScopedStream const&)            = delete;
  ScopedStream& operator=(ScopedStream const&) = delete;
};

/// Dynamically resolved CUDA Driver API helpers not in `cudaAPI` (keeps tests free of direct
/// `libcuda` / `libcudart` link dependencies).
struct DynamicCudaFns {
  decltype(cuMemAlloc)* mem_alloc{nullptr};
  decltype(cuMemFree)* mem_free{nullptr};
  decltype(cuMemsetD8Async)* memset_d8_async{nullptr};
  decltype(cuStreamBeginCapture)* begin_capture{nullptr};
  decltype(cuStreamEndCapture)* end_capture{nullptr};
  decltype(cuGraphDestroy)* graph_destroy{nullptr};

  static DynamicCudaFns const& instance()
  {
    static DynamicCudaFns const fns = [] {
      void* const lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE);
      if (lib == nullptr) { throw std::runtime_error("failed to dlopen libcuda.so.1"); }
      auto load = [lib]<class Fn>(Fn& out, char const* name) {
        out = reinterpret_cast<Fn>(::dlsym(lib, name));
        if (out == nullptr) { throw std::runtime_error(std::string{"missing symbol: "} + name); }
      };
      DynamicCudaFns out;
      load(out.mem_alloc, KVIKIO_STRINGIFY(cuMemAlloc));
      load(out.mem_free, KVIKIO_STRINGIFY(cuMemFree));
      load(out.memset_d8_async, KVIKIO_STRINGIFY(cuMemsetD8Async));
      load(out.begin_capture, KVIKIO_STRINGIFY(cuStreamBeginCapture));
      load(out.end_capture, KVIKIO_STRINGIFY(cuStreamEndCapture));
      load(out.graph_destroy, KVIKIO_STRINGIFY(cuGraphDestroy));
      return out;
    }();
    return fns;
  }
};

struct ScopedDeviceBuffer {
  CUdeviceptr ptr{0};

  explicit ScopedDeviceBuffer(std::size_t bytes)
  {
    if (auto const rc = DynamicCudaFns::instance().mem_alloc(&ptr, bytes == 0 ? 1 : bytes);
        rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuMemAlloc failed in test");
    }
  }

  ~ScopedDeviceBuffer() noexcept
  {
    if (ptr != 0) { (void)DynamicCudaFns::instance().mem_free(ptr); }
  }

  ScopedDeviceBuffer(ScopedDeviceBuffer const&)            = delete;
  ScopedDeviceBuffer& operator=(ScopedDeviceBuffer const&) = delete;

  [[nodiscard]] void* data() const noexcept { return reinterpret_cast<void*>(ptr); }
};

/// CUDA page-locked host buffer (portable by default).
class ScopedPinnedBuffer {
 public:
  explicit ScopedPinnedBuffer(std::size_t bytes,
                              std::uint8_t fill  = 0xEE,
                              unsigned int flags = CU_MEMHOSTALLOC_PORTABLE)
    : _size{bytes}
  {
    void* ptr{nullptr};
    if (auto const rc =
          kvikio::cudaAPI::instance().MemHostAlloc(&ptr, bytes == 0 ? 1 : bytes, flags);
        rc != CUDA_SUCCESS) {
      throw kvikio::experimental::CudaError(rc, "cuMemHostAlloc failed in test");
    }
    _data = static_cast<std::uint8_t*>(ptr);
    std::fill_n(_data, bytes == 0 ? 1 : bytes, fill);
  }

  ~ScopedPinnedBuffer() noexcept
  {
    if (_data != nullptr) { (void)kvikio::cudaAPI::instance().MemFreeHost(_data); }
  }

  ScopedPinnedBuffer(ScopedPinnedBuffer const&)            = delete;
  ScopedPinnedBuffer& operator=(ScopedPinnedBuffer const&) = delete;

  [[nodiscard]] std::uint8_t* data() const noexcept { return _data; }
  [[nodiscard]] std::size_t size() const noexcept { return _size; }
  [[nodiscard]] bool all(std::uint8_t value) const noexcept
  {
    return std::all_of(_data, _data + _size, [value](std::uint8_t b) { return b == value; });
  }

 private:
  std::size_t _size{0};
  std::uint8_t* _data{nullptr};
};

/// Portable pinned slab split into 4 KiB-aligned external staging blocks.
struct ExternalStagingSlab {
  std::shared_ptr<ScopedPinnedBuffer> owner;
  std::vector<void*> blocks;
  std::size_t block_bytes{0};

  ExternalStagingSlab(std::size_t num_blocks, std::size_t blk_bytes)
    : owner{std::make_shared<ScopedPinnedBuffer>(num_blocks * blk_bytes, 0x00)},
      block_bytes{blk_bytes}
  {
    blocks.reserve(num_blocks);
    for (std::size_t i = 0; i < num_blocks; ++i) {
      blocks.push_back(owner->data() + i * blk_bytes);
    }
  }

  [[nodiscard]] kvikio::experimental::HostStagingOptions options() const
  {
    kvikio::experimental::HostStagingOptions opts;
    opts.block_bytes  = block_bytes;
    opts.blocks       = blocks;
    opts.blocks_owner = owner;
    return opts;
  }
};

/// Deterministic stream gate built on `cuLaunchHostFunc`.
class StreamGate {
 public:
  StreamGate()                             = default;
  StreamGate(StreamGate const&)            = delete;
  StreamGate& operator=(StreamGate const&) = delete;

  void enqueue_on(CUstream stream)
  {
    {
      std::lock_guard lock(_mutex);
      assert(!_armed && "StreamGate cannot be armed twice");
      _armed = true;
    }
    if (auto const rc = kvikio::cudaAPI::instance().LaunchHostFunc(stream, &host_callback, this);
        rc != CUDA_SUCCESS) {
      {
        std::lock_guard lock(_mutex);
        _armed = false;
      }
      _cv.notify_all();
      throw kvikio::experimental::CudaError(rc, "cuLaunchHostFunc failed in StreamGate");
    }
  }

  [[nodiscard]] bool wait_entered(std::chrono::milliseconds timeout = std::chrono::seconds{5})
  {
    std::unique_lock lock(_mutex);
    return _cv.wait_for(lock, timeout, [this] { return _entered; });
  }

  void release()
  {
    {
      std::lock_guard lock(_mutex);
      _released = true;
    }
    _cv.notify_all();
  }

  ~StreamGate()
  {
    std::unique_lock lock(_mutex);
    _released = true;
    _cv.notify_all();
    _cv.wait(lock, [this] { return !_armed || _exited; });
  }

 private:
  static void CUDAAPI host_callback(void* user_data)
  {
    auto* self = static_cast<StreamGate*>(user_data);
    std::unique_lock lock(self->_mutex);
    self->_entered = true;
    self->_cv.notify_all();
    self->_cv.wait(lock, [self] { return self->_released; });
    self->_exited = true;
    self->_cv.notify_all();
  }

  std::mutex _mutex;
  std::condition_variable _cv;
  bool _armed{false};
  bool _entered{false};
  bool _released{false};
  bool _exited{false};
};

class ScopedStreamCapture {
 public:
  ScopedStreamCapture()                                      = default;
  ScopedStreamCapture(ScopedStreamCapture const&)            = delete;
  ScopedStreamCapture& operator=(ScopedStreamCapture const&) = delete;

  ~ScopedStreamCapture() noexcept
  {
    if (_active) { (void)end(); }
  }

  [[nodiscard]] CUresult begin(CUstream stream,
                               CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_RELAXED)
  {
    auto const rc = DynamicCudaFns::instance().begin_capture(stream, mode);
    if (rc == CUDA_SUCCESS) {
      _stream = stream;
      _active = true;
    }
    return rc;
  }

  [[nodiscard]] CUresult end() noexcept
  {
    if (!_active) { return CUDA_SUCCESS; }
    _active = false;
    try {
      CUgraph graph{nullptr};
      auto const rc = DynamicCudaFns::instance().end_capture(_stream, &graph);
      if (graph != nullptr) { (void)DynamicCudaFns::instance().graph_destroy(graph); }
      return rc;
    } catch (...) {
      return CUDA_ERROR_UNKNOWN;
    }
  }

 private:
  CUstream _stream{nullptr};
  bool _active{false};
};

inline void fill_device_async(void* dst, std::size_t bytes, std::uint8_t value, CUstream stream)
{
  if (bytes == 0) { return; }
  if (auto const rc = DynamicCudaFns::instance().memset_d8_async(
        reinterpret_cast<CUdeviceptr>(dst), value, bytes, stream);
      rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuMemsetD8Async failed in test");
  }
}

inline void fill_device_sync(void* dst, std::size_t bytes, std::uint8_t value)
{
  ScopedStream s;
  fill_device_async(dst, bytes, value, s.stream);
  if (auto const rc = kvikio::cudaAPI::instance().StreamSynchronize(s.stream); rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuStreamSynchronize failed in fill_device_sync");
  }
}

[[nodiscard]] inline std::vector<std::uint8_t> copy_device_to_host(void const* src,
                                                                   std::size_t bytes,
                                                                   CUstream stream = nullptr)
{
  std::vector<std::uint8_t> out(bytes, 0xCC);
  if (bytes == 0) { return out; }
  ScopedPinnedBuffer pinned{bytes, 0xCC};
  auto& cuda = kvikio::cudaAPI::instance();
  if (auto const rc =
        cuda.MemcpyDtoHAsync(pinned.data(), reinterpret_cast<CUdeviceptr>(src), bytes, stream);
      rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuMemcpyDtoHAsync failed in test");
  }
  if (auto const rc = cuda.StreamSynchronize(stream); rc != CUDA_SUCCESS) {
    throw kvikio::experimental::CudaError(rc, "cuStreamSynchronize failed in test");
  }
  std::copy_n(pinned.data(), bytes, out.data());
  return out;
}

/// Copy device bytes on a fresh non-blocking stream without syncing the caller's H2D stream.
[[nodiscard]] inline std::vector<std::uint8_t> copy_device_elsewhere(void const* src,
                                                                     std::size_t bytes)
{
  ScopedStream verify_stream;
  return copy_device_to_host(src, bytes, verify_stream.stream);
}

[[nodiscard]] inline std::optional<CUresult> extract_cuda_error(std::exception_ptr e) noexcept
{
  if (e == nullptr) { return std::nullopt; }
  try {
    std::rethrow_exception(e);
  } catch (kvikio::experimental::CudaError const& ce) {
    return ce.code();
  } catch (...) {
    return std::nullopt;
  }
}

}  // namespace kvikio::test
