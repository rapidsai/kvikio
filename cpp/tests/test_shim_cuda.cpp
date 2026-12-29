/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <cuda.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <kvikio/error.hpp>
#include <kvikio/shim/cuda.hpp>
#include <kvikio/utils.hpp>

#include "utils/cuda_fault_injection.hpp"
#include "utils/utils.hpp"

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

namespace {
constexpr std::size_t buffer_size = 4096;

// A page-aligned host buffer pinned with `cuMemHostRegister`. Unlike `cudaMallocHost` memory, its
// host and device addresses differ when CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM
// is 0 (e.g. on WSL2).
class RegisteredHostBuffer {
 public:
  RegisteredHostBuffer() : _ptr{static_cast<std::byte*>(std::aligned_alloc(4096, buffer_size))}
  {
    KVIKIO_EXPECT(_ptr != nullptr, "aligned_alloc failed", std::runtime_error);
    KVIKIO_CUDA_DRIVER_TRY(kvikio::cudaAPI::instance().MemHostRegister(_ptr, buffer_size, 0));
  }

  ~RegisteredHostBuffer()
  {
    kvikio::cudaAPI::instance().MemHostUnregister(_ptr);
    std::free(_ptr);
  }

  RegisteredHostBuffer(RegisteredHostBuffer const&)            = delete;
  RegisteredHostBuffer& operator=(RegisteredHostBuffer const&) = delete;

  [[nodiscard]] std::byte* data() const { return _ptr; }

 private:
  std::byte* _ptr;
};

}  // namespace

class CudaMemcpyBatchAsyncTest : public testing::Test {
 protected:
  void SetUp() override
  {
    KVIKIO_CHECK_CUDA(cudaSetDevice(0));
    KVIKIO_CUDA_DRIVER_TRY(
      kvikio::cudaAPI::instance().StreamCreate(&_stream, CU_STREAM_NON_BLOCKING));
    KVIKIO_CHECK_CUDA(cudaMallocHost(&_host, buffer_size));
    _device = kvikio::test::DevBuffer<std::byte>{buffer_size};

    auto* host_bytes = static_cast<std::byte*>(_host);
    for (std::size_t i = 0; i < buffer_size; ++i) {
      host_bytes[i] = static_cast<std::byte>(i % 251);
    }
  }

  void TearDown() override
  {
    KVIKIO_CHECK_CUDA(cudaFreeHost(_host));
    KVIKIO_CUDA_DRIVER_TRY(kvikio::cudaAPI::instance().StreamDestroy(_stream));
  }

  [[nodiscard]] CUdeviceptr host_at(std::size_t offset) const
  {
    return kvikio::convert_void2deviceptr(static_cast<std::byte*>(_host) + offset);
  }

  [[nodiscard]] CUdeviceptr device_at(std::size_t offset) const
  {
    return kvikio::convert_void2deviceptr(static_cast<std::byte*>(_device.ptr) + offset);
  }

  [[nodiscard]] std::vector<std::byte> device_slice(std::size_t offset, std::size_t size) const
  {
    auto const all = _device.to_vector();
    return {all.begin() + offset, all.begin() + offset + size};
  }

  [[nodiscard]] std::vector<std::byte> host_slice(std::size_t offset, std::size_t size) const
  {
    auto const* host_bytes = static_cast<std::byte const*>(_host);
    return {host_bytes + offset, host_bytes + offset + size};
  }

  void sync() const
  {
    KVIKIO_CUDA_DRIVER_TRY(kvikio::cudaAPI::instance().StreamSynchronize(_stream));
  }

  CUstream _stream{};
  void* _host{nullptr};
  kvikio::test::DevBuffer<std::byte> _device{};
};

TEST_F(CudaMemcpyBatchAsyncTest, single_entry)
{
  std::vector<CUdeviceptr> const dsts{device_at(0)};
  std::vector<CUdeviceptr> const srcs{host_at(0)};
  std::vector<std::size_t> const sizes{buffer_size};

  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async(dsts, srcs, sizes, _stream), CUDA_SUCCESS);
  sync();

  EXPECT_EQ(device_slice(0, buffer_size), host_slice(0, buffer_size));
}

TEST_F(CudaMemcpyBatchAsyncTest, copy_disjoint_ranges)
{
  struct Piece {
    std::size_t src_offset;
    std::size_t dst_offset;
    std::size_t size;
  };
  std::vector<Piece> const pieces{{0, 0, 100}, {600, 512, 250}, {2000, 1024, 64}};

  std::vector<CUdeviceptr> dsts;
  std::vector<CUdeviceptr> srcs;
  std::vector<std::size_t> sizes;
  for (auto const& piece : pieces) {
    dsts.push_back(device_at(piece.dst_offset));
    srcs.push_back(host_at(piece.src_offset));
    sizes.push_back(piece.size);
  }

  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async(dsts, srcs, sizes, _stream), CUDA_SUCCESS);
  sync();

  for (auto const& piece : pieces) {
    EXPECT_EQ(device_slice(piece.dst_offset, piece.size), host_slice(piece.src_offset, piece.size));
  }
}

TEST_F(CudaMemcpyBatchAsyncTest, default_stream_fallback)
{
  std::vector<CUdeviceptr> const dsts{device_at(0), device_at(1024)};
  std::vector<CUdeviceptr> const srcs{host_at(64), host_at(2048)};
  std::vector<std::size_t> const sizes{256, 128};

  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async(dsts, srcs, sizes, nullptr), CUDA_SUCCESS);
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());

  EXPECT_EQ(device_slice(0, 256), host_slice(64, 256));
  EXPECT_EQ(device_slice(1024, 128), host_slice(2048, 128));
}

TEST_F(CudaMemcpyBatchAsyncTest, empty_batch)
{
  EXPECT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async({}, {}, {}, _stream), CUDA_SUCCESS);
}

TEST_F(CudaMemcpyBatchAsyncTest, mismatched_lengths_throw)
{
  std::vector<CUdeviceptr> const dsts{device_at(0), device_at(1024)};
  std::vector<CUdeviceptr> const srcs{host_at(0)};
  std::vector<std::size_t> const sizes{128, 128};

  EXPECT_THAT(
    [&] { std::ignore = kvikio::cudaAPI::cuda_memcpy_batch_async(dsts, srcs, sizes, _stream); },
    ThrowsMessage<std::invalid_argument>(HasSubstr("same length")));
}

TEST_F(CudaMemcpyBatchAsyncTest, single_copy_wrapper)
{
  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_async(device_at(512), host_at(128), 320, _stream),
            CUDA_SUCCESS);
  sync();

  EXPECT_EQ(device_slice(512, 320), host_slice(128, 320));
}

TEST_F(CudaMemcpyBatchAsyncTest, device_to_registered_host)
{
  KVIKIO_CHECK_CUDA(cudaMemcpy(_device.ptr, _host, buffer_size, cudaMemcpyDefault));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
  RegisteredHostBuffer registered;

  ASSERT_EQ(
    kvikio::cudaAPI::cuda_memcpy_async(
      kvikio::convert_void2deviceptr(registered.data()), device_at(0), buffer_size, _stream),
    CUDA_SUCCESS);
  sync();

  EXPECT_EQ(std::memcmp(registered.data(), _host, buffer_size), 0);
}

TEST_F(CudaMemcpyBatchAsyncTest, registered_host_to_device)
{
  RegisteredHostBuffer registered;
  std::memcpy(registered.data(), _host, buffer_size);
  KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());

  ASSERT_EQ(
    kvikio::cudaAPI::cuda_memcpy_async(
      device_at(0), kvikio::convert_void2deviceptr(registered.data()), buffer_size, _stream),
    CUDA_SUCCESS);
  sync();

  EXPECT_EQ(device_slice(0, buffer_size), host_slice(0, buffer_size));
}

TEST_F(CudaMemcpyBatchAsyncTest, new_driver_symbols_are_loaded)
{
  auto const& api = kvikio::cudaAPI::instance();
  EXPECT_NE(api.Init, nullptr);
  EXPECT_NE(api.StreamQuery, nullptr);
  EXPECT_NE(api.MemHostGetFlags, nullptr);
  EXPECT_NE(api.CtxSetCurrent, nullptr);
  EXPECT_NE(api.StreamGetCtx, nullptr);
  EXPECT_NE(api.StreamIsCapturing, nullptr);

  EXPECT_TRUE(kvikio::is_default_cuda_stream(nullptr));
  EXPECT_TRUE(kvikio::is_default_cuda_stream(CU_STREAM_LEGACY));
  EXPECT_TRUE(kvikio::is_default_cuda_stream(CU_STREAM_PER_THREAD));
  EXPECT_FALSE(kvikio::is_default_cuda_stream(_stream));
}

TEST_F(CudaMemcpyBatchAsyncTest, noexcept_named_stream_single_multi_and_registered_host)
{
  std::array<CUdeviceptr, 4> dst_scratch{};
  std::array<CUdeviceptr, 4> src_scratch{};

  static_assert(noexcept(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
    {}, {}, {}, _stream, dst_scratch, src_scratch)));

  // Empty and mismatched inputs.
  EXPECT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              {}, {}, {}, _stream, dst_scratch, src_scratch),
            CUDA_SUCCESS);
  void* const one_dst[1]       = {_device.ptr};
  void const* const one_src[1] = {_host};
  std::size_t const two_sz[2]  = {64, 64};
  EXPECT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              one_dst, one_src, two_sz, _stream, dst_scratch, src_scratch),
            CUDA_ERROR_INVALID_VALUE);

#if CUDA_VERSION >= 12080
  kvikio::test::ScopedMemcpyBatchAsyncFault counter;
#endif

  // Single entry on named stream.
  std::size_t const full_sz[1] = {buffer_size};
  KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              one_dst, one_src, full_sz, _stream, dst_scratch, src_scratch),
            CUDA_SUCCESS);
  sync();
  EXPECT_EQ(device_slice(0, buffer_size), host_slice(0, buffer_size));
#if CUDA_VERSION >= 12080
  if (counter.has_batch_api()) { EXPECT_EQ(counter.script.total_calls.load(), 1U); }
  counter.script.reset_counters();
#endif

  // Multi-entry on named stream.
  auto* const dev_bytes        = static_cast<std::byte*>(_device.ptr);
  auto const* const host_bytes = static_cast<std::byte const*>(_host);
  KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
  std::array<void*, 3> const multi_dsts{dev_bytes + 0, dev_bytes + 512, dev_bytes + 1024};
  std::array<void const*, 3> const multi_srcs{host_bytes + 0, host_bytes + 600, host_bytes + 2000};
  std::array<std::size_t, 3> const multi_sizes{100, 250, 64};
  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              multi_dsts, multi_srcs, multi_sizes, _stream, dst_scratch, src_scratch),
            CUDA_SUCCESS);
  sync();
  EXPECT_EQ(device_slice(0, 100), host_slice(0, 100));
  EXPECT_EQ(device_slice(512, 250), host_slice(600, 250));
  EXPECT_EQ(device_slice(1024, 64), host_slice(2000, 64));
#if CUDA_VERSION >= 12080
  if (counter.has_batch_api()) { EXPECT_EQ(counter.script.total_calls.load(), 1U); }
  counter.script.reset_counters();
#endif

  // Insufficient scratch falls back cleanly to MemcpyAsync without using MemcpyBatchAsync.
  KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              multi_dsts, multi_srcs, multi_sizes, _stream, {}, {}),
            CUDA_SUCCESS);
  sync();
  EXPECT_EQ(device_slice(0, 100), host_slice(0, 100));
  EXPECT_EQ(device_slice(512, 250), host_slice(600, 250));
  EXPECT_EQ(device_slice(1024, 64), host_slice(2000, 64));
#if CUDA_VERSION >= 12080
  EXPECT_EQ(counter.script.total_calls.load(), 0U);
#endif

  // Registered host memory through scratch path.
  RegisteredHostBuffer registered;
  std::memcpy(registered.data(), _host, buffer_size);
  KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
  void const* const reg_src[1] = {registered.data()};
#if CUDA_VERSION >= 12080
  if (counter.has_batch_api()) {
    kvikio::test::ScopedCudaFault<&kvikio::cudaAPI::PointerGetAttribute> attr_fault;
    // The first lookup is the device destination, the second the registered host source.
    attr_fault.script.set_error(CUDA_ERROR_INVALID_CONTEXT, 1, 2);
    EXPECT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
                one_dst, reg_src, full_sz, _stream, dst_scratch, src_scratch),
              CUDA_ERROR_INVALID_CONTEXT);
    EXPECT_EQ(counter.script.total_calls.load(), 0U);
  }
#endif
  ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              one_dst, reg_src, full_sz, _stream, dst_scratch, src_scratch),
            CUDA_SUCCESS);
  sync();
  EXPECT_EQ(device_slice(0, buffer_size), host_slice(0, buffer_size));

#if CUDA_VERSION >= 12080
  // Simulate an older driver with no batch symbol, despite ample scratch and a named stream.
  // The RAII counter restores the original entry point on exit.
  kvikio::cudaAPI::instance().MemcpyBatchAsync.reset();
  kvikio::test::ScopedCudaFault<&kvikio::cudaAPI::MemcpyAsync> copy;
  copy.script.set_error(CUDA_ERROR_INVALID_VALUE, 1, 2);
  KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
  KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
  EXPECT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
              multi_dsts, multi_srcs, multi_sizes, _stream, dst_scratch, src_scratch),
            CUDA_ERROR_INVALID_VALUE);
  sync();
  EXPECT_EQ(copy.script.total_calls.load(), 2U);
  EXPECT_EQ(device_slice(0, 100), host_slice(0, 100));
  EXPECT_EQ(device_slice(1024, 64), std::vector<std::byte>(64));
#endif
}

TEST_F(CudaMemcpyBatchAsyncTest, default_streams_bypass_memcpy_batch_async)
{
  auto* const dev_bytes        = static_cast<std::byte*>(_device.ptr);
  auto const* const host_bytes = static_cast<std::byte const*>(_host);
  std::array<void*, 2> const dsts{dev_bytes + 0, dev_bytes + 1024};
  std::array<void const*, 2> const srcs{host_bytes + 64, host_bytes + 2048};
  std::array<CUdeviceptr, 2> const dev_dsts{device_at(0), device_at(1024)};
  std::array<CUdeviceptr, 2> const dev_srcs{host_at(64), host_at(2048)};
  std::array<std::size_t, 2> const sizes{256, 128};
  std::array<CUdeviceptr, 2> dst_scratch{};
  std::array<CUdeviceptr, 2> src_scratch{};

#if CUDA_VERSION >= 12080
  kvikio::test::ScopedMemcpyBatchAsyncFault counter;
#endif

  for (CUstream const default_stream :
       {static_cast<CUstream>(nullptr), CU_STREAM_LEGACY, CU_STREAM_PER_THREAD}) {
    KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
    KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
    ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async(dev_dsts, dev_srcs, sizes, default_stream),
              CUDA_SUCCESS);
    KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
    EXPECT_EQ(device_slice(0, 256), host_slice(64, 256));
    EXPECT_EQ(device_slice(1024, 128), host_slice(2048, 128));

    KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
    KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
    ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
                dsts, srcs, sizes, default_stream, dst_scratch, src_scratch),
              CUDA_SUCCESS);
    KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
    EXPECT_EQ(device_slice(0, 256), host_slice(64, 256));
    EXPECT_EQ(device_slice(1024, 128), host_slice(2048, 128));
  }

#if CUDA_VERSION >= 12080
  EXPECT_EQ(counter.script.total_calls.load(), 0U);
#endif
}

TEST_F(CudaMemcpyBatchAsyncTest, noexcept_overlapping_scratch_falls_back_safely)
{
  auto* const dev_bytes        = static_cast<std::byte*>(_device.ptr);
  auto const* const host_bytes = static_cast<std::byte const*>(_host);

  std::array<void*, 2> const dsts{dev_bytes + 0, dev_bytes + 1024};
  std::array<void const*, 2> const srcs{host_bytes + 64, host_bytes + 2048};
  std::array<std::size_t, 2> const sizes{256, 128};
  auto const expected_0 = host_slice(64, 256);
  auto const expected_1 = host_slice(2048, 128);

#if CUDA_VERSION >= 12080
  kvikio::test::ScopedMemcpyBatchAsyncFault counter;
#endif

  struct Case {
    char const* name;
    std::size_t count;
    std::size_t dst_off;
    std::size_t dst_len;
    std::size_t src_off;
    std::size_t src_len;
    bool expect_batch;
  };
  constexpr std::array<Case, 7> cases{{
    {"exact_overlap_n1", 1, 0, 1, 0, 1, false},
    {"exact_overlap_n2", 2, 0, 2, 0, 2, false},
    {"dst_before_src_overlap_by_1", 2, 0, 2, 1, 2, false},
    {"src_before_dst_overlap_by_1", 2, 1, 2, 0, 2, false},
    {"adjacent_dst_before_src", 2, 0, 2, 2, 2, true},
    {"adjacent_src_before_dst", 2, 2, 2, 0, 2, true},
    {"unused_tail_overlap_only", 2, 0, 4, 2, 4, true},
  }};

  std::array<CUdeviceptr, 6> backing{};
  for (auto const& c : cases) {
    SCOPED_TRACE(c.name);
    KVIKIO_CHECK_CUDA(cudaMemset(_device.ptr, 0, buffer_size));
    KVIKIO_CHECK_CUDA(cudaDeviceSynchronize());
#if CUDA_VERSION >= 12080
    counter.script.reset_counters();
#endif

    auto const dst_span = std::span<void* const>{dsts}.first(c.count);
    auto const src_span = std::span<void const* const>{srcs}.first(c.count);
    auto const sz_span  = std::span<std::size_t const>{sizes}.first(c.count);
    auto const dst_scr  = std::span<CUdeviceptr>{backing}.subspan(c.dst_off, c.dst_len);
    auto const src_scr  = std::span<CUdeviceptr>{backing}.subspan(c.src_off, c.src_len);

    ASSERT_EQ(kvikio::cudaAPI::cuda_memcpy_batch_async_noexcept(
                dst_span, src_span, sz_span, _stream, dst_scr, src_scr),
              CUDA_SUCCESS);
    sync();

    EXPECT_EQ(device_slice(0, 256), expected_0);
    EXPECT_EQ(host_slice(64, 256), expected_0);
    if (c.count == 2) {
      EXPECT_EQ(device_slice(1024, 128), expected_1);
      EXPECT_EQ(host_slice(2048, 128), expected_1);
    }
#if CUDA_VERSION >= 12080
    if (c.expect_batch && counter.has_batch_api()) {
      EXPECT_EQ(counter.script.total_calls.load(), 1U);
    } else {
      EXPECT_EQ(counter.script.total_calls.load(), 0U);
    }
#endif
  }
}
