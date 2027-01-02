/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/io_uring/worker_cuda_context.hpp"

#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"

namespace kvikio::experimental::detail {

namespace {

[[nodiscard]] kvikio::cudaAPI* try_cuda_api() noexcept
{
  try {
    if (kvikio::is_cuda_available()) { return &kvikio::cudaAPI::instance(); }
  } catch (...) {
  }
  return nullptr;
}

}  // namespace

WorkerCudaContextCache::WorkerCudaContextCache(int grouped_device_id, bool enable_cache)
  : _grouped_device_id{grouped_device_id >= 0 ? grouped_device_id : -1},
    _entries{!enable_cache ? std::size_t{0}
                           : (_grouped_device_id >= 0 ? std::size_t{1} : max_direct_cached_devices)}
{
}

WorkerCudaContextCache::PrimaryEntry* WorkerCudaContextCache::find_entry_mut(
  int target_device) noexcept
{
  if (target_device < 0 || _entries.empty()) { return nullptr; }
  if (_grouped_device_id >= 0) {
    return target_device == _grouped_device_id ? &_entries[0] : nullptr;
  }
  auto const idx = static_cast<std::size_t>(target_device);
  return idx < _entries.size() ? &_entries[idx] : nullptr;
}

WorkerCudaContextCache::PrimaryEntry const* WorkerCudaContextCache::find_entry(
  int target_device) const noexcept
{
  if (target_device < 0 || _entries.empty()) { return nullptr; }
  if (_grouped_device_id >= 0) {
    return target_device == _grouped_device_id ? &_entries[0] : nullptr;
  }
  auto const idx = static_cast<std::size_t>(target_device);
  return idx < _entries.size() ? &_entries[idx] : nullptr;
}

CUcontext WorkerCudaContextCache::find_cached(int target_device, CUdevice* out_dev) const noexcept
{
  auto const* entry = find_entry(target_device);
  if (entry == nullptr || entry->ctx == nullptr) { return nullptr; }
  if (out_dev != nullptr) { *out_dev = entry->device; }
  return entry->ctx;
}

std::size_t WorkerCudaContextCache::cached_count() const noexcept
{
  std::size_t count = 0;
  for (auto const& entry : _entries) {
    if (entry.ctx != nullptr) { ++count; }
  }
  return count;
}

void WorkerCudaContextCache::clear_cache_without_release() noexcept
{
  for (auto& entry : _entries) {
    entry = PrimaryEntry{};
  }
  reset_bound_tracking();
  _cuda_initialized = false;
}

WorkerCudaContextCache::PrimaryAcquireResult WorkerCudaContextCache::acquire_primary(
  int target_device) noexcept
{
  if (target_device < 0) { return {CUDA_ERROR_INVALID_DEVICE}; }
  auto* entry = find_entry_mut(target_device);
  if (entry != nullptr && entry->ctx != nullptr) {
    return {CUDA_SUCCESS, entry->ctx, entry->device, /*slot_owned=*/false, entry->needs_host_alias};
  }
  auto* const cuda = try_cuda_api();
  if (cuda == nullptr) { return {CUDA_ERROR_NO_DEVICE}; }

  if (!_cuda_initialized) {
    if (auto const rc = cuda->Init(0); rc != CUDA_SUCCESS) {
      if (is_driver_dead_cuda_error(rc)) { clear_cache_without_release(); }
      return {rc};
    }
    _cuda_initialized = true;
  }

  CUdevice dev{0};
  if (auto const rc = cuda->DeviceGet(&dev, target_device); rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(rc)) { clear_cache_without_release(); }
    return {rc};
  }

  CUcontext ctx{nullptr};
  if (auto const rc = cuda->DevicePrimaryCtxRetain(&ctx, dev); rc != CUDA_SUCCESS) {
    if (is_driver_dead_cuda_error(rc)) { clear_cache_without_release(); }
    return {rc};
  }

  int can_use_host_ptr = 0;
  if (cuda->DeviceGetAttribute(&can_use_host_ptr,
                               CU_DEVICE_ATTRIBUTE_CAN_USE_HOST_POINTER_FOR_REGISTERED_MEM,
                               dev) != CUDA_SUCCESS) {
    can_use_host_ptr = 0;
  }
  bool const needs_host_alias = (can_use_host_ptr == 0);

  if (entry != nullptr) {
    *entry = PrimaryEntry{target_device, dev, ctx, needs_host_alias};
    return {CUDA_SUCCESS, ctx, dev, /*slot_owned=*/false, needs_host_alias};
  }
  return {CUDA_SUCCESS, ctx, dev, /*slot_owned=*/true, needs_host_alias};
}

WorkerCudaContextCache::BindResult WorkerCudaContextCache::bind_context(
  CUcontext target_ctx, int device_id, bool verify_current) noexcept
{
  if (target_ctx == nullptr) { return {CUDA_ERROR_INVALID_CONTEXT, false}; }
  auto* const cuda = try_cuda_api();
  if (cuda == nullptr) { return {CUDA_ERROR_NO_DEVICE, false}; }

  if (_bound_ctx == target_ctx) {
    if (!_dirty_after_callback && !verify_current) {
      return {CUDA_SUCCESS, false, /*freshly_bound=*/false};
    }
    CUcontext cur{nullptr};
    auto const get_rc = cuda->CtxGetCurrent(&cur);
    if (get_rc == CUDA_SUCCESS && cur == target_ctx) {
      _dirty_after_callback = false;
      return {CUDA_SUCCESS, false, /*freshly_bound=*/true};
    }
    if (get_rc != CUDA_SUCCESS) {
      bool const dead = is_driver_dead_cuda_error(get_rc);
      if (dead) { clear_cache_without_release(); }
      _dirty_after_callback = !dead;
      return {get_rc, dead, false};
    }
  }

  auto const set_rc = cuda->CtxSetCurrent(target_ctx);
  _cuda_initialized = true;
  if (set_rc == CUDA_SUCCESS) {
    _bound_ctx            = target_ctx;
    _bound_device_id      = device_id;
    _dirty_after_callback = false;
    return {CUDA_SUCCESS, false, /*freshly_bound=*/true};
  }
  if (is_driver_dead_cuda_error(set_rc)) {
    clear_cache_without_release();
    return {set_rc, true, false};
  }

  reset_bound_tracking();
  _dirty_after_callback = true;
  return {set_rc, false, false};
}

WorkerCudaContextCache::BindPrimaryResult WorkerCudaContextCache::bind_primary(
  int target_device, bool verify_current) noexcept
{
  auto const acq = acquire_primary(target_device);
  if (acq.rc != CUDA_SUCCESS) { return {acq.rc, is_driver_dead_cuda_error(acq.rc)}; }
  auto const bind = bind_context(acq.ctx, target_device, verify_current);
  if (bind.rc != CUDA_SUCCESS) {
    if (acq.slot_owned && !bind.driver_dead) { release_slot_primary(acq.ctx, acq.device); }
    return {bind.rc, bind.driver_dead};
  }
  return {CUDA_SUCCESS, false, acq.ctx, acq.device, acq.slot_owned};
}

CUresult WorkerCudaContextCache::release_slot_primary(CUcontext ctx,
                                                      CUdevice dev,
                                                      bool may_be_bound) noexcept
{
  auto* const cuda = try_cuda_api();
  if (cuda == nullptr) {
    if (_bound_ctx == ctx) { reset_bound_tracking(); }
    return CUDA_ERROR_NO_DEVICE;
  }
  CUresult detach_rc = CUDA_SUCCESS;
  if (may_be_bound && (_bound_ctx == ctx || (_bound_ctx == nullptr && _dirty_after_callback))) {
    detach_rc = cuda->CtxSetCurrent(nullptr);
    if (is_driver_dead_cuda_error(detach_rc)) {
      clear_cache_without_release();
      return detach_rc;
    }
    reset_bound_tracking();
    _dirty_after_callback = (detach_rc != CUDA_SUCCESS);
  }
  auto const rel_rc = cuda->DevicePrimaryCtxRelease(dev);
  if (is_driver_dead_cuda_error(rel_rc)) { clear_cache_without_release(); }
  if (detach_rc == CUDA_SUCCESS ||
      (!is_fatal_report_cuda_error(detach_rc) && is_fatal_report_cuda_error(rel_rc))) {
    return rel_rc;
  }
  return detach_rc;
}

void WorkerCudaContextCache::release_all() noexcept
{
  bool any_cached = false;
  for (auto const& entry : _entries) {
    if (entry.ctx != nullptr) {
      any_cached = true;
      break;
    }
  }
  if (!any_cached && _bound_ctx == nullptr && !(_dirty_after_callback && _cuda_initialized)) {
    reset_bound_tracking();
    return;
  }

  if (auto* const cuda = try_cuda_api(); cuda != nullptr) {
    bool driver_dead = false;
    if (_bound_ctx != nullptr || (_dirty_after_callback && _cuda_initialized)) {
      auto const set_rc = cuda->CtxSetCurrent(nullptr);
      reset_bound_tracking();
      if (is_driver_dead_cuda_error(set_rc)) { driver_dead = true; }
    }
    if (!driver_dead) {
      for (auto& entry : _entries) {
        if (entry.ctx == nullptr) { continue; }
        auto const rel_rc = cuda->DevicePrimaryCtxRelease(entry.device);
        entry             = PrimaryEntry{};
        if (is_driver_dead_cuda_error(rel_rc)) { break; }
      }
    }
  }
  clear_cache_without_release();
}

// -------------------------------------------------------------------------------------------------
// WorkerEventPool

WorkerEventPool::WorkerEventPool(std::size_t num_buckets) : _buckets(num_buckets) {}

WorkerEventPool::Bucket* WorkerEventPool::bucket_for(int device_id, bool claim) noexcept
{
  if (device_id < 0 || _buckets.empty()) { return nullptr; }
  if (_buckets.size() == 1) {
    auto& b = _buckets[0];
    if (b.device_id == device_id) { return &b; }
    if (claim && b.device_id < 0) {
      b.device_id = device_id;
      return &b;
    }
    return nullptr;
  }
  auto const idx = static_cast<std::size_t>(device_id);
  if (idx >= _buckets.size()) { return nullptr; }
  auto& b = _buckets[idx];
  if (claim && b.device_id < 0) { b.device_id = device_id; }
  return b.device_id == device_id ? &b : nullptr;
}

CUresult WorkerEventPool::acquire(int device_id, CUevent& out) noexcept
{
  out = nullptr;
  if (auto* bucket = bucket_for(device_id, /*claim=*/true);
      bucket != nullptr && bucket->free_count > 0) {
    out = bucket->free_events[--bucket->free_count];
    return CUDA_SUCCESS;
  }
  auto* const cuda = try_cuda_api();
  if (cuda == nullptr) { return CUDA_ERROR_NO_DEVICE; }
  return cuda->EventCreate(&out, CU_EVENT_DISABLE_TIMING);
}

void WorkerEventPool::release(int device_id, CUevent ev) noexcept
{
  if (ev == nullptr) { return; }
  if (auto* bucket = bucket_for(device_id, /*claim=*/true);
      bucket != nullptr && bucket->free_count < max_events_per_bucket) {
    bucket->free_events[bucket->free_count++] = ev;
    return;
  }
  if (auto* const cuda = try_cuda_api(); cuda != nullptr) { (void)cuda->EventDestroy(ev); }
}

void WorkerEventPool::destroy_all(WorkerCudaContextCache& ctx_cache) noexcept
{
  bool any_events = false;
  for (auto const& bucket : _buckets) {
    if (bucket.free_count > 0) {
      any_events = true;
      break;
    }
  }
  if (!any_events) {
    for (auto& bucket : _buckets) {
      bucket.device_id = -1;
    }
    return;
  }

  auto* const cuda = try_cuda_api();
  bool driver_dead = (cuda == nullptr);

  for (auto& bucket : _buckets) {
    if (bucket.free_count == 0) {
      bucket.device_id = -1;
      continue;
    }
    if (!driver_dead && bucket.device_id >= 0) {
      CUcontext const ctx = ctx_cache.find_cached(bucket.device_id);
      if (ctx != nullptr) {
        auto const bind_res = ctx_cache.bind_context(ctx, bucket.device_id);
        if (bind_res.rc == CUDA_SUCCESS) {
          for (std::size_t i = 0; i < bucket.free_count; ++i) {
            auto const rc         = cuda->EventDestroy(bucket.free_events[i]);
            bucket.free_events[i] = nullptr;
            if (is_driver_dead_cuda_error(rc)) {
              driver_dead = true;
              break;
            }
            if (rc == CUDA_ERROR_INVALID_CONTEXT || rc == CUDA_ERROR_CONTEXT_IS_DESTROYED) {
              break;
            }
          }
        } else if (bind_res.driver_dead) {
          driver_dead = true;
        }
      }
    }
    for (std::size_t i = 0; i < bucket.free_count; ++i) {
      bucket.free_events[i] = nullptr;
    }
    bucket.free_count = 0;
    bucket.device_id  = -1;
  }
  if (driver_dead) { ctx_cache.clear_cache_without_release(); }
}

}  // namespace kvikio::experimental::detail
