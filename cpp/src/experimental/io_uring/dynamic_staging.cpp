/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_context.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/io_uring/dynamic_staging.hpp"

namespace kvikio::experimental::detail {

static_assert(std::atomic<DynamicFreeNode*>::is_always_lock_free,
              "Dynamic staging requires lock-free atomic pointer operations");
static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
              "Dynamic staging requires lock-free 64-bit atomic operations");

namespace {

std::atomic<void (*)(std::size_t, std::size_t, bool) noexcept> g_after_steal_detach{nullptr};
std::atomic<void (*)(std::size_t, std::uint64_t) noexcept> g_on_reclaim_pause{nullptr};
std::atomic<void (*)(std::size_t, std::size_t) noexcept> g_on_reclaim_complete{nullptr};

class ScopedTemporaryInitCudaContext {
 public:
  ScopedTemporaryInitCudaContext(kvikio::cudaAPI& cuda, int device_id) : _cuda{cuda}
  {
    if (auto const rc = _cuda.Init(0); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuInit failed while validating dynamic host staging");
    }
    if (auto const rc = _cuda.CtxGetCurrent(&_previous); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuCtxGetCurrent failed while validating dynamic host staging");
    }
    if (_previous != nullptr) { return; }

    int count = 0;
    if (auto const rc = _cuda.DeviceGetCount(&count); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDeviceGetCount failed while validating dynamic host staging");
    }
    int const ordinal = device_id >= 0 ? device_id : 0;
    if (count <= 0 || ordinal >= count) {
      throw CudaError(CUDA_ERROR_INVALID_DEVICE,
                      "no CUDA device available to validate dynamic host staging");
    }
    if (auto const rc = _cuda.DeviceGet(&_device, ordinal); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDeviceGet failed while validating dynamic host staging");
    }
    if (auto const rc = _cuda.DevicePrimaryCtxRetain(&_retained, _device); rc != CUDA_SUCCESS) {
      throw CudaError(rc, "cuDevicePrimaryCtxRetain failed while validating dynamic host staging");
    }
    if (auto const rc = _cuda.CtxPushCurrent(_retained); rc != CUDA_SUCCESS) {
      (void)_cuda.DevicePrimaryCtxRelease(_device);
      _retained = nullptr;
      throw CudaError(rc, "cuCtxPushCurrent failed while validating dynamic host staging");
    }
    _pushed = true;
  }

  void restore()
  {
    if (!_pushed) { return; }
    CUcontext popped{nullptr};
    auto const pop_rc = _cuda.CtxPopCurrent(&popped);
    auto const rel_rc = _cuda.DevicePrimaryCtxRelease(_device);
    _pushed           = false;
    _retained         = nullptr;
    if (pop_rc != CUDA_SUCCESS) {
      throw CudaError(pop_rc, "cuCtxPopCurrent failed after validating dynamic host staging");
    }
    if (rel_rc != CUDA_SUCCESS) {
      throw CudaError(rel_rc,
                      "cuDevicePrimaryCtxRelease failed after validating dynamic host staging");
    }
  }

  ~ScopedTemporaryInitCudaContext() noexcept
  {
    if (!_pushed) { return; }
    CUcontext popped{nullptr};
    (void)_cuda.CtxPopCurrent(&popped);
    (void)_cuda.DevicePrimaryCtxRelease(_device);
    _pushed   = false;
    _retained = nullptr;
  }

 private:
  kvikio::cudaAPI& _cuda;
  CUcontext _previous{nullptr};
  CUdevice _device{};
  CUcontext _retained{nullptr};
  bool _pushed{false};
};

void check_portable_endpoint_throwing(kvikio::cudaAPI& cuda, void* ptr)
{
  unsigned int flags = 0;
  auto const rc      = cuda.MemHostGetFlags(&flags, ptr);
  if (rc == CUDA_ERROR_INVALID_VALUE) {
    throw_invalid("dynamic host staging block is not CUDA page-locked host memory");
  }
  if (rc != CUDA_SUCCESS) {
    throw CudaError(rc, "cuMemHostGetFlags failed while validating dynamic host staging");
  }
  if ((flags & CU_MEMHOSTREGISTER_PORTABLE) == 0U) {
    throw_invalid("dynamic host staging block must be portable CUDA page-locked host memory");
  }
}

void validate_batch_addresses_throwing(std::span<void* const> blocks,
                                       std::size_t block_bytes,
                                       std::vector<std::uintptr_t>& scratch)
{
  scratch.clear();
  for (void* const ptr : blocks) {
    if (ptr == nullptr) { throw_invalid("dynamic host staging block pointer must not be null"); }
    auto const addr = reinterpret_cast<std::uintptr_t>(ptr);
    if (addr % staging_block_alignment != 0U) {
      throw_invalid("dynamic host staging block must be 4 KiB aligned");
    }
    if (block_bytes > std::numeric_limits<std::uintptr_t>::max() - addr) {
      throw_invalid("dynamic host staging block address overflows");
    }
    scratch.push_back(addr);
  }
  if (scratch.size() > 1U) {
    std::sort(scratch.begin(), scratch.end());
    for (std::size_t i = 1U; i < scratch.size(); ++i) {
      if (scratch[i - 1U] + block_bytes > scratch[i]) {
        throw_invalid("dynamic host staging blocks must not overlap");
      }
    }
  }
}

[[nodiscard]] std::size_t take_prefix(DynamicFreeNode*& chain, std::span<void*> out_blocks) noexcept
{
  std::size_t taken = 0U;
  while (chain != nullptr && taken < out_blocks.size()) {
    DynamicFreeNode* const next = chain->next;
    chain->next                 = nullptr;
    out_blocks[taken++]         = static_cast<void*>(chain);
    chain                       = next;
  }
  return taken;
}

[[nodiscard]] std::exception_ptr make_alloc_error(HostStagingAllocResult const& res) noexcept
{
  if (res.error != nullptr) { return res.error; }
  try {
    return std::make_exception_ptr(std::system_error(
      ENOMEM, std::generic_category(), "kvikio: dynamic host staging allocation failed"));
  } catch (...) {
    return std::current_exception();
  }
}

}  // namespace

bool fatal_staging_error(std::exception_ptr const& error) noexcept
{
  if (error == nullptr) { return false; }
  try {
    std::rethrow_exception(error);
  } catch (CudaError const& e) {
    return is_fatal_report_cuda_error(e.code());
  } catch (...) {
    return false;
  }
}

void set_dynamic_staging_test_hooks_for_testing(DynamicStagingTestHooks hooks) noexcept
{
  g_after_steal_detach.store(hooks.after_steal_detach, std::memory_order_release);
  g_on_reclaim_pause.store(hooks.on_reclaim_pause, std::memory_order_release);
  g_on_reclaim_complete.store(hooks.on_reclaim_complete, std::memory_order_release);
}

// -------------------------------------------------------------------------------------------------
// DynamicStagingPartition

DynamicStagingPartition::DynamicStagingPartition(DynamicStagingDomain& domain,
                                                 std::size_t partition_index,
                                                 std::size_t max_single_alloc_blocks)
  : _domain{domain}, _partition_index{partition_index}, _steal_cursor{partition_index + 1U}
{
  _validate_scratch.reserve(std::max<std::size_t>(max_single_alloc_blocks, 64U));
}

std::size_t DynamicStagingPartition::block_bytes() const noexcept { return _domain.block_bytes(); }

std::size_t DynamicStagingPartition::initial_blocks_per_reactor() const noexcept
{
  return _domain.initial_blocks_per_reactor();
}

DynamicFreeNode* DynamicStagingPartition::detach_all() noexcept
{
  return _free_head.exchange(nullptr, std::memory_order_seq_cst);
}

void DynamicStagingPartition::push_chain(DynamicFreeNode* head, DynamicFreeNode* tail) noexcept
{
  if (head == nullptr) { return; }
  DynamicFreeNode* expected = nullptr;
  // Fast path: empty head — publish without scanning for the chain tail.
  if (_free_head.compare_exchange_strong(
        expected, head, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
    return;
  }
  // Contended path: find tail of our privately owned chain (we own every node exclusively).
  if (tail == nullptr) {
    tail = head;
    while (tail->next != nullptr) {
      tail = tail->next;
    }
  }
  for (;;) {
    // `expected` is strictly an opaque address — never dereference it (ABA-safe).
    tail->next = expected;
    if (_free_head.compare_exchange_weak(
          expected, head, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
      return;
    }
  }
}

void DynamicStagingPartition::push_span_to_free_head(std::span<void* const> blocks) noexcept
{
  if (blocks.empty()) { return; }
  DynamicFreeNode* head = nullptr;
  DynamicFreeNode* tail = nullptr;
  for (void* const ptr : blocks) {
    auto* const node = std::construct_at(static_cast<DynamicFreeNode*>(ptr));
    if (tail != nullptr) {
      tail->next = node;
    } else {
      head = node;
    }
    tail = node;
  }
  push_chain(head, tail);
}

void DynamicStagingPartition::push_span_to_reserved(std::span<void* const> blocks) noexcept
{
  for (void* const ptr : blocks) {
    auto* const node = std::construct_at(static_cast<DynamicFreeNode*>(ptr), _reserved_head);
    _reserved_head   = node;
    ++_reserved_count;
  }
}

void DynamicStagingPartition::push_initial_blocks(std::span<void* const> blocks) noexcept
{
  if (blocks.empty()) { return; }
  push_span_to_free_head(blocks);
  _needs_reclaim = true;
}

void DynamicStagingPartition::on_worker_start(clock::time_point now) noexcept
{
  note_staging_idle(now);
}

void DynamicStagingPartition::on_worker_exit() noexcept
{
  assert(_in_use_blocks == 0U);
  clear_peer_wait();
  _idle_since.reset();
  _last_active_pressure_trim.reset();
  _reclaim_recheck_deadline.reset();
  _needs_reclaim       = false;
  _reclaim_pending     = false;
  _reclaim_is_pressure = false;
  _reserved_target     = 0U;
  flush_unused_reservation();

  // Publish permanent shutdown in the same operation that excludes new stealers, then clear any
  // concurrent explicit reclaim request (Dekker-paired with `request_immediate_reclaim()`).
  auto const state =
    _steal_state.fetch_or(k_steal_pause_bit | k_steal_exit_bit, std::memory_order_seq_cst);
  _reclaim_requested.store(false, std::memory_order_seq_cst);
  if ((state & k_steal_count_mask) == 0U) {
    if (auto* const chain = detach_all(); chain != nullptr) {
      return_chain_to_upstream(chain, ReclaimKind::TEARDOWN);
    }
  }
  _domain.note_worker_exited();
}

void DynamicStagingPartition::request_immediate_reclaim() noexcept
{
  if ((_steal_state.load(std::memory_order_seq_cst) & k_steal_exit_bit) != 0U) { return; }
  _reclaim_requested.store(true, std::memory_order_seq_cst);
  if ((_steal_state.load(std::memory_order_seq_cst) & k_steal_exit_bit) != 0U) {
    _reclaim_requested.store(false, std::memory_order_seq_cst);
  }
}

void DynamicStagingPartition::cancel_idle_reclaim() noexcept
{
  _idle_since.reset();
  _reclaim_recheck_deadline.reset();
  _reclaim_is_pressure = false;
  _reclaim_requested.store(false, std::memory_order_release);
  if (_reclaim_pending) {
    _reclaim_pending = false;
    // Clear ONLY the pause bit; never overwrite active stealer counts.
    _steal_state.fetch_and(~k_steal_pause_bit, std::memory_order_seq_cst);
  }
}

void DynamicStagingPartition::clear_peer_wait() noexcept
{
  if (_is_peer_wait_leader) {
    _is_peer_wait_leader = false;
    _domain.release_peer_wait_leader(_partition_index);
  }
  if (_peer_wait_started.has_value()) {
    _peer_wait_started.reset();
    _peer_wait_recheck_deadline.reset();
    _domain.dec_peer_waiters();
  }
}

void DynamicStagingPartition::cancel_parked_head() noexcept
{
  _reserved_target = 0U;
  clear_peer_wait();
}

void DynamicStagingPartition::flush_unused_reservation() noexcept
{
  if (_reserved_target != 0U || _is_peer_wait_leader || _reserved_head == nullptr) { return; }
  DynamicFreeNode* const head = std::exchange(_reserved_head, nullptr);
  _reserved_count             = 0U;
  push_chain(head);
}

void DynamicStagingPartition::note_staging_idle(clock::time_point now) noexcept
{
  if (!_needs_reclaim || _in_use_blocks != 0U || is_parked()) { return; }
  flush_unused_reservation();
  if (!_idle_since.has_value() && !_reclaim_pending) {
    // Arm unconditionally even when `_free_head` is currently null because a peer may still be
    // splitting a detached chain and about to splice its remainder back.
    _idle_since = now;
  }
}

std::size_t DynamicStagingPartition::try_steal(std::span<void*> out_blocks,
                                               std::size_t stealer_index) noexcept
{
  if (out_blocks.empty()) { return 0U; }
  // Single-try CAS to register as an active stealer; skip immediately on pause or contention.
  auto state = _steal_state.load(std::memory_order_seq_cst);
  if ((state & k_steal_pause_bit) != 0U) { return 0U; }
  assert((state & k_steal_count_mask) < k_steal_count_mask);
  if (!_steal_state.compare_exchange_strong(
        state, state + 1U, std::memory_order_seq_cst, std::memory_order_seq_cst)) {
    return 0U;
  }

  // Only dereference next after acquiring exclusive ownership of the chain.
  auto* chain = detach_all();
  auto taken  = take_prefix(chain, out_blocks);

  if (auto const hook = g_after_steal_detach.load(std::memory_order_acquire); hook != nullptr) {
    hook(_partition_index, stealer_index, chain != nullptr);
  }

  if (chain != nullptr) {
    // Splice remainder back BEFORE decrementing active stealer count.
    push_chain(chain);
  }
  auto const prev = _steal_state.fetch_sub(1U, std::memory_order_seq_cst);
  if (prev == (k_steal_pause_bit | k_steal_exit_bit | 1U)) {
    // The donor exited before our decrement. All remainders are now published
    // and no new stealer can enter. Our worker owns the next idle reclaim.
    // A peer may have put its remainder back after we saw an empty head.
    auto* remainder = detach_all();
    taken += take_prefix(remainder, out_blocks.subspan(taken));
    _domain.partition(stealer_index).push_chain(remainder);
  }
  return taken;
}

bool DynamicStagingPartition::validate_new_blocks(std::span<void* const> blocks,
                                                  std::exception_ptr& err_out,
                                                  CUresult (*bind_cuda_ctx)(void*) noexcept,
                                                  void* bind_ctx_arg) noexcept
{
  try {
    auto const blk_bytes = _domain.block_bytes();
    validate_batch_addresses_throwing(blocks, blk_bytes, _validate_scratch);
    if (bind_cuda_ctx != nullptr) {
      auto const bind_rc = bind_cuda_ctx(bind_ctx_arg);
      if (bind_rc != CUDA_SUCCESS) {
        err_out = std::make_exception_ptr(
          CudaError(bind_rc, "failed to bind CUDA context while validating dynamic host staging"));
        return false;
      }
    }
    auto& cuda = kvikio::cudaAPI::instance();
    for (void* const ptr : blocks) {
      auto* const base = static_cast<std::uint8_t*>(ptr);
      check_portable_endpoint_throwing(cuda, base);
      check_portable_endpoint_throwing(cuda, base + blk_bytes - 1U);
    }
    return true;
  } catch (...) {
    err_out = std::current_exception();
    return false;
  }
}

DynamicAllocOutcome DynamicStagingPartition::try_allocate(std::span<void*> out_blocks,
                                                          std::exception_ptr& err_out,
                                                          CUresult (*bind_cuda_ctx)(void*) noexcept,
                                                          void* bind_ctx_arg) noexcept
{
  err_out = nullptr;
  if (out_blocks.empty()) { return DynamicAllocOutcome::OK; }

  // New staging demand cancels any pending idle reclaim without touching peer stealer counts.
  cancel_idle_reclaim();
  _needs_reclaim = true;

  auto const needed = out_blocks.size();
  std::size_t taken = 0U;

  // 1. Worker-private FIFO reservation (from parked head or just-canceled head).
  while (_reserved_head != nullptr && taken < needed) {
    DynamicFreeNode* const node = _reserved_head;
    _reserved_head              = node->next;
    node->next                  = nullptr;
    --_reserved_count;
    out_blocks[taken++] = static_cast<void*>(node);
  }
  _reserved_target = 0U;

  // 2. Own lock-free cache (zero locks, zero heap allocs, zero upstream calls).
  if (taken < needed) {
    DynamicFreeNode* chain = detach_all();
    taken += take_prefix(chain, out_blocks.subspan(taken));
    if (chain != nullptr) { push_chain(chain); }
  }

  // 3. Deficit-only round-robin steal across compatible sibling partitions in the same domain.
  auto const n_parts = _domain.num_partitions();
  if (taken < needed && n_parts > 1U) {
    for (std::size_t step = 0U; step < n_parts && taken < needed; ++step) {
      auto const peer_idx = (_steal_cursor + step) % n_parts;
      if (peer_idx == _partition_index) { continue; }
      taken += _domain.partition(peer_idx).try_steal(out_blocks.subspan(taken), _partition_index);
    }
    _steal_cursor = (_steal_cursor + 1U) % n_parts;
  }

  if (taken == needed) {
    // Flush any leftover reserved blocks (e.g., canceled 4-block head succeeded by 1-block waiter).
    clear_peer_wait();
    flush_unused_reservation();
    _in_use_blocks += needed;
    return DynamicAllocOutcome::OK;
  }

  // 4. Slow-path synchronous batch refill of exact net deficit from upstream allocator.
  auto const deficit = needed - taken;
  auto const newly   = out_blocks.subspan(taken, deficit);
  auto& alloc        = _domain.allocator();
  auto const res     = alloc.allocate_blocks(_domain.spec(), newly);

  if (res.status == HostStagingAllocStatus::OK) {
    if (!validate_new_blocks(newly, err_out, bind_cuda_ctx, bind_ctx_arg)) {
      // Reject invalid newly borrowed blocks immediately without adding to held_bytes.
      alloc.return_blocks(_domain.spec(), newly);
      // Return any already-owned prefix blocks back to our own cache.
      clear_peer_wait();
      push_span_to_free_head(out_blocks.subspan(0U, taken));
      flush_unused_reservation();
      if (_in_use_blocks == 0U) { note_staging_idle(clock::now()); }
      return DynamicAllocOutcome::FAILED;
    }
    clear_peer_wait();
    _domain.add_held_bytes(deficit * _domain.block_bytes());
    flush_unused_reservation();
    _in_use_blocks += needed;
    return DynamicAllocOutcome::OK;
  }

  if (res.status == HostStagingAllocStatus::POOL_EXHAUSTED && _in_use_blocks >= deficit) {
    // Enough local in-flight leases exist on this worker to satisfy `needed` once they complete,
    // without waiting on other reactors or spinning on upstream.
    clear_peer_wait();
    push_span_to_reserved(out_blocks.subspan(0U, taken));
    _reserved_target = needed;
    return DynamicAllocOutcome::PARK;
  }

  if (res.status == HostStagingAllocStatus::POOL_EXHAUSTED && n_parts > 1U &&
      (_domain.held_bytes() / _domain.block_bytes()) >= needed) {
    // Sibling partitions in this domain currently hold enough in-flight staging blocks to satisfy
    // `needed` once they finish (e.g., after pressure reclaim drained this partition while the
    // upstream pool momentarily saturated). At most one peer-waiting partition in the domain
    // claims leadership and accumulates its partial prefix in `_reserved_head` (preventing
    // multi-block livelock under high concurrency); all other peer-waiters return partial blocks
    // to `_free_head`, guaranteeing deadlock-freedom and bounded starvation-free progress.
    auto const now = clock::now();
    if (!_peer_wait_started.has_value()) {
      _peer_wait_started = now;
      _domain.inc_peer_waiters();
    }
    if (now - *_peer_wait_started < k_peer_wait_max_duration) {
      if (!_is_peer_wait_leader && _domain.try_claim_peer_wait_leader(_partition_index)) {
        _is_peer_wait_leader = true;
      }
      if (_is_peer_wait_leader) {
        push_span_to_reserved(out_blocks.subspan(0U, taken));
      } else {
        push_span_to_free_head(out_blocks.subspan(0U, taken));
        flush_unused_reservation();
      }
      _peer_wait_recheck_deadline = now + k_peer_wait_recheck_interval;
      return DynamicAllocOutcome::PARK;
    }
  }

  // Non-capacity error (e.g. std::bad_alloc), zero domain-wide supply, or bounded peer-wait
  // exhausted: return prefix to own cache and propagate failure immediately.
  clear_peer_wait();
  push_span_to_free_head(out_blocks.subspan(0U, taken));
  flush_unused_reservation();
  if (_in_use_blocks == 0U) { note_staging_idle(clock::now()); }
  err_out = make_alloc_error(res);
  return res.status == HostStagingAllocStatus::POOL_EXHAUSTED ? DynamicAllocOutcome::EXHAUSTED
                                                              : DynamicAllocOutcome::FAILED;
}

void DynamicStagingPartition::release_blocks(std::span<void* const> blocks) noexcept
{
  if (blocks.empty()) { return; }
  assert(_in_use_blocks >= blocks.size());
  _in_use_blocks -= blocks.size();

  std::size_t idx = 0U;
  // Feed a parked FIFO head reservation directly so peers cannot steal blocks needed to unblock it.
  if (_reserved_target > _reserved_count) {
    auto const want = std::min(blocks.size(), _reserved_target - _reserved_count);
    push_span_to_reserved(blocks.subspan(0U, want));
    idx = want;
  }
  if (idx < blocks.size()) { push_span_to_free_head(blocks.subspan(idx)); }
}

void DynamicStagingPartition::return_chain_to_upstream(DynamicFreeNode* head,
                                                       ReclaimKind kind) noexcept
{
  auto& alloc           = _domain.allocator();
  auto const blk_bytes  = _domain.block_bytes();
  std::size_t total_ret = 0U;

  DynamicFreeNode* curr = head;
  while (curr != nullptr) {
    std::size_t count = 0U;
    while (curr != nullptr && count < _return_scratch.size()) {
      // Save `next` BEFORE scrubbing or handing the block back to upstream!
      DynamicFreeNode* const next = curr->next;
      curr->next                  = nullptr;
      _return_scratch[count++]    = static_cast<void*>(curr);
      curr                        = next;
    }
    // Irreversible ownership-transfer boundary: decrement single source-of-truth count immediately
    // BEFORE releasing blocks back to the upstream pool so concurrent re-borrows never over-count.
    _domain.sub_held_bytes(count * blk_bytes);
    alloc.return_blocks(_domain.spec(), std::span<void* const>{_return_scratch.data(), count});
    total_ret += count;
  }

  if (kind != ReclaimKind::TEARDOWN && total_ret != 0U) {
    alloc.record_reclaim(total_ret * blk_bytes, kind == ReclaimKind::PRESSURE);
  }

  if (auto const hook = g_on_reclaim_complete.load(std::memory_order_acquire); hook != nullptr) {
    hook(_partition_index, total_ret);
  }
}

bool DynamicStagingPartition::poll_idle_reclaim(bool has_local_staging_demand) noexcept
{
  bool const requested = _reclaim_requested.load(std::memory_order_seq_cst);
  if (!_needs_reclaim) {
    if (requested) { _reclaim_requested.store(false, std::memory_order_seq_cst); }
    return false;
  }
  bool const active = (_in_use_blocks != 0U || has_local_staging_demand);
  if (is_parked()) {
    if (_idle_since.has_value() || _reclaim_pending || requested) { cancel_idle_reclaim(); }
    return false;
  }
  if (_domain.has_peer_waiters()) {
    // A sibling partition is starving after upstream exhaustion; keep freed blocks stealable on
    // `_free_head` instead of returning them to the exhausted upstream pool, and re-arm normal
    // idle tracking so reclaim resumes once peer demand drains.
    if (_reclaim_pending || requested) { cancel_idle_reclaim(); }
    if (!active) { note_staging_idle(clock::now()); }
    return false;
  }

  if (active) {
    _idle_since.reset();
    bool const under_pressure =
      requested || _domain.allocator().should_reclaim_idle(_domain.spec());
    if (!under_pressure) {
      if (_reclaim_pending || requested) { cancel_idle_reclaim(); }
      return false;
    }
    if (!_reclaim_pending) {
      if (_free_head.load(std::memory_order_acquire) == nullptr) {
        if (requested) { _reclaim_requested.store(false, std::memory_order_seq_cst); }
        return false;
      }
      if (!requested && _last_active_pressure_trim.has_value()) {
        auto const elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          clock::now() - *_last_active_pressure_trim);
        if (elapsed < _domain.pressure_idle_timeout()) { return false; }
      }
      _reclaim_pending     = true;
      _reclaim_is_pressure = true;
      auto const state     = _steal_state.fetch_or(k_steal_pause_bit, std::memory_order_seq_cst);
      if (auto const hook = g_on_reclaim_pause.load(std::memory_order_acquire); hook != nullptr) {
        hook(_partition_index, state | k_steal_pause_bit);
      }
    } else if (requested) {
      _reclaim_is_pressure = true;
    }
  } else {
    _last_active_pressure_trim.reset();
    flush_unused_reservation();

    if (!_reclaim_pending) {
      // A failed first borrow or a peer taking the entire chain can leave no timer work.
      // Exclude new stealers for the second check: an active peer can still return a suffix.
      if (_free_head.load(std::memory_order_acquire) == nullptr) {
        std::uint64_t expected = 0;
        if (_steal_state.compare_exchange_strong(expected, k_steal_pause_bit)) {
          _needs_reclaim = _free_head.load(std::memory_order_acquire) != nullptr;
          _steal_state.store(0U, std::memory_order_seq_cst);
          if (!_needs_reclaim) {
            _idle_since.reset();
            _reclaim_requested.store(false, std::memory_order_seq_cst);
            return false;
          }
        }
      }
      bool is_pressure = requested;
      if (!requested) {
        if (!_idle_since.has_value()) {
          // A canceled waiter can leave a peer temporarily holding our entire chain.
          note_staging_idle(clock::now());
          return false;
        }
        // Compare in milliseconds: valid allocator timeouts can exceed nanoseconds::max().
        auto const elapsed =
          std::chrono::duration_cast<std::chrono::milliseconds>(clock::now() - *_idle_since);
        if (elapsed < _domain.idle_timeout()) {
          if (elapsed < _domain.pressure_idle_timeout() ||
              !_domain.allocator().should_reclaim_idle(_domain.spec())) {
            return false;
          }
          is_pressure = true;
        }
      }

      // Deadline expired or explicit reclaim requested: pause cross steals and clear timer.
      _idle_since.reset();
      _reclaim_pending     = true;
      _reclaim_is_pressure = is_pressure;
      auto const state     = _steal_state.fetch_or(k_steal_pause_bit, std::memory_order_seq_cst);
      if (auto const hook = g_on_reclaim_pause.load(std::memory_order_acquire); hook != nullptr) {
        hook(_partition_index, state | k_steal_pause_bit);
      }
    } else if (requested) {
      _reclaim_is_pressure = true;
    }
  }

  auto const state = _steal_state.load(std::memory_order_seq_cst);
  if ((state & k_steal_count_mask) != 0U) {
    // Wait for active peer stealer(s) to finish splicing remainders; positive recheck timeout.
    _reclaim_recheck_deadline = clock::now() + k_reclaim_recheck_interval;
    return false;
  }

  // Zero active stealers with pause bit held -> exclusive ownership of `_free_head`.
  DynamicFreeNode* const chain = detach_all();
  bool const was_pressure      = _reclaim_is_pressure;
  _needs_reclaim               = (_in_use_blocks != 0U);
  _reclaim_pending             = false;
  _reclaim_is_pressure         = false;
  _reclaim_recheck_deadline.reset();
  _steal_state.fetch_and(~k_steal_pause_bit, std::memory_order_seq_cst);

  if (chain != nullptr) {
    if (active) { _last_active_pressure_trim = clock::now(); }
    return_chain_to_upstream(chain, was_pressure ? ReclaimKind::PRESSURE : ReclaimKind::IDLE);
  }
  _reclaim_requested.store(false, std::memory_order_seq_cst);
  return chain != nullptr;
}

std::optional<std::chrono::nanoseconds> DynamicStagingPartition::time_until_reclaim(
  clock::time_point now) const noexcept
{
  // Check `_reclaim_pending` BEFORE `_reclaim_requested` so an explicit nudge waiting on an
  // active peer stealer honors `_reclaim_recheck_deadline` (250 us) instead of busy-spinning at 0.
  if (_reclaim_pending) {
    if (!_reclaim_recheck_deadline.has_value()) { return std::chrono::nanoseconds{0}; }
    return std::chrono::duration_cast<std::chrono::nanoseconds>(*_reclaim_recheck_deadline - now);
  }
  if (_reclaim_requested.load(std::memory_order_seq_cst)) { return std::chrono::nanoseconds{0}; }
  if (_idle_since.has_value()) {
    bool const under_pressure = _domain.allocator().should_reclaim_idle(_domain.spec());
    auto const timeout = under_pressure ? _domain.pressure_idle_timeout() : _domain.idle_timeout();
    auto const elapsed = now > *_idle_since ? now - *_idle_since : std::chrono::nanoseconds{0};
    constexpr auto k_max_ms_for_ns =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::nanoseconds::max());
    auto const timeout_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::min(timeout, k_max_ms_for_ns));
    if (elapsed >= timeout_ns) {
      return _domain.has_peer_waiters()
               ? std::chrono::duration_cast<std::chrono::nanoseconds>(k_peer_wait_recheck_interval)
               : std::chrono::nanoseconds{0};
    }
    auto remaining = timeout_ns - elapsed;
    // While holding idle blocks with a shorter pressure deadline available, wake periodically
    // (at most once per max(pressure_idle_timeout, 100 ms)) so pressure rising AFTER sleep entry
    // is observed without waiting for the full 10 s idle timeout. Once blocks are returned
    // (`_idle_since` cleared), the reactor returns to infinite sleep with zero timer wakeups.
    if (!under_pressure && _domain.pressure_idle_timeout() < _domain.idle_timeout()) {
      constexpr auto k_min_pressure_poll = std::chrono::milliseconds{100};
      auto const poll_interval           = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::clamp(_domain.pressure_idle_timeout(), k_min_pressure_poll, k_max_ms_for_ns));
      if (remaining > poll_interval) { remaining = poll_interval; }
    }
    return remaining;
  }
  return std::nullopt;
}

std::optional<std::chrono::nanoseconds> DynamicStagingPartition::time_until_peer_wait_recheck(
  clock::time_point now) const noexcept
{
  if (!_peer_wait_recheck_deadline.has_value()) { return std::nullopt; }
  return std::chrono::duration_cast<std::chrono::nanoseconds>(*_peer_wait_recheck_deadline - now);
}

void DynamicStagingPartition::drain_all_stopped() noexcept
{
  assert(_in_use_blocks == 0U);
  assert((_steal_state.load(std::memory_order_seq_cst) & k_steal_count_mask) == 0U);
  clear_peer_wait();
  _idle_since.reset();
  _last_active_pressure_trim.reset();
  _reclaim_recheck_deadline.reset();
  _needs_reclaim       = false;
  _reclaim_pending     = false;
  _reclaim_is_pressure = false;
  _reserved_target     = 0U;
  _steal_state.store(k_steal_pause_bit | k_steal_exit_bit, std::memory_order_seq_cst);
  _reclaim_requested.store(false, std::memory_order_seq_cst);
  flush_unused_reservation();
  if (auto* const chain = detach_all(); chain != nullptr) {
    return_chain_to_upstream(chain, ReclaimKind::TEARDOWN);
  }
}

// -------------------------------------------------------------------------------------------------
// DynamicStagingDomain

DynamicStagingDomain::DynamicStagingDomain(std::shared_ptr<HostStagingAllocator> allocator,
                                           HostStagingDomainSpec spec,
                                           std::size_t block_bytes,
                                           std::size_t initial_blocks_per_reactor,
                                           std::chrono::milliseconds idle_timeout,
                                           std::chrono::milliseconds pressure_idle_timeout,
                                           std::size_t max_single_alloc_blocks)
  : _allocator{std::move(allocator)},
    _spec{spec},
    _block_bytes{block_bytes},
    _initial_blocks_per_reactor{initial_blocks_per_reactor},
    _idle_timeout{idle_timeout},
    _pressure_idle_timeout{std::min(pressure_idle_timeout, idle_timeout)},
    _unexited_workers{spec.num_reactors}
{
  _partitions.reserve(_spec.num_reactors);
  for (std::size_t i = 0U; i < _spec.num_reactors; ++i) {
    _partitions.push_back(
      std::make_unique<DynamicStagingPartition>(*this, i, max_single_alloc_blocks));
  }
}

DynamicStagingDomain::~DynamicStagingDomain() noexcept { drain_all_stopped(); }

bool DynamicStagingDomain::has_pending_reclaim_request() const noexcept
{
  for (auto const& part : _partitions) {
    if (part->reclaim_requested()) { return true; }
  }
  return false;
}

void DynamicStagingDomain::add_held_bytes(std::size_t bytes) noexcept
{
  _held_bytes.fetch_add(bytes, std::memory_order_acq_rel);
  _allocator->add_held_bytes(bytes);
}

void DynamicStagingDomain::sub_held_bytes(std::size_t bytes) noexcept
{
  auto const prev = _held_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
  assert(prev >= bytes);
  (void)prev;
  _allocator->sub_held_bytes(bytes);
}

void DynamicStagingDomain::note_worker_exited() noexcept
{
  auto const prev = _unexited_workers.fetch_sub(1U, std::memory_order_acq_rel);
  assert(prev > 0U);
  if (prev == 1U) {
    // Every worker in this domain has finished all work and all cross-partition steals.
    drain_all_stopped();
  }
}

void DynamicStagingDomain::drain_all_stopped() noexcept
{
  for (auto& part : _partitions) {
    part->drain_all_stopped();
  }
}

std::unique_ptr<DynamicStagingDomain> DynamicStagingDomain::create(
  std::shared_ptr<HostStagingAllocator> allocator,
  HostStagingDomainSpec spec,
  std::size_t max_single_alloc_blocks)
{
  if (allocator == nullptr) { return nullptr; }
  auto const plan = allocator->plan_domain(spec);
  (void)validate_dynamic_domain_plan(spec, plan);
  if (!plan.enabled) { return nullptr; }

  auto const idle_timeout = allocator->idle_reclaim_timeout();
  if (idle_timeout <= std::chrono::milliseconds{0}) {
    throw_invalid("host staging idle_reclaim_timeout must be positive");
  }
  auto const pressure_timeout = allocator->pressure_idle_reclaim_timeout();
  if (pressure_timeout < std::chrono::milliseconds{0}) {
    throw_invalid("host staging pressure_idle_reclaim_timeout must be non-negative");
  }

  std::unique_ptr<DynamicStagingDomain> domain(
    new DynamicStagingDomain(std::move(allocator),
                             spec,
                             plan.block_bytes,
                             plan.initial_blocks_per_reactor,
                             idle_timeout,
                             pressure_timeout,
                             max_single_alloc_blocks));

  if (plan.initial_blocks_per_reactor > 0U) {
    auto const total_blocks = plan.initial_blocks_per_reactor * spec.num_reactors;
    std::vector<void*> borrowed(total_blocks, nullptr);
    auto const res = domain->_allocator->allocate_blocks(spec, borrowed);
    if (res.status != HostStagingAllocStatus::OK) { std::rethrow_exception(make_alloc_error(res)); }

    bool committed = false;
    struct RollbackGuard {
      HostStagingAllocator* alloc;
      HostStagingDomainSpec spec;
      std::vector<void*>* borrowed;
      bool* committed;
      ~RollbackGuard() noexcept
      {
        if (!*committed) { alloc->return_blocks(spec, *borrowed); }
      }
    } const rollback_guard{domain->_allocator.get(), spec, &borrowed, &committed};

    std::vector<std::uintptr_t> scratch;
    scratch.reserve(total_blocks);
    validate_batch_addresses_throwing(borrowed, plan.block_bytes, scratch);

    auto& cuda = kvikio::cudaAPI::instance();
    ScopedTemporaryInitCudaContext ctx_guard{cuda, spec.device_id};
    for (void* const ptr : borrowed) {
      auto* const base = static_cast<std::uint8_t*>(ptr);
      check_portable_endpoint_throwing(cuda, base);
      check_portable_endpoint_throwing(cuda, base + plan.block_bytes - 1U);
    }
    ctx_guard.restore();

    // All validations succeeded: accept ownership atomically and seed each reactor partition.
    domain->add_held_bytes(total_blocks * plan.block_bytes);
    committed = true;
    for (std::size_t i = 0U; i < spec.num_reactors; ++i) {
      domain->_partitions[i]->push_initial_blocks(std::span<void* const>{
        borrowed.data() + i * plan.initial_blocks_per_reactor, plan.initial_blocks_per_reactor});
    }
  }

  return domain;
}

}  // namespace kvikio::experimental::detail
