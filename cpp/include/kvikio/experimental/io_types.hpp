/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sys/types.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <kvikio/observation.hpp>
#include <kvikio/shim/utils.hpp>

/**
 * @file io_types.hpp
 * @brief Lightweight data vocabulary of `kvikio::experimental` (free of `<stdexec/execution.hpp>`
 * and `<cuda.h>` so descriptors can be included in `.cu` translation units). See
 * `<kvikio/experimental/io_context.hpp>` for options structs and the capability matrix.
 */

namespace kvikio::experimental {

namespace detail {
class DynamicStagingDomain;
class DynamicStagingPartition;
class IoContextImpl;
}  // namespace detail

using kvikio::MemoryKind;

/**
 * @brief The operation is part of the API but not implemented yet.
 *
 * Thrown synchronously before any I/O starts. Derives from `std::logic_error`; callers that
 * distinguish unimplemented operations from contract misuse (such as calls on a closed
 * `IoContext`) should catch `NotImplementedError` before `std::logic_error`.
 */
class KVIKIO_EXPORT NotImplementedError : public std::logic_error {
 public:
  using std::logic_error::logic_error;
};

/**
 * @brief How an `IoContext` chooses its transport family when it is created.
 */
enum class TransportPolicy : std::uint8_t {
  PREFER_IO_URING,  ///< io_uring; POSIX and libcurl when io_uring is not usable (default)
  IO_URING,         ///< io_uring only; fails when io_uring is not usable
  POSIX_LIBCURL,    ///< POSIX and libcurl; never probes io_uring
};

/**
 * @brief Concrete transport family active in an `IoContext`.
 */
enum class TransportKind : std::uint8_t {
  IO_URING,       ///< io_uring transport
  POSIX_LIBCURL,  ///< POSIX and libcurl transport
};

/**
 * @brief Queue priority for a request (`AUTO` maps to `HIGH`).
 */
enum class IoPriority : std::uint8_t {
  AUTO,  ///< default priority (resolved to `HIGH`)
  HIGH,  ///< demand I/O; preempts low-priority work at slice boundaries
  LOW,   ///< background work (e.g. prefetch)
};

/**
 * @brief How a read or write accesses the file: through the page cache or with direct I/O.
 */
enum class DirectIoPolicy : std::uint8_t {
  AUTO,      ///< the transport's configuration
  BUFFERED,  ///< page cache only
  PREFER,    ///< direct I/O where possible, the page cache for the rest
  REQUIRE,   ///< every byte by direct I/O; refused before any I/O starts otherwise
};

/**
 * @brief Whether a device transfer may be staged through host memory.
 */
enum class GdsPolicy : std::uint8_t {
  AUTO,     ///< the transport decides
  PREFER,   ///< GPUDirect Storage when possible
  REQUIRE,  ///< no host staging at all; refused before any byte moves otherwise
};

/**
 * @brief How `IoContext::open` opens a local file for writing.
 */
enum class WriteMode : std::uint8_t {
  CREATE_OR_TRUNCATE,  ///< create if missing, truncate to zero bytes otherwise
  CREATE_OR_OPEN,      ///< create if missing, keep the content otherwise
  OPEN_EXISTING,       ///< fail with `ENOENT` if missing, keep the content otherwise
  CREATE_NEW,          ///< fail with `EEXIST` if present
};

/**
 * @brief Configuration of the local io_uring transport of an `IoContext`.
 *
 * `slices_per_pass`, `low_service_interval`, and `write_split_bytes` are transitional experimental
 * scheduling knobs that may be internalized once reactor scheduling is simplified.
 */
struct IoUringOptions {
  /// Number of io_uring reactors (one ring and worker thread each) when `reactor_groups` is empty.
  /// A single request fans out to at most two reactors (bounding cross-reactor fan-in overhead)
  /// while concurrent requests spread across all reactors.
  std::size_t num_reactors{4};
  /// Max physical operations submitted per request per reactor pass (0 = unlimited).
  std::size_t slices_per_pass{4};
  /// Productive high-priority turns before granting service to the first runnable low-priority
  /// request (0 = strict priority). A grant stays with its owner across staging stalls. If an
  /// older low-priority request holds the ready dynamic reservation blocking the owner, it
  /// can spend that reservation on one physical operation before the owner resumes. Other
  /// low-priority requests may bypass a stalled owner only when no high-priority work can run.
  std::size_t low_service_interval{4};
  /// Use `O_DIRECT` when a transfer satisfies the file's alignment; fall back to page cache.
  bool use_direct_io{true};
  /// Max bytes per split write range (0 = no split).
  std::size_t write_split_bytes{std::size_t{32} << 20};
};

/**
 * @brief Pinned host memory a transport stages device transfers through.
 *
 * Defaults to a host-only context (`budget_bytes == 0` and no `blocks`), avoiding CUDA driver
 * calls or pinned memory allocation on host-only or GPU-less machines. To enable device transfers,
 * either supply non-overlapping `blocks` (each `block_bytes` long, fully page-locked, portable
 * and 4 KiB aligned) or set a non-zero `budget_bytes` per reactor (allocated in `block_bytes`
 * blocks). Construction checks the endpoints of each supplied block with `cuMemHostGetFlags`.
 * Setting both a non-zero `budget_bytes` and non-empty `blocks` (or `blocks_owner`) in the same
 * `HostStagingOptions` throws `std::invalid_argument`.
 *
 * For a pool or `ReactorGroup` with `N` total reactors (`num_read_reactors + num_write_reactors`),
 * a non-empty `blocks` must contain at least `N` entries. The pool partitions them into disjoint
 * per-reactor slices (one fixed-buffer table per reactor).
 *
 * Keep caller-supplied blocks pinned at stable addresses until the context is destroyed, even
 * when `blocks_owner` is empty. Reserve them for this pool. They must not overlap another active
 * pool's blocks or any read destination.
 *
 * If teardown cannot confirm that CUDA has unregistered a KvikIO-allocated pool, the entire
 * host mapping is retained until process exit to prevent reuse of a possibly registered address.
 */
struct HostStagingOptions {
  std::size_t budget_bytes{0};                    ///< bytes allocated per reactor (0 = host-only)
  std::size_t block_bytes{std::size_t{1} << 20};  ///< staging block size (non-zero 4 KiB multiple)
  std::vector<void*> blocks{};                    ///< caller-supplied pinned blocks (optional)
  std::shared_ptr<void const> blocks_owner{};     ///< keeps `blocks` alive while the context lives
};

/**
 * @brief Transport domain requesting dynamic host staging blocks from a `HostStagingAllocator`.
 */
enum class HostStagingTransportKind : std::uint8_t {
  LOCAL,
  HTTP,
};

/**
 * @brief Identifies one homogeneous reactor domain within an `IoContext`.
 *
 * All reactors in a single domain share the same transport, target GPU group (`device_id`, or
 * `-1` for ungrouped/HTTP), block size, alignment, placement, and upstream source pool, so idle
 * blocks may be transferred across reactors within the same domain.
 */
struct HostStagingDomainSpec {
  HostStagingTransportKind transport{HostStagingTransportKind::LOCAL};
  int device_id{-1};
  std::size_t num_reactors{0};
};

/**
 * @brief Static staging plan returned by `HostStagingAllocator::plan_domain()`.
 */
struct HostStagingDomainPlan {
  bool enabled{false};                        ///< true if this domain supports GPU device reads
  std::size_t block_bytes{0};                 ///< block size (non-zero 4 KiB multiple if enabled)
  std::size_t initial_blocks_per_reactor{0};  ///< blocks borrowed per reactor at context init
};

/**
 * @brief Outcome of a synchronous batch block borrow from
 * `HostStagingAllocator::allocate_blocks()`.
 */
enum class HostStagingAllocStatus : std::uint8_t {
  OK,              ///< full requested batch populated in `out_blocks`
  POOL_EXHAUSTED,  ///< upstream capacity temporarily exhausted (retryable when local leases return)
  ERROR,           ///< non-capacity failure (e.g. std::bad_alloc / fatal error); fail immediately
};

/**
 * @brief Result returned by `HostStagingAllocator::allocate_blocks()`.
 */
struct HostStagingAllocResult {
  HostStagingAllocStatus status{HostStagingAllocStatus::OK};
  std::exception_ptr error{};  ///< original exception when `status != OK` (may be null)
};

/**
 * @brief Lock-free observability counters for dynamic pinned host staging.
 */
struct HostStagingStats {
  std::size_t held_bytes{0};                 ///< currently held pinned staging bytes
  std::size_t peak_held_bytes{0};            ///< high-water mark of `held_bytes`
  std::uint64_t idle_reclaim_events{0};      ///< idle-timeout reclaims that returned > 0 bytes
  std::uint64_t pressure_reclaim_events{0};  ///< pressure/explicit reclaims returning > 0 bytes
  std::uint64_t reclaimed_bytes{0};          ///< cumulative bytes returned by idle/pressure reclaim
};

/**
 * @brief Caller-injected dynamic pinned host staging allocator bound exclusively to one
 * `IoContext`.
 *
 * Supplies portable CUDA page-locked, 4 KiB-aligned host blocks in batches on context creation and
 * on slow-path deficits, and accepts full batches back on per-reactor idle reclaim or context
 * teardown. A failed construction rolls back the binding. After a successful construction,
 * reusing the instance for another context throws `std::invalid_argument`, even after close.
 *
 * Calls can overlap across reactors and domains. Implementations must be thread-safe and
 * supply exclusive, non-overlapping writable blocks until returned. A return can combine or
 * split batches within a domain. Keep blocks registered and at stable addresses throughout.
 * KvikIO checks each new batch for overlap and checks both endpoints for portable registration.
 * The allocator must cover each entire interval and keep live batches disjoint.
 */
class KVIKIO_EXPORT HostStagingAllocator {
 public:
  HostStagingAllocator() noexcept = default;
  virtual ~HostStagingAllocator() noexcept;
  HostStagingAllocator(HostStagingAllocator const&)            = delete;
  HostStagingAllocator& operator=(HostStagingAllocator const&) = delete;
  HostStagingAllocator(HostStagingAllocator&&)                 = delete;
  HostStagingAllocator& operator=(HostStagingAllocator&&)      = delete;

  /// Pure, side-effect-free staging plan for @p domain (0 CUDA calls, 0 block borrows).
  [[nodiscard]] virtual HostStagingDomainPlan plan_domain(
    HostStagingDomainSpec const& domain) const = 0;

  /// Synchronously borrow `out_blocks.size()` portable CUDA page-locked blocks for @p domain.
  /// Must not throw directly; classify failures into `HostStagingAllocResult` and roll back any
  /// partial acquisition before returning non-`OK`.
  [[nodiscard]] virtual HostStagingAllocResult allocate_blocks(
    HostStagingDomainSpec const& domain, std::span<void*> out_blocks) noexcept = 0;

  /// Return previously borrowed blocks for @p domain back to the upstream pool (allocation-free,
  /// `noexcept`). Invoked only after all kernel I/O, retries, and CUDA DMA have finished and
  /// KvikIO has atomically decremented `held_bytes()` at the ownership-transfer boundary.
  /// Batches rejected by validation are returned immediately without ever entering the count.
  virtual void return_blocks(HostStagingDomainSpec const& domain,
                             std::span<void* const> blocks) noexcept = 0;

  /// Per-reactor idle reclaim timeout (default 10 s; overridable by tests).
  [[nodiscard]] virtual std::chrono::milliseconds idle_reclaim_timeout() const noexcept
  {
    return std::chrono::seconds{10};
  }

  /// Shortened per-reactor idle grace period used when `should_reclaim_idle()` reports upstream
  /// memory pressure (default 100 ms; clamped to `<= idle_reclaim_timeout()`, 0 ms = immediate).
  [[nodiscard]] virtual std::chrono::milliseconds pressure_idle_reclaim_timeout() const noexcept
  {
    return std::chrono::milliseconds{100};
  }

  /// Non-blocking, lock-free, allocation-free upstream pressure probe evaluated at worker safe
  /// points ONLY while a reactor partition is idle with reclaimable blocks. Returning `true`
  /// switches that partition from `idle_reclaim_timeout()` to `pressure_idle_reclaim_timeout()`.
  [[nodiscard]] virtual bool should_reclaim_idle(HostStagingDomainSpec const& domain) const noexcept
  {
    (void)domain;
    return false;
  }

  /// Current total pinned host staging bytes held by the bound `IoContext` across all domains
  /// (single atomic read; 0 before initial borrow and after full reclaim/teardown).
  [[nodiscard]] std::size_t held_bytes() const noexcept
  {
    return _held_bytes.load(std::memory_order_acquire);
  }

  /// Lock-free, independently sampled counters. The held count drops before ownership transfers
  /// upstream. Reclaim counters follow the final return callback for the partition.
  [[nodiscard]] HostStagingStats staging_stats() const noexcept
  {
    return HostStagingStats{
      .held_bytes              = _held_bytes.load(std::memory_order_acquire),
      .peak_held_bytes         = _peak_held_bytes.load(std::memory_order_relaxed),
      .idle_reclaim_events     = _idle_reclaim_events.load(std::memory_order_relaxed),
      .pressure_reclaim_events = _pressure_reclaim_events.load(std::memory_order_relaxed),
      .reclaimed_bytes         = _reclaimed_bytes.load(std::memory_order_relaxed),
    };
  }

 private:
  friend class detail::DynamicStagingDomain;
  friend class detail::DynamicStagingPartition;
  friend class detail::IoContextImpl;

  [[nodiscard]] bool try_bind() noexcept
  {
    return !_bound.exchange(true, std::memory_order_acq_rel);
  }
  void unbind_on_rollback() noexcept
  {
    // All workers have joined. A retry must not inherit a failed context's high-water mark.
    assert(held_bytes() == 0U);
    _peak_held_bytes.store(0U, std::memory_order_relaxed);
    _idle_reclaim_events.store(0U, std::memory_order_relaxed);
    _pressure_reclaim_events.store(0U, std::memory_order_relaxed);
    _reclaimed_bytes.store(0U, std::memory_order_relaxed);
    _bound.store(false, std::memory_order_release);
  }
  void add_held_bytes(std::size_t bytes) noexcept
  {
    auto const cur = _held_bytes.fetch_add(bytes, std::memory_order_acq_rel) + bytes;
    auto peak      = _peak_held_bytes.load(std::memory_order_relaxed);
    while (cur > peak && !_peak_held_bytes.compare_exchange_weak(
                           peak, cur, std::memory_order_relaxed, std::memory_order_relaxed)) {}
  }
  void sub_held_bytes(std::size_t bytes) noexcept
  {
    auto const prev = _held_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
    assert(prev >= bytes);
    (void)prev;
  }
  void record_reclaim(std::size_t bytes, bool pressure) noexcept
  {
    if (bytes == 0U) { return; }
    _reclaimed_bytes.fetch_add(bytes, std::memory_order_relaxed);
    if (pressure) {
      _pressure_reclaim_events.fetch_add(1U, std::memory_order_relaxed);
    } else {
      _idle_reclaim_events.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  std::atomic<bool> _bound{false};
  std::atomic<std::size_t> _held_bytes{0};
  std::atomic<std::size_t> _peak_held_bytes{0};
  std::atomic<std::uint64_t> _idle_reclaim_events{0};
  std::atomic<std::uint64_t> _pressure_reclaim_events{0};
  std::atomic<std::uint64_t> _reclaimed_bytes{0};
};

/**
 * @brief Reactors dedicated to one GPU.
 */
struct ReactorGroup {
  int device_id{-1};                 ///< target GPU ordinal
  std::vector<int> cpus{};           ///< CPUs the workers are pinned to (within inherited affinity)
  std::size_t num_read_reactors{1};  ///< read reactors started for this GPU
  std::size_t num_write_reactors{0};  ///< write reactors started for this GPU
  /// Per-group host staging override; inherits `IoContextOptions::host_staging` (`budget_bytes`)
  /// when unset. Caller-supplied `blocks` must be provided per group (not shared across groups)
  /// and are partitioned across this group's `num_read_reactors + num_write_reactors` reactors.
  std::optional<HostStagingOptions> host_staging{};
};

/**
 * @brief Hint passed to remote `IoContext::open` to tailor metadata resolution.
 */
enum class OpenHint : std::uint8_t {
  NONE,                  ///< default metadata resolution (`HEAD` when `known_size` is unset)
  PARQUET_FOOTER_PROBE,  ///< suffix Range `GET` probing size, ETag, and tail bytes in one RTT
};

/**
 * @brief One HTTP header name/value pair.
 */
struct HttpHeader {
  std::string name{};   ///< HTTP field name (RFC 9110 token)
  std::string value{};  ///< HTTP field value (no CR, LF, or NUL bytes)

  friend bool operator==(HttpHeader const&, HttpHeader const&) = default;
};

/**
 * @brief Options of `IoContext::open`.
 */
struct OpenOptions {
  /// Open for reading and writing with this mode; read-only when unset.
  std::optional<WriteMode> write_mode{};
  ::mode_t permissions{0644};  ///< mode of a newly created file
  /// Best-effort preallocation in bytes for a writable local file; never changes `size()`.
  std::size_t size_hint_bytes{0};
  /// Remote open probe hint (`OpenHint::NONE` default; remote paths only).
  OpenHint open_hint{OpenHint::NONE};
  /// Caller-known remote object size in bytes for 0-RTT open (remote paths only; mutually
  /// exclusive with `OpenHint::PARQUET_FOOTER_PROBE`).
  std::optional<std::size_t> known_size{};
  /// Expected remote strong ETag validator pinned on 0-RTT open (remote paths only; requires
  /// `known_size`).
  std::string etag{};
  /// Extra static HTTP headers attached to every request for this remote object (remote paths
  /// only).
  std::vector<HttpHeader> headers{};
};

/**
 * @brief A range of bytes of an opened object, relative to its start.
 */
struct ByteRange {
  std::size_t offset{0};  ///< starting byte offset from the beginning of the object
  std::size_t size{0};    ///< length in bytes

  /// One past the last byte, or `SIZE_MAX` when that does not fit.
  [[nodiscard]] constexpr std::size_t end() const noexcept
  {
    return size > std::numeric_limits<std::size_t>::max() - offset
             ? std::numeric_limits<std::size_t>::max()
             : offset + size;
  }

  /// Whether the range spans zero bytes.
  [[nodiscard]] constexpr bool empty() const noexcept { return size == 0; }

  friend constexpr bool operator==(ByteRange const&, ByteRange const&) noexcept = default;
};

/**
 * @brief One piece of a scatter host target.
 *
 * `range` is an absolute range of the object; `id` is the caller's identifier, handed back in
 * `ReadyChunk` (for example a cache chunk). When `capacity` is non-zero (must be at least
 * `range.size`), it declares the usable host buffer capacity starting at `data`; if the chunk ends
 * at EOF and `capacity` covers the block-aligned tail, the transport may issue an aligned
 * `O_DIRECT` read up to `capacity` bytes to avoid page-cache fallback. Block-aligned `O_DIRECT`
 * DMA may overwrite trailing bytes in `[range.size, capacity)` (never at or past `capacity`),
 * while logical delivery, completion, and `ReadyChunk::range` remain `range.size`.
 */
struct HostChunk {
  ByteRange range;          ///< absolute object range filled into `data`
  void* data{nullptr};      ///< destination host buffer of `range.size` bytes
  std::uint64_t id{0};      ///< caller-defined identifier echoed in `ReadyChunk`
  std::size_t capacity{0};  ///< usable buffer capacity at `data` (0 = equal to `range.size`)
};

/**
 * @brief A target chunk of a `batch_read` whose bytes are complete and ready to consume.
 *
 * `id` echoes `HostChunk::id` for scatter host chunks or `ReadSlice::id` for a contiguous host or
 * device target (need not be unique). For a dual-target slice, the `MemoryKind::DEVICE` record
 * carries `ReadSlice::id`, `device_range.value_or(slice.range)`, and `slice.device_buffer`.
 */
struct ReadyChunk {
  std::size_t slice_index{0};                ///< index of the slice in the submitted batch
  std::uint64_t id{0};                       ///< `HostChunk::id` or `ReadSlice::id`
  ByteRange range;                           ///< object bytes held in `data`
  MemoryKind memory_kind{MemoryKind::HOST};  ///< memory space of `data`
  void* data{nullptr};                       ///< destination buffer holding `range.size` bytes
};

/**
 * @brief Push callback invoked on a transport worker thread when one or more target chunks of
 * `batch_read` hold their bytes and are no longer accessed by the transport.
 *
 * Uses a plain function pointer plus opaque `void*` so callbacks cross the pImpl library boundary
 * with zero heap allocation and no template instantiation in the transport.
 *
 * Contract:
 * - Must be lightweight, non-blocking, `noexcept`, and must not destroy the `IoContext`, drop its
 *   last owner, or synchronously wait on work submitted to the same `IoContext`.
 * - The `std::span<ReadyChunk const>` argument is borrowed only for the duration of the call and
 *   must not be retained. `ReadyChunk::id` echoes the caller's id verbatim (need not be unique).
 * - May be called concurrently from multiple worker threads for different chunks of the same batch.
 * - Zero-byte slices never invoke `on_chunk_ready`. Each non-empty target notifies at most once
 *   (exactly once on success: each `HostChunk` or contiguous `host_buffer` with `MemoryKind::HOST`,
 *   and each `device_buffer` with `MemoryKind::DEVICE`, `ReadSlice::id`, and
 *   `device_range.value_or(slice.range)`).
 * - For dual-target slices (host target plus `device_buffer`), host I/O completion or short reads
 *   do not trigger early `MemoryKind::HOST` notifications while H2D DMA may still read those bytes:
 *   each scatter `HostChunk` notifies with `MemoryKind::HOST` after its physical segment's H2D
 *   completes (except when a strict `device_range` subrange leaves a scatter physical segment
 *   completely disjoint from `device_range`, in which case no H2D is needed and those `HOST` chunks
 *   may notify once host I/O finishes), a contiguous `host_buffer` notifies with `MemoryKind::HOST`
 *   only once the whole slice and all its H2D complete, and `device_buffer` notifies once with
 *   `MemoryKind::DEVICE` once all H2D for `device_range.value_or(slice.range)` completes. Physical
 *   segments may produce one or more batched `on_chunk_ready` calls (a single segment naturally
 *   batches covered `HOST` chunks together with `DEVICE`; split segments may emit per-segment
 *   `HOST` batches before the whole-slice `DEVICE` notification), with one terminal sender
 *   completion.
 * - On error, truncation, or cancellation, already-filled complete prefix host chunks may still
 *   notify with `MemoryKind::HOST` (holding valid bytes). For dual-target slices, on H2D failure
 *   (or truncation/cancellation after complete prefix chunks are filled), once GPU access is
 *   confirmed finished (such as after draining the CUDA stream), completed valid host chunks still
 *   notify with `MemoryKind::HOST`, while `MemoryKind::DEVICE` is omitted whenever
 *   `device_range.value_or(slice.range)` did not complete all its H2D transfers (if a strict
 *   `device_range` already finished all H2D and notified `MemoryKind::DEVICE` before a later
 *   disjoint host segment fails, that completed `DEVICE` notification remains valid). In all such
 *   cases, the batch finishes via `set_error` or `set_stopped`.
 * - On local `io_uring`, uniformly across host-only, device-only, and dual-target slices, the
 *   library, kernel, and any GPU H2D DMA finish their last access to a chunk's data buffer
 *   (including any EOF `capacity` tail) before entering `on_chunk_ready`. Callers whose live
 *   writable targets (including `capacity` tails and concurrent requests) do not overlap may
 *   immediately consume, publish, reclaim, or reuse that chunk's data buffer (borrowed descriptors
 *   and `user_data` must remain valid until terminal completion). Other transports retain the
 *   terminal-completion boundary.
 * - Terminal sender completion (`set_value`, `set_error`, `set_stopped`) strictly happens-after
 *   every `on_chunk_ready` invocation, so `user_data` may be destroyed safely in the terminal
 *   completion handler.
 */
struct ReadyChunkCallback {
  /// Callback function invoked with a non-empty batch of ready chunks and `user_data`.
  void (*invoke)(std::span<ReadyChunk const>, void*) noexcept {nullptr};
  /// Opaque caller pointer forwarded verbatim as the second argument of `invoke`.
  void* user_data{nullptr};

  /// Whether a callback function is set.
  [[nodiscard]] explicit operator bool() const noexcept { return invoke != nullptr; }

  /// Invoke the callback (requires `*this` to be non-empty).
  void operator()(std::span<ReadyChunk const> chunks) const noexcept { invoke(chunks, user_data); }
};

/**
 * @brief One exact range of a `read` or `batch_read` and where its bytes go.
 *
 * A slice has a host target, a device target, or both. The host target is either one contiguous
 * buffer of `range.size` bytes (`host_buffer`), or scatter chunks (`host_chunks`, accepted by
 * `batch_read()` only) that, in ascending order and without gaps, cover `range` exactly. Pure
 * host reads accept any host memory; pure device reads stage through the context's pinned host
 * staging pool. Dual-target slices (host target plus `device_buffer`) require that the caller's
 * H2D-source host memory (covering `device_range.value_or(range)`) be CUDA page-locked (pinned;
 * `PORTABLE` across devices) so H2D runs asynchronously without stalling reactor workers. The
 * transport performs an O(1) endpoint sanity check (`cuMemHostGetFlags` on start/end bytes of each
 * H2D source segment, without per-page interior walks) and rejects unpinned targets with
 * `std::invalid_argument` via `set_error`. When both
 * a host target and `device_buffer` are set, `device_range` may name a non-empty subrange of
 * `range` to copy into `device_buffer` (for example, filling a page-aligned host cache chunk while
 * copying only the requested unaligned window to GPU memory); when unset, all of `range` is copied
 * into `device_buffer`. A slice with both targets counts `range.size` once in the returned byte
 * count. In `batch_read()` with `on_chunk_ready`, dual-target host chunks do not notify before
 * their H2D completes (except scatter segments disjoint from a strict `device_range`), and
 * `device_buffer` notifies once with `MemoryKind::DEVICE` and `id` for
 * `device_range.value_or(range)` once all H2D for the slice finishes; see `ReadyChunkCallback` for
 * the full delivery, failure, and local `io_uring` early-reuse contract.
 *
 * @warning `host_chunks` is a non-owning view borrowed without copying by `batch_read()`. When
 * non-empty, its backing array must stay alive at its original address and unmodified from the
 * call through terminal completion if the returned sender is started.
 */
struct ReadSlice {
  ByteRange range;                           ///< absolute object range to read
  void* host_buffer{nullptr};                ///< contiguous host target
  std::span<HostChunk const> host_chunks{};  ///< scatter host target (`batch_read` only)
  void* device_buffer{nullptr};              ///< device target
  std::uint64_t id{0};  ///< `ReadyChunk::id` for contiguous host and device targets in `batch_read`
  /// Optional subrange of `range` copied into `device_buffer` (unset = entire `range`).
  std::optional<ByteRange> device_range{};
};

/**
 * @brief One range of a `write` and the bytes to write there.
 *
 * `data` points to `range.size` bytes in `memory_kind` memory and must stay valid and unmodified
 * until the write completes.
 */
struct WriteSlice {
  ByteRange range;                           ///< absolute object range to write
  void const* data{nullptr};                 ///< source buffer of `range.size` bytes
  MemoryKind memory_kind{MemoryKind::HOST};  ///< memory space of `data`
};

}  // namespace kvikio::experimental
