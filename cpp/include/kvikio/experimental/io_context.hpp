/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/detail/async.hpp>
#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_types.hpp>
#include <kvikio/shim/utils.hpp>

/**
 * @file io_context.hpp
 * @brief Low-level asynchronous I/O API (`kvikio::experimental`).
 *
 * Operations return move-only lazy stdexec senders: calls validate synchronously and submit no
 * work until connected and started; destroying an unstarted sender or operation state has no side
 * effects and never dereferences borrowed arrays or data buffers. Validation/unsupported errors
 * throw synchronously (`std::invalid_argument`, `std::system_error`, `NotImplementedError`);
 * post-`start()` failures complete via `set_error`. I/O senders observe the receiver's
 * `stop_token` and complete with `set_stopped` after in-flight I/O drains (`close()` is not
 * cancellable). Unstarted senders created before `close()` complete with `set_stopped` if started
 * afterwards.
 *
 * Lifetimes & allocation budget:
 * - Single-slice `read()`/`write()` copy the slice struct by value; `batch_read()`, `write(span)`,
 *   and `ReadSlice::host_chunks` borrow backing arrays without copying. If started, keep borrowed
 *   arrays (original address, unmodified), `IoContext`, `user_data`, CUDA streams (valid and not
 *   in or changing CUDA stream-capture state), and target buffers alive until terminal completion
 *   (see `batch_read()` and `ReadyChunkCallback` for unified early chunk-buffer reuse on local
 *   `io_uring`). Senders retain the opened `IoObject` state, so external handles may be dropped
 *   after the call. Use `stdexec::let_value` when returning senders over local arrays.
 * - On local `io_uring`, single reads and scatter `batch_read()` ops up to 16 chunks (without
 *   `> 1 GiB` contiguous chunk-ready tracking) perform zero heap allocations across call, connect,
 *   stop subscription, start, and completion (including short-read resumption), with zero extra
 *   threads or mutexes. Wider scatter ops grow per-slot `iovec` storage once up to `IOV_MAX`;
 *   `> 1 GiB` contiguous slices with `on_chunk_ready` allocate one per-batch atomic counter array
 *   at call time.
 *
 * @warning Inline callbacks (`set_value`, `set_error`, `set_stopped`, `ReadyChunkCallback`,
 * `CudaFaultCallback`, and inline continuations) run on a reactor worker thread or on the
 * submitting thread (empty reads, pre-stopped, synchronous rejections, already-drained `close()`).
 * Never block, run heavy CPU work, destroy this `IoContext` (or drop its last owner), or wait
 * synchronously inside any inline callback. Asynchronously starting `close()` and self-destroying
 * the current operation state at terminal completion are supported. Use
 * `stdexec::continues_on(...)` before blocking or destroying the context.
 *
 * Current capability matrix (experimental — names and signatures may change):
 * - Implemented: local `io_uring` read-only `open()`, host, pure-device, and dual-target
 *   `read()`/`batch_read()` (`DirectIoPolicy::AUTO` only; use `IoUringOptions::use_direct_io =
 *   false` for buffered reads), remote HTTP/1.1 + S3 `io_uring` host `open()` (including
 *   `OpenHint::PARQUET_FOOTER_PROBE` and zero-network worker-served footer stash),
 *   `read()`/`batch_read()`, control-plane `resolve_footer_objects()`, `list_objects_paged()`,
 *   `list_objects()`, `list_max_matches()`, `warmup()`, `footer_stash_reserved*_bytes()`, and
 *   `http_stats()` (when built with `KvikIO_IO_URING_HTTP_SUPPORT`), dual-channel local + remote
 *   routing, `supports()`, `ReadyChunkCallback`, priorities, `O_DIRECT` + page-cache fallback,
 *   `stop_token`, `close()`, `HostStagingOptions` pools, `reactor_groups` placement/routing, and
 *   lazy `start()` device and stream resolution.
 * - Not yet implemented (`NotImplementedError`): writable local `open()`, local
 * `write()`/`flush()`, per-request local `DirectIoPolicy` overrides, `POSIX_LIBCURL`, and
 * unsupported URI schemes
 *   (`gs://`, `az://`, `hdfs://`, `rdma_s3://`).
 */

namespace kvikio::experimental {

namespace detail {
class ObjectImpl;
class IoContextImpl;
struct IoContextAccess;
}  // namespace detail

/**
 * @brief Error reported by the CUDA Driver API, carrying its `CUresult` status code.
 *
 * Callers can inspect `code()` to distinguish sticky context-invalidating failures (such as
 * `CUDA_ERROR_ILLEGAL_ADDRESS`) from non-fatal errors.
 */
class KVIKIO_EXPORT CudaError : public std::runtime_error {
 public:
  explicit CudaError(CUresult code);
  CudaError(CUresult code, std::string_view context);
  CudaError(CudaError const&)            = default;
  CudaError& operator=(CudaError const&) = default;
  ~CudaError() noexcept override;

  /// The CUDA Driver API status code that triggered this error.
  [[nodiscard]] CUresult code() const noexcept { return _code; }

 private:
  CUresult _code{CUDA_SUCCESS};
};

/**
 * @brief Optional early warning while a local io_uring H2D transfer may still be in flight.
 *
 * Each physical copy reports its first recorded error while waiting for DMA to stop and at most
 * one escalation to a fatal error. Ordinary query progress (`CUDA_ERROR_NOT_READY`) is silent.
 * The device ordinal identifies the copy target. The code may describe earlier asynchronous work.
 *
 * This notification never authorizes buffer reuse or replaces terminal completion. If DMA cannot
 * be confirmed stopped, the request and close() may wait indefinitely. Monitor deadlines separately
 * since a blocked driver call cannot deliver a warning.
 *
 * Workers may invoke the callback concurrently. Only signal the owner (e.g. via an atomic flag).
 * Keep `user_data` alive through completion of close() or destruction of the context.
 */
struct CudaFaultCallback {
  /// Nonblocking notification on the worker thread. A null function disables notifications.
  void (*invoke)(int device_id, CUresult code, void* user_data) noexcept {nullptr};
  void* user_data{nullptr};  ///< Borrowed state forwarded to `invoke`.
};

/**
 * @brief Options of an `IoContext`, fixed for its lifetime.
 */
struct IoContextOptions {
  TransportPolicy transport{TransportPolicy::PREFER_IO_URING};  ///< transport selection policy
  IoUringOptions io_uring{};                                    ///< local io_uring settings
  HostStagingOptions host_staging{};                            ///< default host staging settings
  /// Optional caller-injected dynamic pinned host staging allocator bound exclusively to this
  /// `IoContext` (mutually exclusive with non-empty `host_staging`, `ReactorGroup::host_staging`,
  /// and `http->host_staging`).
  std::shared_ptr<HostStagingAllocator> host_staging_allocator{};
  /// Reactors per GPU; empty: `io_uring.num_reactors` reactors shared by all I/O.
  std::vector<ReactorGroup> reactor_groups{};
  /// Where blocking I/O runs; KvikIO's default I/O scheduler when unset.
  std::optional<stdexec::task_scheduler> scheduler{};
  /// Enable local file transport (`false` creates a remote-only context when `http` is set).
  bool enable_local{true};
  /// Optional remote HTTP/1.1 + S3 `io_uring` transport configuration.
  std::optional<HttpOptions> http{};
};

/**
 * @brief Options of `IoContext::read` and `IoContext::batch_read`.
 */
struct ReadOptions {
  IoPriority priority{IoPriority::AUTO};  ///< request queue priority
  /// Scheduler for blocking I/O (defaults to the context's scheduler; unused by non-blocking
  /// transports).
  std::optional<stdexec::task_scheduler> scheduler{};
  DirectIoPolicy direct_io{DirectIoPolicy::AUTO};  ///< direct I/O vs page-cache policy
  GdsPolicy gds{GdsPolicy::AUTO};                  ///< GPUDirect Storage policy
  /// CUDA stream for device transfers (null = legacy default stream; ignored for host-only I/O).
  /// Device transfers operate on the target GPU's primary CUDA context; named streams must belong
  /// to that primary context (mismatched/non-primary streams fail with
  /// `CudaError(CUDA_ERROR_INVALID_CONTEXT)` via `set_error`).
  /// `CU_STREAM_PER_THREAD` is not supported (throws `std::system_error(ENOTSUP)` synchronously;
  /// pass an explicit `CUstream`). Must remain valid and must not be in or change CUDA
  /// stream-capture state from `Operation::start()` until terminal completion (streams in active
  /// or invalidated capture state are rejected with `CudaError`).
  CUstream stream{nullptr};
  /// One target GPU for the whole request (ignored for host-only I/O). At start, -1 selects
  /// the device from the first nonempty device target. All other device buffers must be usable
  /// on that GPU and stream. Use separate requests for different target GPUs.
  int device_id{-1};
};

/**
 * @brief Options of `IoContext::write`.
 */
struct WriteOptions {
  IoPriority priority{IoPriority::AUTO};  ///< request queue priority
  /// Scheduler override for blocking transports (inherits context scheduler when unset).
  std::optional<stdexec::task_scheduler> scheduler{};
  DirectIoPolicy direct_io{DirectIoPolicy::AUTO};  ///< direct I/O vs page-cache policy
  GdsPolicy gds{GdsPolicy::AUTO};                  ///< GPUDirect Storage policy
  /// Follow the write with one `fdatasync` before reporting success.
  bool flush{false};
  /// CUDA stream for device transfers (same semantics as `ReadOptions::stream`).
  CUstream stream{nullptr};
  /// Source GPU device ID (-1 resolves from the device pointer; ignored for host-only I/O).
  int device_id{-1};
};

/// Lazy sender of the byte count of a read or a write.
using BytesSender = detail::BasicSender<std::size_t,
                                        detail::BytesRequestDesc,
                                        detail::bytes_inline_op_size,
                                        &detail::AsyncOp::start_bytes>;
/// Lazy sender of the end of a `close()` drain or a `flush()`.
using DoneSender = detail::BasicSender<void, std::monostate, 0, &detail::AsyncOp::start_done>;

/**
 * @brief Handle to an object opened by an `IoContext`.
 *
 * Cheap to copy; all copies refer to the same open. Bound to the `IoContext` that opened it:
 * passing an `IoObject` to a different `IoContext` throws `std::invalid_argument` (metadata
 * queries such as `size()`, `identity()`, and `path()` remain valid even after the owning context
 * closes).
 */
class KVIKIO_EXPORT IoObject {
 public:
  /// Construct an empty handle.
  IoObject() noexcept = default;

  /**
   * @brief The known length in bytes: the length at open for a read-only object, and the largest
   * end of a completed write for a writable one.
   */
  [[nodiscard]] std::size_t size() const noexcept;

  /// Whether the object was opened for writing.
  [[nodiscard]] bool writable() const noexcept;

  /**
   * @brief Opaque binary identity token captured at open (may contain NUL bytes; use `.size()`,
   * not C-string APIs). Empty if not reusable across opens (writable, weak/missing ETag, or empty).
   *
   * Valid while this `IoObject` (or any copy) lives: use for zero-copy lookup/hashing, and copy
   * into a `std::string` if a cache entry outlives the handle. For local read-only files this is an
   * open-time metadata snapshot (`device`, `inode`, `size`, `ctime`) — reads do not re-validate
   * against external in-place overwrites of the same inode.
   */
  [[nodiscard]] std::string_view identity() const noexcept;

  /// The normalized object path (for local files, with any `file:` URI scheme stripped and
  /// percent-decoded); empty for a default-constructed `IoObject`. Valid while this `IoObject`
  /// (or any copy) lives.
  [[nodiscard]] std::string_view path() const noexcept;

  /// Full strong RFC 7232 quoted ETag captured at open (e.g. `"abc123"`), or empty for local
  /// files, empty handles, or remote opens with a missing/weak/malformed ETag. Valid even after
  /// the owning context closes.
  [[nodiscard]] std::string_view etag() const noexcept;

  /// Number of read-only tail-stash bytes retained inside this handle (0 for local files and
  /// stashless remote handles). Valid even after the owning context closes.
  [[nodiscard]] std::size_t retained_bytes() const noexcept;

  /// Whether a host read of `[offset, offset + size)` can be served directly from this handle's
  /// in-memory tail stash without issuing a network request (`false` for local files or handles
  /// without a covering stash). Valid even after the owning context closes.
  [[nodiscard]] bool host_read_is_local(std::size_t offset, std::size_t size) const noexcept;

  /// Whether this handle names an opened object.
  explicit operator bool() const noexcept { return _impl != nullptr; }

 private:
  friend class IoContext;
  friend class detail::IoContextImpl;
  IoObject(std::shared_ptr<detail::ObjectImpl const> impl, std::uint64_t owner_id) noexcept;

  std::shared_ptr<detail::ObjectImpl const> _impl;
  std::uint64_t _owner_id{0};
};

/**
 * @brief One per-entry outcome delivered to `IoContext::resolve_footer_objects()`'s callback.
 *
 * Separates the long-lived handle `object` (always stashless: `retained_bytes() == 0`) from the
 * short-lived tail-probe payload lease `owner`/`footer` so dropping `owner` immediately returns
 * its reservation to the batch stash budget while keeping `object` valid. An already-delivered
 * `owner` lease keeps `footer` readable even after `IoContext::close()` or `~IoContext()`.
 */
struct FooterResolveResult {
  std::size_t index{0};                      ///< 0-based index in the caller's `paths` span
  std::string path{};                        ///< Original path string from `paths[index]`
  IoObject object{};                         ///< Opened handle (always stashless on success)
  std::shared_ptr<std::byte const> owner{};  ///< Stash-budget lease (may outlive `IoContext`)
  std::span<std::byte const> footer{};       ///< Tail bytes in `owner` (empty on HEAD / error)
  std::size_t window_lo{0};                  ///< Object byte offset of `footer[0]`
  std::exception_ptr error{};                ///< Non-null when this entry failed or was canceled
};

/**
 * @brief Context for the low-level asynchronous I/O API.
 *
 * Owns its transport resources (threads, rings, host staging). Thread-safe across concurrent calls;
 * serves any number of opened objects and multiple independent contexts may coexist.
 */
class KVIKIO_EXPORT IoContext {
 public:
  /**
   * @brief Select and start the transport.
   *
   * @param options Transport, reactor, staging, and scheduler configuration.
   * @throws std::invalid_argument for invalid options.
   * @throws std::system_error if the selected transport is unavailable (e.g. `EPERM`, `ENOSYS`, or
   * `ENOTSUP` when built without io_uring).
   * @throws NotImplementedError for options not yet implemented.
   */
  explicit IoContext(IoContextOptions options = {});

  /// Construct as above and report pending DMA faults via `on_cuda_fault` for all reads.
  IoContext(IoContextOptions options, CudaFaultCallback on_cuda_fault);

  /**
   * @brief Close the context and wait for all in-flight I/O and worker threads to drain.
   *
   * Wait can be indefinite if the kernel never confirms completion. Must not be called from this
   * context's worker threads or any inline completion callback (see file-level `@warning`).
   */
  ~IoContext();

  IoContext(IoContext const&)            = delete;
  IoContext& operator=(IoContext const&) = delete;
  IoContext(IoContext&&)                 = delete;
  IoContext& operator=(IoContext&&)      = delete;

  /// The transport the context selected.
  [[nodiscard]] TransportKind transport() const noexcept;

  /**
   * @brief Planned initial pinned host staging bytes across all enabled transports.
   *
   * With a dynamic allocator, usage can grow or fall to zero after workers start.
   *
   * Validates transport, staging, and reactor-group configuration without making any CUDA calls
   * or allocating any host staging memory.
   *
   * @throws std::invalid_argument for invalid transport, staging, or reactor-group options.
   * @throws NotImplementedError for transports not yet implemented (such as `POSIX_LIBCURL`).
   */
  [[nodiscard]] static std::size_t planned_host_staging_bytes(IoContextOptions const& options);

  /// Total pinned host staging bytes currently held by this context (0 for a host-only context).
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept;

  /// Snapshot of pinned host staging usage and idle/pressure reclaim telemetry for this context.
  /// For fixed staging pools, `held_bytes` and `peak_held_bytes` equal `host_staging_bytes()` and
  /// reclaim counters are 0.
  [[nodiscard]] HostStagingStats host_staging_stats() const noexcept;

  /**
   * @brief Best-effort non-blocking nudge to reclaim idle dynamic staging blocks immediately.
   *
   * Wakes sleeping reactors with dynamic staging so any currently idle partition returns its
   * cached blocks to the `HostStagingAllocator` immediately (bypassing both
   * `idle_reclaim_timeout()` and `pressure_idle_reclaim_timeout()`) while keeping HTTP/TLS
   * keep-alive connections and device-read capability intact. No-op for host-only, fixed-staging,
   * closed, or currently zero-held contexts.
   */
  void reclaim_idle_staging() noexcept;

  /// True while an explicit `reclaim_idle_staging()` request is still pending on any worker.
  [[nodiscard]] bool has_pending_staging_reclaim() const noexcept;

  /**
   * @brief Pure, side-effect-free query of whether this context's enabled transports claim @p path.
   *
   * Returns `true` for bare paths / `file:` URIs when `enable_local` is true, `s3://` URIs when
   * `http` is enabled with a non-null `authorizer`, and `http(s)://` URIs when `http` is enabled
   * (and built with `KvikIO_IO_URING_HTTP_SUPPORT`). Performs no I/O.
   */
  [[nodiscard]] bool supports(std::string_view path) const noexcept;

  /**
   * @brief Open a local regular file (bare path or strict `file:` URI) or remote object
   * (`s3://`, `http://`, `https://`) bound to this `IoContext`.
   *
   * Read-only local opens keep reading the original inode after path rename/replacement. Bare
   * paths are not percent-decoded; `file:` URIs require an absolute path, empty or `localhost`
   * authority, and percent-encoding for characters outside RFC 3986 path grammar. Remote opens
   * validate URI/options and either construct 0-RTT (when `OpenOptions::known_size` is set) or
   * issue a network `HEAD` or a suffix GET for `OpenHint::PARQUET_FOOTER_PROBE`.
   *
   * @throws std::logic_error if the context is closed or a blocking remote `open()` is called from
   * a reactor worker thread.
   * @throws std::invalid_argument for malformed paths or conflicting `OpenOptions`.
   * @throws std::system_error with open errno, `ENOTSUP` for disabled/unbuilt transports or
   * writable remote opens, or HTTP/network status errors.
   * @throws CredentialError when `s3://` has no authorizer or remote authorization fails.
   * @throws NotImplementedError for writable local opens or unimplemented URI schemes.
   */
  [[nodiscard]] IoObject open(std::string_view path, OpenOptions const& options = {});

  /**
   * @brief Read one contiguous slice of `object` (copies `slice` by value; rejects `host_chunks`).
   *
   * Exact read: completes with `slice.range.size`, throws `std::invalid_argument` if past `size()`,
   * and fails with `EIO` on post-open truncation. Empty ranges at or before `size()` return 0.
   */
  [[nodiscard]] BytesSender read(IoObject const& object,
                                 ReadSlice const& slice,
                                 ReadOptions const& options = {});

  /**
   * @brief Read several exact ranges of `object` at once, borrowing `slices` and `host_chunks`.
   *
   * Rejects rvalue non-`borrowed_range` containers at compile time. Any slice past `size()` throws
   * for the whole batch; an empty batch completes with 0. See `ReadyChunkCallback` and `ReadSlice`
   * for `on_chunk_ready` dual-target notification semantics, invocation order, and unified early
   * chunk-buffer reuse on local `io_uring` (host-only, device-only, and dual-target slices).
   */
  [[nodiscard]] BytesSender batch_read(IoObject const& object,
                                       std::span<ReadSlice const> slices,
                                       ReadOptions const& options        = {},
                                       ReadyChunkCallback on_chunk_ready = {});

  /// Reject rvalue owning containers whose `ReadSlice` storage would dangle before completion.
  template <std::ranges::contiguous_range Range>
  requires(!std::ranges::borrowed_range<Range> &&
           std::same_as<std::remove_cv_t<std::ranges::range_value_t<Range>>, ReadSlice>) BytesSender
    batch_read(IoObject const&, Range&&, ReadOptions const& = {}, ReadyChunkCallback = {}) = delete;

  /// Write one slice (copied by value) to a writable `object`.
  [[nodiscard]] BytesSender write(IoObject const& object,
                                  WriteSlice const& slice,
                                  WriteOptions const& options = {});

  /// Write non-overlapping `slices` (borrowed until completion) to a writable `object`.
  [[nodiscard]] BytesSender write(IoObject const& object,
                                  std::span<WriteSlice const> slices,
                                  WriteOptions const& options = {});

  /// Reject rvalue owning containers whose `WriteSlice` storage would dangle before completion.
  template <std::ranges::contiguous_range Range>
  requires(!std::ranges::borrowed_range<Range> &&
           std::same_as<std::remove_cv_t<std::ranges::range_value_t<Range>>, WriteSlice>)
    BytesSender write(IoObject const&, Range&&, WriteOptions const& = {}) = delete;

  /// Make every write completed before `start()` durable (`fdatasync`).
  [[nodiscard]] DoneSender flush(IoObject const& object);

  /**
   * @brief Best-effort asynchronous TCP/TLS connection warm-up for an S3 bucket.
   *
   * Accepts `s3://bucket`, `s3://bucket/`, or `s3://bucket/key` and dispatches non-blocking 0-key
   * `ListObjectsV2` requests across idle HTTP reactor slots, throttled per bucket by
   * half of `HttpOptions::conn_max_age` (60 s when age expiry is disabled). When enabled,
   * connections idle for at least half that age can be refreshed. Each reactor keeps its
   * most recently used idle connection available for demand reads. Silent no-op for
   * non-`s3://` URLs, disabled/unbuilt HTTP transports, or closed contexts; never throws.
   */
  void warmup(std::string_view bucket_url) noexcept;

  /**
   * @brief Stream S3 `ListObjectsV2` pages under @p bucket / @p prefix to @p sink.
   *
   * Clamps `page_size` to `[1, 1000]` (`0 -> 1000`), validates continuation tokens against missing
   * or cyclic pagination, and throws if `max_scanned` (default `HttpOptions::list_max_scanned`) is
   * exceeded rather than truncating silently. Stops early when @p sink returns `false`.
   * The sink runs on the calling thread. It may start `close()` asynchronously, but must not
   * wait for it or destroy the context because close waits for this call to return.
   *
   * @throws std::logic_error if the context is closed or called from any reactor worker thread.
   * @throws std::system_error with `ENOTSUP` if HTTP transport is disabled or not built, or HTTP /
   * transport status errors.
   * @throws std::invalid_argument for empty `bucket`, empty `sink`, `max_scanned == 0`, or S3
   * static-header policy violations.
   * @throws CredentialError if `HttpOptions::authorizer` is null or rejects `authorize_list()`.
   */
  void list_objects_paged(std::string_view bucket,
                          std::string_view prefix,
                          std::size_t page_size,
                          std::function<bool(ListObjectsV2Page const&)> const& sink,
                          std::optional<std::size_t> max_scanned = std::nullopt);

  /**
   * @brief Collect all S3 `ListObjectsV2` entries under @p bucket / @p prefix up to @p max_keys.
   *
   * Fails closed if the listing exceeds @p max_keys (default `HttpOptions::list_max_matches`) or
   * @p max_scanned (default `HttpOptions::list_max_scanned`).
   */
  [[nodiscard]] std::vector<ListEntry> list_objects(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size                  = 1000,
    std::optional<std::size_t> max_keys    = std::nullopt,
    std::optional<std::size_t> max_scanned = std::nullopt);

  /// Configured `HttpOptions::list_max_matches` cap, or `0` when HTTP transport is disabled.
  [[nodiscard]] std::size_t list_max_matches() const noexcept;

  /**
   * @brief Concurrently probe Parquet footers for a batch of remote paths and stream results.
   *
   * Serializes batches per context in FIFO order, bounds concurrent probes by
   * `HttpOptions::footer_resolve_max_inflight` and retained tail bytes by
   * `HttpOptions::footer_resolve_stash_budget`, and invokes @p on_result serially on the calling
   * thread in completion order exactly once per path. Supports both `s3://` and `http(s)://` URLs
   * with per-entry isolation for malformed paths or S3 static-header violations. Observes both
   * @p stop and `IoContext::close()`. Release delivered owners as you consume them. Retaining
   * all owners until this call returns can block admission of the next probe indefinitely.
   * The callback may start `close()` asynchronously, but must not wait for it or destroy the
   * context because close waits for this call to return.
   *
   * @throws std::logic_error if the context is closed, called from any reactor worker thread, or
   * called re-entrantly from inside any `resolve_footer_objects()` `on_result` callback.
   * @throws std::system_error with `ENOTSUP` if HTTP transport is disabled or not built.
   * @throws std::invalid_argument for empty `paths`, empty `on_result`, disabled batching
   * (`footer_resolve_max_inflight == 0`), or `footer_resolve_stash_budget < footer_probe_bytes`.
   */
  void resolve_footer_objects(std::span<std::string const> paths,
                              std::function<void(FooterResolveResult)> const& on_result,
                              std::stop_token stop = {});

  /// Bytes currently reserved in the batch footer-resolve stash budget (`0` when HTTP is disabled).
  [[nodiscard]] std::size_t footer_stash_reserved_bytes() const noexcept;

  /// High-water mark of bytes reserved in the batch footer-resolve stash budget (`0` when HTTP is
  /// disabled).
  [[nodiscard]] std::size_t footer_stash_reserved_peak_bytes() const noexcept;

  /// Cumulative HTTP transport statistics aggregated across all HTTP reactors (zeroed when HTTP
  /// transport is disabled or not built).
  [[nodiscard]] HttpTransportStats http_stats() const noexcept;

  /**
   * @brief Stop accepting new requests, cancel unstarted work, and drain accepted in-flight I/O.
   *
   * Admission closes at `start()`. Subsequent opens and I/O calls throw `std::logic_error`.
   * `close()` is idempotent and cannot be cancelled. Once a worker observes shutdown it starts
   * no new reads, retries, short-read continuations or device copies. It drains accepted kernel
   * reads and already launched copies. A completed host range remains valid even if its pending
   * device copy is cancelled. Errors take priority over cancellation. If the kernel or CUDA never
   * confirms that buffer access has stopped, the read and `close()` may remain pending
   * indefinitely. OS thread `join()` completes in `~IoContext()`. See file-level `@warning` for
   * inline callbacks.
   */
  [[nodiscard]] DoneSender close();

 private:
  friend struct detail::IoContextAccess;
  std::unique_ptr<detail::IoContextImpl> _impl;
};

}  // namespace kvikio::experimental
