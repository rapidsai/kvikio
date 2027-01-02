/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "experimental/http/http_reactor.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/io_uring/dynamic_staging.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

namespace http {
class FooterBudget;
}  // namespace http

/// Remote HTTP/1.1 + TLS + S3 `io_uring` transport backed by a pool of `http::HttpReactor`s.
class HttpTransport final : public Transport {
 public:
  HttpTransport(HttpOptions options,
                http::http_pool_placement placement,
                std::shared_ptr<HostStagingAllocator> host_staging_allocator,
                CudaFaultCallback on_cuda_fault,
                WorkerExitListener* on_exit,
                std::stop_token close_stop);
  ~HttpTransport() override;

  HttpTransport(HttpTransport const&)            = delete;
  HttpTransport& operator=(HttpTransport const&) = delete;

  [[nodiscard]] bool accepts(ObjectImpl const& object) const noexcept override;
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept override
  {
    return _dynamic_staging != nullptr ? _dynamic_staging->held_bytes() : _staging.total_bytes();
  }
  [[nodiscard]] bool supports_reads() const noexcept override { return !_reactors.empty(); }
  [[nodiscard]] bool supports_device_reads(int device_id = -1) const noexcept override
  {
    (void)device_id;
    return !_reactors.empty() && (!_staging.empty() || _dynamic_staging != nullptr);
  }
  [[nodiscard]] std::size_t max_contiguous_read_op_bytes() const noexcept override
  {
    return std::numeric_limits<std::size_t>::max();
  }
  void validate_read_direct_io(DirectIoPolicy policy) const override;

  [[nodiscard]] std::shared_ptr<ObjectImpl const> open(std::string_view path,
                                                       OpenOptions const& options) override;
  void submit(RequestCore& owner,
              ObjectImpl const& object,
              SliceObserver* observer,
              std::span<ReadSlice const> slices,
              std::size_t total_bytes,
              std::size_t non_empty_slices,
              IoPriority priority,
              std::span<RequestNode> inline_nodes,
              int device_id          = -1,
              CUstream stream        = nullptr,
              bool has_device_target = false) override;
  void wake() noexcept override;
  void reclaim_idle_staging() noexcept override;
  [[nodiscard]] bool has_pending_staging_reclaim() const noexcept override;
  void request_stop() noexcept override;
  void join() noexcept override;
  [[nodiscard]] bool on_worker_thread() const noexcept override;

  /// Best-effort asynchronous connection warm-up for an `s3://` bucket (never throws).
  void warmup(std::string_view bucket_url) noexcept;

  /// Stream S3 `ListObjectsV2` pages under @p bucket / @p prefix to @p sink.
  void list_objects_paged(std::string_view bucket,
                          std::string_view prefix,
                          std::size_t page_size,
                          std::function<bool(ListObjectsV2Page const&)> const& sink,
                          std::optional<std::size_t> max_scanned = std::nullopt);

  /// Collect S3 `ListObjectsV2` entries under @p bucket / @p prefix up to @p max_keys.
  [[nodiscard]] std::vector<ListEntry> list_objects(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size                  = 1000,
    std::optional<std::size_t> max_keys    = std::nullopt,
    std::optional<std::size_t> max_scanned = std::nullopt);

  /// Configured `HttpOptions::list_max_matches` cap.
  [[nodiscard]] std::size_t list_max_matches() const noexcept { return _options.list_max_matches; }

  /// Concurrently probe Parquet footers for a batch of remote paths and stream results.
  void resolve_footer_objects(std::uint64_t owner_id,
                              std::span<std::string const> paths,
                              std::function<void(FooterResolveResult)> const& on_result,
                              std::stop_token stop = {});

  /// Current bytes reserved in the batch footer-resolve stash budget.
  [[nodiscard]] std::size_t footer_stash_reserved_bytes() const noexcept;

  /// Peak bytes reserved in the batch footer-resolve stash budget.
  [[nodiscard]] std::size_t footer_stash_reserved_peak_bytes() const noexcept;

  /// Aggregated transport statistics across all HTTP reactors.
  [[nodiscard]] HttpTransportStats stats() const noexcept;

  /// The HTTP reactors, for white-box tests.
  [[nodiscard]] std::span<std::unique_ptr<http::HttpReactor> const> reactors() const noexcept
  {
    return _reactors;
  }

  [[nodiscard]] std::size_t queued_batches_for_testing()
  {
    std::lock_guard lock{_footer_resolve_mutex};
    return _footer_resolve_queue.size();
  }

  [[nodiscard]] std::size_t warm_bucket_count_for_testing()
  {
    std::lock_guard lock{_warm_mtx};
    return _last_warm.size();
  }

 private:
  void run_control_blocking(std::shared_ptr<http::HttpControlJob> const& job);
  [[nodiscard]] http::HttpReactor* pick_control_reactor() noexcept;
  [[nodiscard]] std::size_t effective_footer_resolve_max_inflight() const noexcept;
  [[nodiscard]] bool should_warn_weak_etag(std::string_view raw_etag,
                                           std::string_view redacted_path) noexcept;

  HttpOptions _options;
  http::http_pool_placement _placement;
  CudaFaultCallback _on_cuda_fault{};
  std::stop_token _close_stop;
  // Destruction order invariant: `_reactors` are stopped, joined, and destroyed BEFORE `_services`
  // (DNS resolver thread + OpenSSL TLS provider) and BEFORE `_staging` / `_dynamic_staging`
  // (pinned host blocks that reactors may DMA from).
  HostStagingPool _staging;
  std::unique_ptr<DynamicStagingDomain> _dynamic_staging;
  std::unique_ptr<net::shared_services> _services;
  std::vector<std::unique_ptr<http::HttpReactor>> _reactors;
  std::shared_ptr<http::FooterBudget> _footer_budget;
  alignas(64) std::atomic<std::size_t> _next_reactor{0};
  alignas(64) std::atomic<std::size_t> _next_control_reactor{0};

  // Per-context FIFO serialization for `resolve_footer_objects()` (control-plane only).
  std::mutex _footer_resolve_mutex;
  std::condition_variable_any _footer_resolve_cv;
  std::deque<std::uint64_t> _footer_resolve_queue;
  std::uint64_t _footer_resolve_next_ticket{1};
  bool _footer_resolve_active{false};

  // Per-bucket warmup throttle state (control-plane only).
  std::mutex _warm_mtx;
  std::unordered_map<std::string, std::chrono::steady_clock::time_point> _last_warm;

  // Per-context warn-once tracking for weak/malformed ETags (cold path only).
  std::mutex _weak_etag_mtx;
  std::unordered_set<std::string> _warned_weak_etag_paths;
};

/// Create and start an `HttpTransport` with explicit placement and close stop-token wiring.
[[nodiscard]] std::unique_ptr<Transport> make_http_transport(
  HttpOptions const& options,
  http::http_pool_placement const& placement,
  std::shared_ptr<HostStagingAllocator> host_staging_allocator,
  CudaFaultCallback on_cuda_fault,
  WorkerExitListener* on_exit,
  std::stop_token close_stop);

}  // namespace kvikio::experimental::detail
