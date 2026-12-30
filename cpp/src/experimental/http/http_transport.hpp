/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
#include <stop_token>
#include <string_view>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "experimental/http/http_reactor.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

/// Remote HTTP/1.1 + TLS + S3 `io_uring` transport backed by a pool of `http::HttpReactor`s.
class HttpTransport final : public Transport {
 public:
  HttpTransport(HttpOptions options,
                http::http_pool_placement placement,
                WorkerExitListener* on_exit,
                std::stop_token close_stop);
  ~HttpTransport() override;

  HttpTransport(HttpTransport const&)            = delete;
  HttpTransport& operator=(HttpTransport const&) = delete;

  [[nodiscard]] bool accepts(ObjectImpl const& object) const noexcept override;
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept override { return 0; }
  [[nodiscard]] bool supports_reads() const noexcept override { return !_reactors.empty(); }
  [[nodiscard]] bool supports_device_reads(int device_id = -1) const noexcept override
  {
    (void)device_id;
    return false;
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
  void request_stop() noexcept override;
  void join() noexcept override;
  [[nodiscard]] bool on_worker_thread() const noexcept override;

  /// Aggregated transport statistics across all HTTP reactors.
  [[nodiscard]] HttpTransportStats stats() const noexcept;

  /// The HTTP reactors, for white-box tests.
  [[nodiscard]] std::span<std::unique_ptr<http::HttpReactor> const> reactors() const noexcept
  {
    return _reactors;
  }

 private:
  void run_control_blocking(std::shared_ptr<http::HttpControlJob> const& job);
  [[nodiscard]] http::HttpReactor* pick_control_reactor() noexcept;

  HttpOptions _options;
  http::http_pool_placement _placement;
  std::stop_token _close_stop;
  // Destruction order invariant: `_reactors` are stopped, joined, and destroyed BEFORE `_services`
  // (DNS resolver thread + OpenSSL TLS provider).
  std::unique_ptr<net::shared_services> _services;
  std::vector<std::unique_ptr<http::HttpReactor>> _reactors;
  alignas(64) std::atomic<std::size_t> _next_reactor{0};
  alignas(64) std::atomic<std::size_t> _next_control_reactor{0};
};

/// Create and start an `HttpTransport` with explicit placement and close stop-token wiring.
[[nodiscard]] std::unique_ptr<Transport> make_http_transport(
  HttpOptions const& options,
  http::http_pool_placement const& placement,
  WorkerExitListener* on_exit,
  std::stop_token close_stop);

}  // namespace kvikio::experimental::detail
