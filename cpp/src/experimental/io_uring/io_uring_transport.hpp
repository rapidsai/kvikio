/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <cuda.h>

#include <kvikio/experimental/io_types.hpp>

#include "experimental/io_uring/dynamic_staging.hpp"
#include "experimental/io_uring/host_staging.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

class IoUringReactor;

/// Probe io_uring availability (caching only success); returns 0 or errno.
[[nodiscard]] int probe_io_uring() noexcept;

/// Actionable diagnostic hint for an io_uring_setup failure with errno @p errc.
[[nodiscard]] std::string io_uring_probe_error_hint(int errc);

/// Local io_uring transport backed by a flat or per-GPU grouped pool of reactors.
class IoUringTransport final : public Transport {
 public:
  IoUringTransport(IoUringOptions const& io_uring,
                   HostStagingOptions const& host_staging,
                   std::span<ReactorGroup const> reactor_groups,
                   std::shared_ptr<HostStagingAllocator> host_staging_allocator,
                   CudaFaultCallback on_cuda_fault,
                   WorkerExitListener* on_exit);
  ~IoUringTransport() override;

  IoUringTransport(IoUringTransport const&)            = delete;
  IoUringTransport& operator=(IoUringTransport const&) = delete;

  [[nodiscard]] bool accepts(ObjectImpl const& object) const noexcept override;
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept override;
  [[nodiscard]] bool supports_reads() const noexcept override
  {
    return !_all_read_reactors.empty();
  }
  [[nodiscard]] bool supports_device_reads(int device_id = -1) const noexcept override;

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

  /// The reactors, for white-box tests.
  [[nodiscard]] std::span<std::unique_ptr<IoUringReactor> const> reactors() const noexcept
  {
    return _reactors;
  }

 private:
  struct GroupState {
    int device_id{-1};
    std::size_t read_begin{0};
    std::size_t read_count{0};
    std::size_t write_begin{0};
    std::size_t write_count{0};
    bool has_staging{false};
    alignas(64) std::atomic<std::size_t> next_read{0};
  };

  IoUringOptions _options;
  // Destruction order invariant: `_reactors` are stopped, joined, and destroyed before
  // `_staging_pools` and `_dynamic_domains` (CUDA host registrations & allocators).
  std::vector<HostStagingPool> _staging_pools;
  std::vector<std::unique_ptr<DynamicStagingDomain>> _dynamic_domains;
  std::unique_ptr<GroupState[]> _groups;
  std::size_t _num_groups{0};
  std::vector<std::unique_ptr<IoUringReactor>> _reactors;
  std::vector<IoUringReactor*> _all_read_reactors;
  std::vector<IoUringReactor*> _staged_read_reactors;
  std::size_t _host_staging_bytes{0};
  /// Dedicated cache line avoids false sharing when threads submit concurrently across GPUs.
  alignas(64) std::atomic<std::size_t> _next_host{0};
};

}  // namespace kvikio::experimental::detail
