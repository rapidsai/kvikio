/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <kvikio/experimental/io_types.hpp>

#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

class IoUringReactor;

/// Probe io_uring availability (caching only success); returns 0 or errno.
[[nodiscard]] int probe_io_uring() noexcept;

/// Actionable diagnostic hint for an io_uring_setup failure with errno @p errc.
[[nodiscard]] std::string io_uring_probe_error_hint(int errc);

/// Local io_uring transport backed by a pool of reactors.
class IoUringTransport final : public Transport {
 public:
  IoUringTransport(IoUringOptions const& options, WorkerExitListener* on_exit);
  ~IoUringTransport() override;

  IoUringTransport(IoUringTransport const&)            = delete;
  IoUringTransport& operator=(IoUringTransport const&) = delete;

  [[nodiscard]] bool accepts(ObjectImpl const& object) const noexcept override;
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
              bool has_device_target = false) noexcept override;
  void wake() noexcept override;
  void request_stop() noexcept override;
  void join() noexcept override;
  [[nodiscard]] bool on_worker_thread() const noexcept override;

  /// The reactors, for white-box tests.
  [[nodiscard]] std::span<std::unique_ptr<IoUringReactor> const> reactors() const noexcept
  {
    return _reactors;
  }

 private:
  IoUringOptions _options;
  std::vector<std::unique_ptr<IoUringReactor>> _reactors;
  /// Dedicated cache line avoids false sharing when threads submit concurrently across GPUs.
  alignas(64) std::atomic<std::size_t> _next{0};
};

}  // namespace kvikio::experimental::detail
