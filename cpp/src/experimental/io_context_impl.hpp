/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <kvikio/experimental/detail/async.hpp>
#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "experimental/object.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

class CloseState;

class IoContextImpl {
 public:
  IoContextImpl(IoContextOptions options, CudaFaultCallback on_cuda_fault);
  ~IoContextImpl();

  [[nodiscard]] static IoObject make_object(std::shared_ptr<ObjectImpl const> impl,
                                            std::uint64_t owner_id) noexcept
  {
    return IoObject{std::move(impl), owner_id};
  }

  [[nodiscard]] TransportKind transport_kind() const noexcept { return _transport_kind; }
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept
  {
    if (_options.host_staging_allocator != nullptr) {
      return _options.host_staging_allocator->held_bytes();
    }
    std::size_t total = 0;
    if (_local_transport != nullptr) { total += _local_transport->host_staging_bytes(); }
    if (_remote_transport != nullptr) { total += _remote_transport->host_staging_bytes(); }
    return total;
  }
  [[nodiscard]] HostStagingStats host_staging_stats() const noexcept
  {
    if (_options.host_staging_allocator != nullptr) {
      return _options.host_staging_allocator->staging_stats();
    }
    auto const fixed = host_staging_bytes();
    return HostStagingStats{.held_bytes = fixed, .peak_held_bytes = fixed};
  }
  void reclaim_idle_staging() noexcept;
  [[nodiscard]] bool has_pending_staging_reclaim() const noexcept;
  [[nodiscard]] bool supports(std::string_view path) const noexcept;
  [[nodiscard]] IoObject open(std::string_view path, OpenOptions const& options);
  [[nodiscard]] BytesRequestDesc read(IoObject const& object,
                                      std::span<ReadSlice const> slices,
                                      bool copy_single_slice,
                                      ReadOptions const& options,
                                      ReadyChunkCallback on_chunk_ready = {});
  [[nodiscard]] SourceRef close();

  void warmup(std::string_view bucket_url) noexcept;
  void list_objects_paged(std::string_view bucket,
                          std::string_view prefix,
                          std::size_t page_size,
                          std::function<bool(ListObjectsV2Page const&)> const& sink,
                          std::optional<std::size_t> max_scanned = std::nullopt);
  [[nodiscard]] std::vector<ListEntry> list_objects(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size                  = 1000,
    std::optional<std::size_t> max_keys    = std::nullopt,
    std::optional<std::size_t> max_scanned = std::nullopt);
  [[nodiscard]] std::size_t list_max_matches() const noexcept;
  void resolve_footer_objects(std::span<std::string const> paths,
                              std::function<void(FooterResolveResult)> const& on_result,
                              std::stop_token stop = {});
  [[nodiscard]] std::size_t footer_stash_reserved_bytes() const noexcept;
  [[nodiscard]] std::size_t footer_stash_reserved_peak_bytes() const noexcept;
  [[nodiscard]] HttpTransportStats http_stats() const noexcept;

  [[nodiscard]] std::shared_ptr<ObjectImpl const> const& object_of(IoObject const& object) const;
  [[nodiscard]] Transport& transport_for(ObjectImpl const& impl) const;
  void check_open() const;

  [[nodiscard]] Transport* get_transport() noexcept { return _local_transport.get(); }
  [[nodiscard]] Transport* get_remote_transport() noexcept { return _remote_transport.get(); }

 private:
  std::uint64_t _id{0};
  IoContextOptions _options;
  TransportKind _transport_kind{TransportKind::IO_URING};
  CloseState* _close{nullptr};  ///< one reference held by the context
  std::unique_ptr<Transport> _local_transport;
  std::unique_ptr<Transport> _remote_transport;
};

/// White-box access to a context's internals, for tests.
struct IoContextAccess {
  [[nodiscard]] static IoContextImpl& impl(IoContext& context);
};

}  // namespace kvikio::experimental::detail
