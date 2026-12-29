/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <utility>

#include <kvikio/experimental/detail/async.hpp>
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

  [[nodiscard]] TransportKind transport_kind() const noexcept { return _transport_kind; }
  [[nodiscard]] std::size_t host_staging_bytes() const noexcept
  {
    return _transport != nullptr ? _transport->host_staging_bytes() : 0;
  }
  [[nodiscard]] IoObject open(std::string_view path, OpenOptions const& options);
  [[nodiscard]] BytesRequestDesc read(IoObject const& object,
                                      std::span<ReadSlice const> slices,
                                      bool copy_single_slice,
                                      ReadOptions const& options,
                                      ReadyChunkCallback on_chunk_ready = {});
  [[nodiscard]] SourceRef close();

  [[nodiscard]] std::shared_ptr<ObjectImpl const> const& object_of(IoObject const& object) const;
  void check_open() const;

  [[nodiscard]] Transport* get_transport() noexcept { return _transport.get(); }

 private:
  std::uint64_t _id{0};
  IoContextOptions _options;
  TransportKind _transport_kind{TransportKind::IO_URING};
  CloseState* _close{nullptr};  ///< one reference held by the context
  std::unique_ptr<Transport> _transport;
};

/// White-box access to a context's internals, for tests.
struct IoContextAccess {
  [[nodiscard]] static IoContextImpl& impl(IoContext& context);
};

}  // namespace kvikio::experimental::detail
