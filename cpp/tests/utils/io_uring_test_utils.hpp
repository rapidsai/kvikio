/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// White-box helpers that include KvikIO's internal io_uring headers (`cpp/src`).

#include <cstdint>
#include <stdexcept>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_context_impl.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "io_test_utils.hpp"

namespace kvikio::test {

[[nodiscard]] inline kvikio::experimental::detail::IoUringTransport& io_uring_of(
  kvikio::experimental::IoContext& context)
{
  auto* transport = kvikio::experimental::detail::IoContextAccess::impl(context).get_transport();
  auto* io_uring  = dynamic_cast<kvikio::experimental::detail::IoUringTransport*>(transport);
  if (io_uring == nullptr) throw std::logic_error("not an io_uring context");
  return *io_uring;
}

template <class Gauge>
[[nodiscard]] std::uint64_t sum_gauges(kvikio::experimental::IoContext& context, Gauge gauge)
{
  std::uint64_t total = 0;
  for (auto const& reactor : io_uring_of(context).reactors()) {
    total += gauge(reactor->take_gauges());
  }
  return total;
}

}  // namespace kvikio::test
