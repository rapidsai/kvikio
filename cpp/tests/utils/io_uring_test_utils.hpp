/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// White-box helpers that include KvikIO's internal io_uring headers (`cpp/src`).

#include <fcntl.h>

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_context_impl.hpp"
#include "experimental/io_uring/io_uring_reactor.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/io_uring/io_uring_transport.hpp"
#include "experimental/local_file.hpp"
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

/// Whether @p path can be reopened with `O_DIRECT` through `/proc/self/fd`.
[[nodiscard]] inline bool file_supports_odirect_proc_reopen(std::string const& path) noexcept
{
  kvikio::experimental::detail::FileDescriptor buffered{
    ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
  if (!buffered) return false;
  char proc_path[64];
  int const len = std::snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", buffered.get());
  if (len <= 0 || static_cast<std::size_t>(len) >= sizeof(proc_path)) return false;
  kvikio::experimental::detail::FileDescriptor reopened{
    ::open(proc_path, O_RDONLY | O_DIRECT | O_CLOEXEC | O_NONBLOCK)};
  return static_cast<bool>(reopened);
}

/// Whether `LocalFile`'s reopen sequence (`procfs`, falling back to @p path on `ENOENT`) obtains
/// an `O_DIRECT` descriptor for @p path.
[[nodiscard]] inline bool file_supports_odirect_open(std::string const& path) noexcept
{
  kvikio::experimental::detail::FileDescriptor buffered{
    ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
  if (!buffered) return false;
  char proc_path[64];
  int const len = std::snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", buffered.get());
  if (len > 0 && static_cast<std::size_t>(len) < sizeof(proc_path)) {
    kvikio::experimental::detail::FileDescriptor reopened{
      ::open(proc_path, O_RDONLY | O_DIRECT | O_CLOEXEC | O_NONBLOCK)};
    if (reopened || errno != ENOENT) return static_cast<bool>(reopened);
  }
  kvikio::experimental::detail::FileDescriptor direct{
    ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC | O_NONBLOCK)};
  return static_cast<bool>(direct);
}

}  // namespace kvikio::test
