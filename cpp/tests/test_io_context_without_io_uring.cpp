/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The low-level I/O API in a build without the io_uring transport (KvikIO_IO_URING_SUPPORT=OFF).

#include <system_error>

#include <gtest/gtest.h>

#include <kvikio/experimental/io_context.hpp>

namespace kx = kvikio::experimental;

TEST(IoContextWithoutIoUringTest, io_uring_selections_report_that_io_uring_was_not_built)
{
  for (auto const selection :
       {kx::TransportPolicy::PREFER_IO_URING, kx::TransportPolicy::IO_URING}) {
    kx::IoContextOptions options;
    options.transport = selection;
    try {
      kx::IoContext context{options};
      ADD_FAILURE() << "the context was constructed";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::not_supported) << e.what();
    }
  }
}

TEST(IoContextWithoutIoUringTest, posix_libcurl_is_not_implemented_yet)
{
  kx::IoContextOptions options;
  options.transport = kx::TransportPolicy::POSIX_LIBCURL;
  EXPECT_THROW(kx::IoContext{options}, kx::NotImplementedError);
}

TEST(IoContextWithoutIoUringTest, http_option_reports_not_supported_without_io_uring)
{
  kx::IoContextOptions options;
  options.enable_local = false;
  options.http         = kx::HttpOptions{};
  try {
    kx::IoContext context{options};
    ADD_FAILURE() << "the context was constructed";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), std::errc::not_supported) << e.what();
  }
}
