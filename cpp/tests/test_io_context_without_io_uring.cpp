/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The low-level I/O API in a build without the io_uring transport (KvikIO_IO_URING_SUPPORT=OFF).

#include <atomic>
#include <system_error>

#include <gtest/gtest.h>

#include <kvikio/experimental/io_context.hpp>

namespace kx = kvikio::experimental;

namespace {

template <typename MemberFn>
[[nodiscard]] bool member_symbol_linked(MemberFn fn) noexcept
{
  // Store through a volatile slot so the optimizer cannot fold away the symbol reference against
  // `libkvikio.so` in Release (`-O3`) builds.
  MemberFn volatile slot  = fn;
  MemberFn const readback = slot;
  std::atomic<bool> ok{readback != nullptr};
  return ok.load(std::memory_order_relaxed);
}

}  // namespace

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
    (void)kx::IoContext::planned_host_staging_bytes(options);
    ADD_FAILURE() << "planned_host_staging_bytes succeeded without io_uring HTTP support";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), std::errc::not_supported) << e.what();
  }
  try {
    kx::IoContext context{options};
    ADD_FAILURE() << "the context was constructed";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), std::errc::not_supported) << e.what();
  }

  // Verify all 8 HTTP control-plane public methods remain exported and linkable across libkvikio.so
  // in `KvikIO_IO_URING_SUPPORT=OFF` builds.
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::warmup));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::list_objects_paged));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::list_objects));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::list_max_matches));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::resolve_footer_objects));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::footer_stash_reserved_bytes));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::footer_stash_reserved_peak_bytes));
  EXPECT_TRUE(member_symbol_linked(&kx::IoContext::http_stats));
}
