/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cerrno>
#include <cstdint>
#include <cstring>

#include <gtest/gtest.h>
#include <stdexec/execution.hpp>

#ifdef KVIKIO_IO_URING_FOUND
#include <liburing.h>
#endif

#include <kvikio/detail/utils.hpp>
#include <kvikio/version_config.hpp>

#ifndef KVIKIO_EXPERIMENTAL_IO_FOUND
#error "KVIKIO_EXPERIMENTAL_IO_FOUND must be defined when experimental I/O is enabled"
#endif

TEST(IoExperimentalBuildTest, stdexec_and_compile_definitions_are_wired)
{
  auto const result = stdexec::sync_wait(stdexec::just(42));
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(std::get<0>(*result), 42);
}

#ifdef KVIKIO_IO_URING_FOUND
TEST(IoExperimentalBuildTest, io_uring_setup_and_liburing_2_3_syscalls_work)
{
  io_uring ring{};
  int const init_rc = io_uring_queue_init(8, &ring, 0);
  if (init_rc < 0) {
    int const err = -init_rc;
    if (err == EPERM || err == EACCES || err == ENOSYS) {
      GTEST_SKIP() << "io_uring_setup is not allowed here: " << std::strerror(err);
    }
    FAIL() << "io_uring_queue_init failed: " << std::strerror(err) << " (errno=" << err << ")";
  }
  kvikio::detail::ScopeExit exit_ring([&] { io_uring_queue_exit(&ring); });

  io_uring_sqe* const sqe = io_uring_get_sqe(&ring);
  ASSERT_NE(sqe, nullptr);
  constexpr std::uint64_t tag = 0x1234ULL;
  io_uring_prep_nop(sqe);
  io_uring_sqe_set_data64(sqe, tag);

  int const submit_rc = io_uring_submit_and_wait(&ring, 1);
  ASSERT_GE(submit_rc, 1) << std::strerror(-submit_rc);

  io_uring_cqe* cqe = nullptr;
  int const wait_rc = io_uring_wait_cqe(&ring, &cqe);
  ASSERT_EQ(wait_rc, 0) << std::strerror(-wait_rc);
  ASSERT_NE(cqe, nullptr);
  EXPECT_EQ(cqe->res, 0);
  EXPECT_EQ(io_uring_cqe_get_data64(cqe), tag);
  io_uring_cqe_seen(&ring, cqe);

  // Exercise the two liburing >= 2.3 symbols required by the reactor (io_uring_get_events and
  // io_uring_register_sync_cancel) and confirm io_uring_register is not blocked by seccomp.
  int const events_rc = io_uring_get_events(&ring);
  EXPECT_TRUE(events_rc == 0 || events_rc == -EINTR) << std::strerror(-events_rc);

  io_uring_sync_cancel_reg cancel{};
  cancel.fd           = -1;
  cancel.flags        = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
  int const cancel_rc = io_uring_register_sync_cancel(&ring, &cancel);
  EXPECT_NE(cancel_rc, -EPERM);
  EXPECT_NE(cancel_rc, -EACCES);
  EXPECT_NE(cancel_rc, -ENOSYS);
}
#endif
