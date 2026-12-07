/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <future>
#include <string>
#include <tuple>
#include <utility>

#include <gtest/gtest.h>

#include <kvikio/error.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/file_handle.hpp>

#include "utils/utils.hpp"

namespace {
using namespace std::chrono_literals;
using buffer = std::array<std::byte, 4>;
constexpr buffer expected{std::byte{1}, std::byte{2}, std::byte{3}, std::byte{4}};

class ExperimentalRead : public ::testing::Test {
 protected:
  void SetUp() override
  {
    std::ofstream file{path, std::ios::binary};
    file.write(reinterpret_cast<char const*>(expected.data()), expected.size());
    ASSERT_TRUE(file.good());
  }

  kvikio::test::TempDir temp;
  std::string const path = (temp.path() / "read.bin").string();
};

TEST_F(ExperimentalRead, ContextSubmitsEagerlyWithDefaultAndOverridePools)
{
  kvikio::FileHandle file{path, "r", kvikio::FileHandle::m644, kvikio::CompatMode::ON};
  kvikio::ThreadPool default_pool{1};
  kvikio::ThreadPool override_pool{1};
  kvikio::experimental::io_context context{default_pool};
  buffer a{};
  buffer b{};
  default_pool.pause();
  override_pool.pause();
  auto first = context.read({file.fd(), a});
  EXPECT_EQ(default_pool.get_tasks_queued(), 1);
  EXPECT_EQ(override_pool.get_tasks_queued(), 0);
  auto second = context.read({file.fd(), b}, {.pool = &override_pool});
  EXPECT_EQ(default_pool.get_tasks_queued(), 1);
  EXPECT_EQ(override_pool.get_tasks_queued(), 1);
  default_pool.unpause();
  override_pool.unpause();

  auto a_result = stdexec::sync_wait(std::move(first));
  auto b_result = stdexec::sync_wait(std::move(second));
  ASSERT_TRUE(a_result);
  ASSERT_TRUE(b_result);
  EXPECT_EQ(std::get<0>(*a_result), a.size());
  EXPECT_EQ(std::get<0>(*b_result), b.size());
  EXPECT_EQ(a, expected);
  EXPECT_EQ(b, expected);
}

TEST_F(ExperimentalRead, PreadUsesCallerPoolAndPropagatesReadErrors)
{
  kvikio::FileHandle file{path, "r", kvikio::FileHandle::m644, kvikio::CompatMode::ON};
  kvikio::ThreadPool pool{1};
  buffer a{};
  pool.pause();
  auto result = file.pread(a.data(), a.size(), 0, a.size(), 0, false, &pool);
  EXPECT_EQ(pool.get_tasks_queued(), 1);
  EXPECT_EQ(result.wait_for(0s), std::future_status::timeout);
  pool.unpause();
  EXPECT_EQ(result.get(), a.size());
  EXPECT_EQ(a, expected);

  auto short_read = file.pread(a.data(), a.size(), 1, a.size(), 0, false, &pool);
  EXPECT_THROW(short_read.get(), kvikio::CUfileException);
}

TEST_F(ExperimentalRead, PurgedPreadBecomesBrokenPromise)
{
  kvikio::FileHandle file{path, "r", kvikio::FileHandle::m644, kvikio::CompatMode::ON};
  kvikio::ThreadPool pool{1};
  buffer a{};
  pool.pause();
  auto result = file.pread(a.data(), a.size(), 0, a.size(), 0, false, &pool);
  pool.purge();
  pool.unpause();
  ASSERT_EQ(result.wait_for(1s), std::future_status::ready);
  try {
    (void)result.get();
    ADD_FAILURE() << "Purged read returned successfully";
  } catch (std::future_error const& error) {
    EXPECT_EQ(error.code(), std::make_error_code(std::future_errc::broken_promise));
  }
  EXPECT_EQ(a, buffer{});
  EXPECT_EQ(file.pread(a.data(), a.size(), 0, a.size(), 0, false, &pool).get(), a.size());
  EXPECT_EQ(a, expected);
}
}  // namespace
