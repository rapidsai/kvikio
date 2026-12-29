/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "child_process.hpp"

#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

extern char** environ;

namespace kvikio::test {

bool in_child_process()
{
  auto const* value = std::getenv("KVIKIO_TEST_CHILD");
  return value != nullptr && std::string_view{value} == "1";
}

int run_current_test_in_child(std::vector<std::string> const& env, std::chrono::seconds timeout)
{
  auto const* info = ::testing::UnitTest::GetInstance()->current_test_info();
  std::string const filter =
    std::string{"--gtest_filter="} + info->test_suite_name() + "." + info->name();
  std::string const exe = "/proc/self/exe";
  std::vector<char*> argv{
    const_cast<char*>(exe.c_str()), const_cast<char*>(filter.c_str()), nullptr};

  std::vector<std::string> entries{"KVIKIO_TEST_CHILD=1"};
  for (auto const& entry : env) {
    entries.push_back(entry);
  }
  for (char** e = environ; *e != nullptr; ++e) {
    std::string_view const existing{*e};
    auto const name = existing.substr(0, existing.find('=') + 1);
    if (name == "GTEST_TOTAL_SHARDS=" || name == "GTEST_SHARD_INDEX=" ||
        name == "GTEST_SHARD_STATUS_FILE=") {
      continue;
    }
    bool overridden = false;
    for (auto const& entry : entries) {
      if (std::string_view{entry}.starts_with(name)) { overridden = true; }
    }
    if (!overridden) { entries.emplace_back(existing); }
  }
  std::vector<char*> envp;
  for (auto& entry : entries) {
    envp.push_back(entry.data());
  }
  envp.push_back(nullptr);

  pid_t pid = 0;
  if (::posix_spawn(&pid, exe.c_str(), nullptr, nullptr, argv.data(), envp.data()) != 0) {
    return -1;
  }
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  int status          = 0;
  while (true) {
    auto const rc = ::waitpid(pid, &status, WNOHANG);
    if (rc == pid) break;
    if (rc < 0) return -1;
    if (std::chrono::steady_clock::now() >= deadline) {
      ::kill(pid, SIGKILL);
      ::waitpid(pid, &status, 0);
      return -1;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{10});
  }
  return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace kvikio::test
