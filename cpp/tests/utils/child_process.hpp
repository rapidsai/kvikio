/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <string>
#include <vector>

namespace kvikio::test {

/// The exit status a child uses to report that its test was skipped.
inline constexpr int child_skipped = 77;

/// Whether this process is a child started by `run_current_test_in_child`.
[[nodiscard]] bool in_child_process();

/**
 * @brief Run the current test again in a fresh process of this test binary.
 *
 * The child runs only the current test, with `KVIKIO_TEST_CHILD=1` and @p env (`NAME=value`
 * entries) added to the environment. A child that does not exit within @p timeout is killed.
 *
 * @return The child's exit status, or -1 when it was killed or did not exit normally.
 */
[[nodiscard]] int run_current_test_in_child(std::vector<std::string> const& env = {},
                                            std::chrono::seconds timeout = std::chrono::seconds{
                                              60});

}  // namespace kvikio::test
