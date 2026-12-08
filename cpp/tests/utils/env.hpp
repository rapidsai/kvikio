/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace kvikio::test {
/**
 * @brief RAII class used to temporarily set environment variables to new values upon construction,
 * and restore them to previous values upon destruction.
 */
class EnvVarContext {
 private:
  /**
   * @brief The state of an environment variable
   */
  struct EnvVarState {
    // Whether the environment variable existed before entering the context
    bool existed_before{};
    // The previous value of the environment variable, if existed
    std::string previous_value{};
  };

 public:
  /**
   * @brief Set the environment variables to new values
   *
   * @param env_var_entries An initializer list of user-specified environment variables. Each entry
   * includes the variable name and value. A value of `std::nullopt` unsets the variable until the
   * context ends.
   */
  EnvVarContext(std::initializer_list<std::pair<std::string_view, std::optional<std::string_view>>>
                  env_var_entries);

  /**
   * @brief Set the environment variables to new values
   *
   * @param env_var_entries An unordered map of user-specified environment variables. Each entry
   * includes the variable name and value.
   */
  EnvVarContext(std::unordered_map<std::string, std::string> const& entries);

  /**
   * @brief Restore the environment variables to previous values
   *
   * Reset the environment variables to their previous states:
   * - If one existed before, restore to its previous value.
   * - Otherwise, remove it from the environment.
   */
  ~EnvVarContext();

  EnvVarContext(EnvVarContext const&)            = delete;
  EnvVarContext(EnvVarContext&&)                 = delete;
  EnvVarContext& operator=(EnvVarContext const&) = delete;
  EnvVarContext& operator=(EnvVarContext&&)      = delete;

 private:
  void add_entry(std::string_view key, std::optional<std::string_view> value);

  std::unordered_map<std::string, EnvVarState> _env_var_map;
};
}  // namespace kvikio::test
