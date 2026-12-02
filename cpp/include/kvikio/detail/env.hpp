/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <optional>
#include <string>
#include <string_view>

namespace kvikio::detail {
/**
 * @brief Unwrap an optional parameter, obtaining a fallback from the environment.
 *
 * Resolution order:
 * - If `value` has a value, return it
 * - If environment variable `env_var` is set, return its value (even if empty)
 * - Return std::nullopt if err_msg is std::nullopt; throw an exception otherwise
 *
 * @param value The value to unwrap.
 * @param env_var The name of the environment variable to check if `value` isn't set.
 * @param err_msg Optional error message that controls whether to throw an exception if neither
 * source provides a value.
 * @return The resolved value, or std::nullopt if neither source provides a value.
 */
std::optional<std::string> unwrap_or_env(std::optional<std::string> value,
                                         std::string const& env_var,
                                         std::optional<std::string> const& err_msg = std::nullopt);

/**
 * @brief Throw if a credential contains a control character, such as the newline at the end of a
 * token read from a file.
 *
 * A credential may be placed in an HTTP header, followed by `\r\n`. Therefore a newline
 * accidentally appended to a credential would end the header early and break the request.
 *
 * @param value The credential.
 * @param description What the credential is, for the error message, e.g. "Azure Blob OAuth: the
 * token". The error message does not show `value` for the sake of security.
 * @exception std::invalid_argument if `value` contains a control character.
 */
void expect_no_control_characters(std::string_view value, std::string_view description);
}  // namespace kvikio::detail
