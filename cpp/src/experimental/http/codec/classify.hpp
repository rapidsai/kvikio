/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file classify.hpp
/// @brief S3 error-body helpers: drain cap for error bodies and XML `<Code>` extraction.

#include <cstddef>
#include <string_view>

#include "experimental/http/codec/message.hpp"

namespace kvikio::experimental::detail::http {

/// Error bodies up to this size are drained to keep the connection reusable; larger ones close it.
inline constexpr std::size_t max_error_body = std::size_t{64} * 1024;

/// Scan an S3 XML error body and copy the whitespace-trimmed text of the first `<Code>...</Code>`
/// element within the first `max_error_body` bytes into `meta.amz_error_code`.
/// @return true when a non-empty code was extracted.
[[nodiscard]] bool extract_error_code(std::string_view body, response_meta& meta) noexcept;

}  // namespace kvikio::experimental::detail::http
