/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/// @file content_range.hpp
/// @brief RFC 9110 §14.4 `Content-Range` parser (`bytes first-last/complete`,
/// `bytes first-last/*`, `bytes */complete`).

#include <string_view>
#include <system_error>

#include "experimental/http/codec/message.hpp"

namespace kvikio::experimental::detail::http {

/// Parse a `Content-Range` field value (surrounding OWS tolerated, unit case-insensitive).
/// @param value the field value.
/// @param out [out] written only on success; `complete == unknown_length` for `/*`;
///        `unsatisfied` (with `first == last == 0`) for `*/complete`.
/// @return `errc::http_bad_message` on syntax errors, overflow, `complete == unknown_length`,
///         `first > last`, `last >= complete`, or a full 2^64-byte span (`0-UINT64_MAX/*`);
///         success otherwise.
[[nodiscard]] std::error_code parse_content_range(std::string_view value,
                                                  content_range& out) noexcept;

}  // namespace kvikio::experimental::detail::http
