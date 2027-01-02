/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <string_view>

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::detail::http::s3 {

/**
 * @brief Parse one S3 `ListObjectsV2` XML response page.
 *
 * Fails closed (`std::runtime_error`) on malformed, truncated, or overflowing XML:
 * - requires `<ListBucketResult>` root (only optional `<?xml ...?>` prologue allowed) and matching
 *   `</ListBucketResult>` with no trailing non-whitespace content;
 * - extracts `<Key>`, `<Size>`, and optional `<ETag>` only from complete `<Contents>` blocks;
 * - single-pass unescapes the 5 predefined XML entities (`&amp;`, `&lt;`, `&gt;`, `&quot;`,
 *   `&apos;`) and valid numeric character references in `<Key>`, `<ETag>`, and
 * `<NextContinuationToken>`;
 * - requires strict boolean `<IsTruncated>` (`true` / `false`) and a non-empty
 *   `<NextContinuationToken>` whenever `is_truncated == true`;
 * - parses `<KeyCount>` when present (else sets `page.key_count = page.entries.size()`).
 */
[[nodiscard]] ListObjectsV2Page parse_list_objects_v2(std::string_view xml);

}  // namespace kvikio::experimental::detail::http::s3
