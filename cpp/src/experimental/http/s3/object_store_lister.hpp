/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::detail::http::s3 {

/**
 * @brief Paginated S3 `ListObjectsV2` driver independent of transport execution.
 *
 * Builds canonical SigV4-ordered queries, normalizes `page_size` (`0 -> 1000`, `> 1000 -> 1000`),
 * delegates XML body retrieval to a caller-supplied fetcher, parses each page fail-closed, and
 * guards against missing tokens, empty truncated pages, duplicate/cyclic continuation tokens,
 * `max_scanned`, and `max_matches` without ever silently truncating results.
 */
class object_store_lister {
 public:
  /// Fetches one raw XML page for `(bucket, prefix, canonical_query)`.
  using page_fetcher = std::function<std::string(
    std::string_view bucket, std::string_view prefix, std::string_view canonical_query)>;

  object_store_lister(page_fetcher fetch,
                      std::size_t max_scanned  = default_list_max_scanned,
                      std::size_t max_matches  = default_list_max_matches,
                      std::string error_prefix = "kvikio: list_objects");

  /// Stream pages to @p sink until `IsTruncated == false` or @p sink returns `false`.
  void list_objects_paged(std::string_view bucket,
                          std::string_view prefix,
                          std::size_t page_size,
                          std::function<bool(ListObjectsV2Page const&)> const& sink,
                          std::optional<std::size_t> max_scanned = std::nullopt);

  /// Collect all entries across pages up to @p max_keys (default `max_matches`).
  [[nodiscard]] std::vector<ListEntry> list_objects(
    std::string_view bucket,
    std::string_view prefix,
    std::size_t page_size                  = 1000,
    std::optional<std::size_t> max_keys    = std::nullopt,
    std::optional<std::size_t> max_scanned = std::nullopt);

 private:
  page_fetcher _fetch;
  std::size_t _max_scanned;
  std::size_t _max_matches;
  std::string _error_prefix;
};

}  // namespace kvikio::experimental::detail::http::s3
