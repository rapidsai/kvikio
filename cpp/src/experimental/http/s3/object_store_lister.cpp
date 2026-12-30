/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/s3/object_store_lister.hpp"

#include <cstddef>
#include <functional>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "experimental/http/s3/list_parser.hpp"
#include "experimental/http/s3/sigv4.hpp"

namespace kvikio::experimental::detail::http::s3 {

object_store_lister::object_store_lister(page_fetcher fetch,
                                         std::size_t max_scanned,
                                         std::size_t max_matches,
                                         std::string error_prefix)
  : _fetch{std::move(fetch)},
    _max_scanned{max_scanned},
    _max_matches{max_matches},
    _error_prefix{std::move(error_prefix)}
{
  if (!_fetch) {
    throw std::invalid_argument("kvikio: object_store_lister page_fetcher must not be empty");
  }
  if (_max_scanned == 0U) {
    throw std::invalid_argument("kvikio: object_store_lister max_scanned must be > 0");
  }
  if (_max_matches == 0U) {
    throw std::invalid_argument("kvikio: object_store_lister max_matches must be > 0");
  }
}

void object_store_lister::list_objects_paged(
  std::string_view bucket,
  std::string_view prefix,
  std::size_t page_size,
  std::function<bool(ListObjectsV2Page const&)> const& sink,
  std::optional<std::size_t> max_scanned)
{
  if (bucket.empty()) { throw std::invalid_argument(_error_prefix + ": bucket must not be empty"); }
  if (!sink) { throw std::invalid_argument(_error_prefix + ": page sink must not be empty"); }

  std::size_t const clamped     = (page_size == 0U || page_size > 1000U) ? 1000U : page_size;
  std::size_t const scanned_cap = max_scanned.value_or(_max_scanned);
  if (scanned_cap == 0U) {
    throw std::invalid_argument(_error_prefix + ": max_scanned must be > 0");
  }

  std::size_t scanned = 0;
  std::string token;
  std::unordered_set<std::string> seen_tokens;
  bool truncated = false;

  do {
    // SigV4 canonical order = lexicographic order of encoded keys:
    // continuation-token < list-type < max-keys < prefix.
    std::string query;
    if (!token.empty()) {
      query += "continuation-token=";
      query += uri_encode(token, /*encode_slash=*/true);
      query += '&';
    }
    query += "list-type=2&max-keys=";
    query += std::to_string(clamped);
    query += "&prefix=";
    query += uri_encode(prefix, /*encode_slash=*/true);

    auto const page = parse_list_objects_v2(_fetch(bucket, prefix, query));

    // No delimiter was requested, so every counted key must be present in Contents.
    if (page.key_count != page.entries.size()) {
      throw std::runtime_error(_error_prefix + ": ListObjectsV2 KeyCount does not match Contents");
    }
    if (page.entries.size() > scanned_cap - scanned) {
      throw std::runtime_error(_error_prefix + ": scanned more than " +
                               std::to_string(scanned_cap) + " objects under s3://" +
                               std::string{bucket} + "/" + std::string{prefix} +
                               " — narrow the prefix");
    }
    scanned += page.entries.size();

    if (page.is_truncated && page.next_continuation_token.empty()) {
      throw std::runtime_error(_error_prefix +
                               ": truncated ListObjectsV2 page without a continuation token for "
                               "s3://" +
                               std::string{bucket} + "/" + std::string{prefix});
    }
    if (page.is_truncated && page.entries.empty()) {
      throw std::runtime_error(_error_prefix +
                               ": truncated ListObjectsV2 page with no entries for s3://" +
                               std::string{bucket} + "/" + std::string{prefix});
    }
    if (page.is_truncated && !seen_tokens.insert(page.next_continuation_token).second) {
      throw std::runtime_error(_error_prefix +
                               ": ListObjectsV2 continuation token repeated or cycled for s3://" +
                               std::string{bucket} + "/" + std::string{prefix});
    }

    truncated = page.is_truncated;
    token     = page.next_continuation_token;
    if (!sink(page)) { return; }
  } while (truncated);
}

std::vector<ListEntry> object_store_lister::list_objects(std::string_view bucket,
                                                         std::string_view prefix,
                                                         std::size_t page_size,
                                                         std::optional<std::size_t> max_keys,
                                                         std::optional<std::size_t> max_scanned)
{
  std::size_t const keys_cap = max_keys.value_or(_max_matches);
  if (keys_cap == 0U) { throw std::invalid_argument(_error_prefix + ": max_keys must be > 0"); }

  std::vector<ListEntry> out;
  list_objects_paged(
    bucket,
    prefix,
    page_size,
    [&](ListObjectsV2Page const& page) {
      if (page.entries.size() > keys_cap - out.size()) {
        throw std::runtime_error(_error_prefix + ": more than " + std::to_string(keys_cap) +
                                 " objects under s3://" + std::string{bucket} + "/" +
                                 std::string{prefix} + " — narrow the prefix");
      }
      out.insert(out.end(), page.entries.begin(), page.entries.end());
      return true;
    },
    max_scanned);
  return out;
}

}  // namespace kvikio::experimental::detail::http::s3
