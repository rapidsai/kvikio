/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <kvikio/experimental/http_options.hpp>

#include "experimental/http/header_validation.hpp"
#include "experimental/object.hpp"

namespace kvikio::experimental::detail::http {

/**
 * @brief True iff @p etag is a single RFC 7232 §2.3 strong entity-tag (`"` etagc* `"`).
 *
 * Rejects weak `W/` tags, `*`, entity-tag lists, unquoted tokens, whitespace, and control bytes.
 */
[[nodiscard]] bool is_strong_etag(std::string_view etag) noexcept;

/**
 * @brief Compute the opaque binary `IoObject::identity()` key for a remote object.
 *
 * - Returns empty string when @p strong_etag is empty (or not strong) or @p dynamic_url_auth is
 *   true (preserving handle-level `etag()` and `If-Match` without enabling cross-open cache reuse).
 * - When @p canonical_static_headers is empty (`mode = 0x00`, 0 SHA-256 calls):
 *     `[0x00:1B][size:8B LE][etag_len:4B LE][strong_etag]`
 * - When @p canonical_static_headers is non-empty (`mode = 0x01`, 1 OpenSSL EVP SHA-256 call):
 *     `[0x01:1B][size:8B LE][etag_len:4B LE][strong_etag][sha256:32B]`
 *   where `sha256` hashes `[count:4B LE]` followed by
 *   `[name_len:4B LE][lowercase_name][val_len:4B LE][exact_val_bytes]` for each header.
 *
 * @throws std::runtime_error if OpenSSL EVP SHA-256 fails (never silently downgrades).
 */
[[nodiscard]] std::string compute_remote_identity(
  std::size_t size,
  std::string_view strong_etag,
  std::span<HttpHeader const> canonical_static_headers,
  bool dynamic_url_auth);

/// TESTING ONLY: force `compute_remote_identity()` OpenSSL EVP SHA-256 to fail.
void set_identity_evp_fail_for_testing(bool fail) noexcept;

/// Remote HTTP/S3 read-only object backing an `IoObject` opened via `HttpTransport`.
class RemoteObjectImpl final : public ObjectImpl {
 public:
  enum class OriginKind : std::uint8_t {
    S3,
    DIRECT_HTTP,
  };

  /// Construct an `s3://` remote object. Validates static headers against the S3 blacklist.
  [[nodiscard]] static std::shared_ptr<RemoteObjectImpl const> make_s3(
    std::string path,
    ObjectRef ref,
    std::size_t size,
    std::string raw_etag,
    std::span<HttpHeader const> default_headers,
    std::span<HttpHeader const> object_headers,
    std::shared_ptr<void> stash_owner         = {},
    std::span<std::uint8_t const> stash_bytes = {},
    std::size_t stash_offset                  = 0,
    bool emit_weak_etag_warning               = true);

  /// Construct a direct `http(s)://` remote object bound to @p binding.
  [[nodiscard]] static std::shared_ptr<RemoteObjectImpl const> make_direct(
    std::string path,
    direct_http_binding binding,
    std::size_t size,
    std::string raw_etag,
    std::span<HttpHeader const> default_headers,
    std::span<HttpHeader const> object_headers,
    bool dynamic_url_auth,
    std::shared_ptr<void> stash_owner         = {},
    std::span<std::uint8_t const> stash_bytes = {},
    std::size_t stash_offset                  = 0,
    bool emit_weak_etag_warning               = true);

  [[nodiscard]] std::size_t size() const noexcept override { return _size; }
  [[nodiscard]] bool writable() const noexcept override { return false; }
  [[nodiscard]] std::string_view identity() const noexcept override { return _identity; }
  [[nodiscard]] std::string_view etag() const noexcept override { return _etag; }
  [[nodiscard]] std::size_t retained_bytes() const noexcept override { return _stash_bytes.size(); }
  [[nodiscard]] bool host_read_is_local(std::size_t offset,
                                        std::size_t size) const noexcept override;

  [[nodiscard]] OriginKind origin_kind() const noexcept { return _origin_kind; }
  [[nodiscard]] ObjectRef const& s3_ref() const noexcept { return _s3_ref; }
  [[nodiscard]] direct_http_binding const& direct_binding() const noexcept
  {
    return *_direct_binding;
  }
  [[nodiscard]] std::span<HttpHeader const> static_headers() const noexcept
  {
    return _static_headers;
  }
  [[nodiscard]] std::string const& redacted_path() const noexcept { return _redacted_path; }
  [[nodiscard]] bool dynamic_url_auth() const noexcept { return _dynamic_url_auth; }
  [[nodiscard]] std::span<std::uint8_t const> stash_bytes() const noexcept { return _stash_bytes; }
  [[nodiscard]] std::size_t stash_offset() const noexcept { return _stash_offset; }

 private:
  RemoteObjectImpl(std::string path,
                   std::string redacted_path,
                   OriginKind origin_kind,
                   ObjectRef s3_ref,
                   std::optional<direct_http_binding> direct_binding,
                   std::size_t size,
                   std::string etag,
                   std::string identity,
                   std::vector<HttpHeader> static_headers,
                   bool dynamic_url_auth,
                   std::shared_ptr<void> stash_owner,
                   std::span<std::uint8_t const> stash_bytes,
                   std::size_t stash_offset) noexcept;

  std::string _redacted_path;
  OriginKind _origin_kind;
  ObjectRef _s3_ref;
  std::optional<direct_http_binding> _direct_binding;
  std::size_t _size{0};
  std::string _etag;
  std::string _identity;
  std::vector<HttpHeader> _static_headers;
  bool _dynamic_url_auth{false};
  std::shared_ptr<void> _stash_owner;
  std::span<std::uint8_t const> _stash_bytes;
  std::size_t _stash_offset{0};
};

}  // namespace kvikio::experimental::detail::http
