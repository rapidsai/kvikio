/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <openssl/evp.h>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <kvikio/logger.hpp>

#include "experimental/http/header_validation.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/uri_parser.hpp"

namespace kvikio::experimental::detail::http {

namespace {

std::atomic<bool> g_fail_identity_evp_for_testing{false};

void append_le32(std::string& out, std::uint32_t v)
{
  out.push_back(static_cast<char>(v & 0xFFU));
  out.push_back(static_cast<char>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<char>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<char>((v >> 24U) & 0xFFU));
}

void append_le64(std::string& out, std::uint64_t v)
{
  for (unsigned shift = 0; shift < 64; shift += 8) {
    out.push_back(static_cast<char>((v >> shift) & 0xFFU));
  }
}

void encode_le32_bytes(std::uint32_t v, std::array<unsigned char, 4>& buf) noexcept
{
  buf[0] = static_cast<unsigned char>(v & 0xFFU);
  buf[1] = static_cast<unsigned char>((v >> 8U) & 0xFFU);
  buf[2] = static_cast<unsigned char>((v >> 16U) & 0xFFU);
  buf[3] = static_cast<unsigned char>((v >> 24U) & 0xFFU);
}

[[nodiscard]] bool evp_update_le32(EVP_MD_CTX* ctx, std::uint32_t v) noexcept
{
  std::array<unsigned char, 4> buf{};
  encode_le32_bytes(v, buf);
  return ::EVP_DigestUpdate(ctx, buf.data(), buf.size()) == 1;
}

[[nodiscard]] std::array<unsigned char, 32> sha256_canonical_headers(
  std::span<HttpHeader const> canonical_static_headers)
{
  if (g_fail_identity_evp_for_testing.load(std::memory_order_acquire)) {
    throw std::runtime_error(
      "kvikio: EVP SHA-256 failed while computing remote object identity (test hook)");
  }
  if (canonical_static_headers.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("kvikio: static header count overflows identity encoding");
  }

  std::unique_ptr<EVP_MD_CTX, decltype(&::EVP_MD_CTX_free)> ctx{::EVP_MD_CTX_new(),
                                                                &::EVP_MD_CTX_free};
  if (ctx == nullptr) {
    throw std::runtime_error("kvikio: EVP_MD_CTX_new failed while computing remote identity");
  }
  EVP_MD const* const md = ::EVP_sha256();
  if (md == nullptr || ::EVP_DigestInit_ex(ctx.get(), md, nullptr) != 1) {
    throw std::runtime_error("kvikio: EVP_DigestInit_ex(SHA-256) failed while computing identity");
  }

  if (!evp_update_le32(ctx.get(), static_cast<std::uint32_t>(canonical_static_headers.size()))) {
    throw std::runtime_error("kvikio: EVP_DigestUpdate failed while computing remote identity");
  }
  for (auto const& h : canonical_static_headers) {
    if (h.name.size() > std::numeric_limits<std::uint32_t>::max() ||
        h.value.size() > std::numeric_limits<std::uint32_t>::max()) {
      throw std::runtime_error("kvikio: static header length overflows identity encoding");
    }
    if (!evp_update_le32(ctx.get(), static_cast<std::uint32_t>(h.name.size())) ||
        (!h.name.empty() && ::EVP_DigestUpdate(ctx.get(), h.name.data(), h.name.size()) != 1) ||
        !evp_update_le32(ctx.get(), static_cast<std::uint32_t>(h.value.size())) ||
        (!h.value.empty() && ::EVP_DigestUpdate(ctx.get(), h.value.data(), h.value.size()) != 1)) {
      throw std::runtime_error("kvikio: EVP_DigestUpdate failed while computing remote identity");
    }
  }

  std::array<unsigned char, 32> digest{};
  unsigned int digest_len = 0;
  if (::EVP_DigestFinal_ex(ctx.get(), digest.data(), &digest_len) != 1 ||
      digest_len != digest.size()) {
    throw std::runtime_error("kvikio: EVP_DigestFinal_ex failed while computing remote identity");
  }
  return digest;
}

[[nodiscard]] std::string normalize_etag_or_warn(std::string raw_etag,
                                                 std::string const& redacted_path,
                                                 bool emit_warning)
{
  if (raw_etag.empty()) { return {}; }
  if (is_strong_etag(raw_etag)) { return raw_etag; }
  if (emit_warning) {
    try {
      KVIKIO_LOG_WARN(
        "kvikio: remote object '%s' has a weak or malformed ETag; disabling etag(), identity(), "
        "and If-Match validation for this handle",
        redacted_path.c_str());
    } catch (...) {
    }
  }
  (void)redacted_path;
  return {};
}

}  // namespace

bool is_strong_etag(std::string_view etag) noexcept
{
  if (etag.size() < 2 || etag.front() != '"' || etag.back() != '"') { return false; }
  for (char const ch : etag.substr(1, etag.size() - 2)) {
    auto const c = static_cast<unsigned char>(ch);
    if (c == '"' || c < 0x21 || c == 0x7F) { return false; }
  }
  return true;
}

void set_identity_evp_fail_for_testing(bool fail) noexcept
{
  g_fail_identity_evp_for_testing.store(fail, std::memory_order_release);
}

std::string compute_remote_identity(std::size_t size,
                                    std::string_view strong_etag,
                                    std::span<HttpHeader const> canonical_static_headers,
                                    bool dynamic_url_auth)
{
  if (dynamic_url_auth || strong_etag.empty() || !is_strong_etag(strong_etag)) { return {}; }
  if (strong_etag.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::runtime_error("kvikio: ETag length overflows identity encoding");
  }

  std::string out;
  if (canonical_static_headers.empty()) {
    out.reserve(1U + 8U + 4U + strong_etag.size());
    out.push_back(static_cast<char>(0x00));
    append_le64(out, static_cast<std::uint64_t>(size));
    append_le32(out, static_cast<std::uint32_t>(strong_etag.size()));
    out.append(strong_etag);
    return out;
  }

  auto const digest = sha256_canonical_headers(canonical_static_headers);
  out.reserve(1U + 8U + 4U + strong_etag.size() + digest.size());
  out.push_back(static_cast<char>(0x01));
  append_le64(out, static_cast<std::uint64_t>(size));
  append_le32(out, static_cast<std::uint32_t>(strong_etag.size()));
  out.append(strong_etag);
  out.append(reinterpret_cast<char const*>(digest.data()), digest.size());
  return out;
}

RemoteObjectImpl::RemoteObjectImpl(std::string path,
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
                                   std::size_t stash_offset) noexcept
  : ObjectImpl{Kind::REMOTE_OBJECT, std::move(path)},
    _redacted_path{std::move(redacted_path)},
    _origin_kind{origin_kind},
    _s3_ref{std::move(s3_ref)},
    _direct_binding{std::move(direct_binding)},
    _size{size},
    _etag{std::move(etag)},
    _identity{std::move(identity)},
    _static_headers{std::move(static_headers)},
    _dynamic_url_auth{dynamic_url_auth},
    _stash_owner{std::move(stash_owner)},
    _stash_bytes{stash_bytes},
    _stash_offset{stash_offset}
{
}

std::shared_ptr<RemoteObjectImpl const> RemoteObjectImpl::make_s3(
  std::string path,
  ObjectRef ref,
  std::size_t size,
  std::string raw_etag,
  std::span<HttpHeader const> default_headers,
  std::span<HttpHeader const> object_headers,
  std::shared_ptr<void> stash_owner,
  std::span<std::uint8_t const> stash_bytes,
  std::size_t stash_offset,
  bool emit_weak_etag_warning)
{
  validate_s3_static_headers(default_headers);
  validate_s3_static_headers(object_headers);

  auto canonical_headers = canonicalize_static_headers(default_headers, object_headers);
  auto merged_headers    = merge_headers(default_headers, object_headers);
  auto redacted          = redact_url_for_log(path);
  auto strong_etag = normalize_etag_or_warn(std::move(raw_etag), redacted, emit_weak_etag_warning);
  auto identity =
    compute_remote_identity(size, strong_etag, canonical_headers, /*dynamic_url_auth=*/false);

  return std::shared_ptr<RemoteObjectImpl const>(new RemoteObjectImpl{std::move(path),
                                                                      std::move(redacted),
                                                                      OriginKind::S3,
                                                                      std::move(ref),
                                                                      std::nullopt,
                                                                      size,
                                                                      std::move(strong_etag),
                                                                      std::move(identity),
                                                                      std::move(merged_headers),
                                                                      /*dynamic_url_auth=*/false,
                                                                      std::move(stash_owner),
                                                                      stash_bytes,
                                                                      stash_offset});
}

std::shared_ptr<RemoteObjectImpl const> RemoteObjectImpl::make_direct(
  std::string path,
  direct_http_binding binding,
  std::size_t size,
  std::string raw_etag,
  std::span<HttpHeader const> default_headers,
  std::span<HttpHeader const> object_headers,
  bool dynamic_url_auth,
  std::shared_ptr<void> stash_owner,
  std::span<std::uint8_t const> stash_bytes,
  std::size_t stash_offset,
  bool emit_weak_etag_warning)
{
  auto canonical_headers = canonicalize_static_headers(default_headers, object_headers);
  auto merged_headers    = merge_headers(default_headers, object_headers);
  auto redacted          = redact_url_for_log(path);
  auto strong_etag = normalize_etag_or_warn(std::move(raw_etag), redacted, emit_weak_etag_warning);
  auto identity = compute_remote_identity(size, strong_etag, canonical_headers, dynamic_url_auth);

  return std::shared_ptr<RemoteObjectImpl const>(new RemoteObjectImpl{std::move(path),
                                                                      std::move(redacted),
                                                                      OriginKind::DIRECT_HTTP,
                                                                      ObjectRef{},
                                                                      std::move(binding),
                                                                      size,
                                                                      std::move(strong_etag),
                                                                      std::move(identity),
                                                                      std::move(merged_headers),
                                                                      dynamic_url_auth,
                                                                      std::move(stash_owner),
                                                                      stash_bytes,
                                                                      stash_offset});
}

bool RemoteObjectImpl::host_read_is_local(std::size_t offset, std::size_t size) const noexcept
{
  if (_stash_bytes.empty() || offset < _stash_offset) { return false; }
  auto const within = offset - _stash_offset;
  return within <= _stash_bytes.size() && size <= _stash_bytes.size() - within;
}

}  // namespace kvikio::experimental::detail::http
