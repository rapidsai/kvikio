/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <kvikio/experimental/http_options.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "experimental/http/header_validation.hpp"
#include "experimental/http/uri_parser.hpp"

#ifdef KVIKIO_IO_URING_HTTP_FOUND
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/http/s3/sigv4_authorizer.hpp"
#endif

namespace kvikio::experimental {

namespace {

[[nodiscard]] std::string format_object_changed_what(std::string_view path,
                                                     std::string_view observed)
{
  std::string msg = "kvikio: object ";
  msg += detail::http::redact_url_for_log(path);
  msg += " changed since it was opened";
  msg +=
    observed.empty() ? " (no matching validator in the response)" : " (response validator differs)";
  return msg;
}

[[noreturn]] void throw_invalid_option(std::string_view field, std::string_view reason)
{
  std::string msg = "kvikio: invalid HttpOptions::";
  msg += field;
  msg += ": ";
  msg += reason;
  throw std::invalid_argument(std::move(msg));
}

#ifndef KVIKIO_IO_URING_HTTP_FOUND
[[noreturn]] void throw_http_not_supported()
{
  throw std::system_error(
    ENOTSUP,
    std::generic_category(),
    "kvikio: built without io_uring HTTP support (KvikIO_IO_URING_HTTP_SUPPORT)");
}
#endif

[[nodiscard]] bool is_valid_tls_version(TlsVersionBound v) noexcept
{
  return v == TlsVersionBound::TLS_1_2 || v == TlsVersionBound::TLS_1_3;
}

void validate_http_host_staging(HostStagingOptions const& staging, std::size_t num_reactors)
{
  constexpr std::size_t k_page_bytes = 4096;
  bool const has_blocks              = !staging.blocks.empty();
  bool const has_owner               = staging.blocks_owner != nullptr;
  if (staging.budget_bytes != 0U && (has_blocks || has_owner)) {
    throw_invalid_option("host_staging",
                         "cannot set both budget_bytes and caller-supplied blocks/blocks_owner");
  }
  if (!has_blocks && has_owner) {
    throw_invalid_option("host_staging.blocks_owner", "must be empty when blocks is empty");
  }
  if (staging.budget_bytes != 0U || has_blocks) {
    if (staging.block_bytes == 0U || (staging.block_bytes % k_page_bytes) != 0U) {
      throw_invalid_option("host_staging.block_bytes", "must be a non-zero multiple of 4096");
    }
  }
  if (staging.budget_bytes != 0U) {
    if (staging.budget_bytes < staging.block_bytes) {
      throw_invalid_option("host_staging.budget_bytes",
                           "must be >= host_staging.block_bytes when non-zero");
    }
    std::size_t const effective_reactors = num_reactors > 0U ? num_reactors : 1U;
    std::size_t const blocks_per_reactor = staging.budget_bytes / staging.block_bytes;
    if (blocks_per_reactor > std::numeric_limits<std::size_t>::max() / effective_reactors) {
      throw_invalid_option("host_staging.budget_bytes", "total staging block count overflows");
    }
    std::size_t const total_blocks = blocks_per_reactor * effective_reactors;
    if (total_blocks > std::numeric_limits<std::size_t>::max() / staging.block_bytes) {
      throw_invalid_option("host_staging.budget_bytes", "total staging byte size overflows");
    }
  }
  if (has_blocks) {
    if (num_reactors > 0U && staging.blocks.size() < num_reactors) {
      throw_invalid_option("host_staging.blocks", "must provide at least num_reactors blocks");
    }
    if (staging.blocks.size() > std::numeric_limits<std::size_t>::max() / staging.block_bytes) {
      throw_invalid_option("host_staging.blocks", "total staging byte size overflows");
    }
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> intervals;
    intervals.reserve(staging.blocks.size());
    for (void* const ptr : staging.blocks) {
      if (ptr == nullptr) {
        throw_invalid_option("host_staging.blocks", "must not contain null pointers");
      }
      auto const addr = reinterpret_cast<std::uintptr_t>(ptr);
      if ((addr % k_page_bytes) != 0U) {
        throw_invalid_option("host_staging.blocks", "each block pointer must be 4 KiB aligned");
      }
      if (addr > std::numeric_limits<std::uintptr_t>::max() - staging.block_bytes) {
        throw_invalid_option("host_staging.blocks", "block address range overflows uintptr_t");
      }
      intervals.emplace_back(addr, addr + staging.block_bytes);
    }
    std::sort(intervals.begin(), intervals.end());
    for (std::size_t i = 1U; i < intervals.size(); ++i) {
      if (intervals[i - 1U].second > intervals[i].first) {
        throw_invalid_option("host_staging.blocks", "blocks must not duplicate or overlap");
      }
    }
  }
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// ObjectChangedError

ObjectChangedError::ObjectChangedError(std::string object_path,
                                       std::string expected_tag,
                                       std::string observed_tag)
  : std::runtime_error(format_object_changed_what(object_path, observed_tag)),
    _object_path{std::move(object_path)},
    _expected_tag{std::move(expected_tag)},
    _observed_tag{std::move(observed_tag)}
{
}

ObjectChangedError::~ObjectChangedError() noexcept = default;

// -------------------------------------------------------------------------------------------------
// CredentialError

CredentialError::CredentialError(std::string const& message)
  : std::runtime_error(detail::http::redact_urls_in_text(message))
{
}

CredentialError::CredentialError(char const* message)
  : std::runtime_error(detail::http::redact_urls_in_text(message != nullptr ? message : ""))
{
}

CredentialError::~CredentialError() noexcept = default;

// -------------------------------------------------------------------------------------------------
// RequestAuthorizer

RequestAuthorizer::~RequestAuthorizer() noexcept = default;

AuthorizedRequest RequestAuthorizer::authorize(ObjectRef const& /*object*/,
                                               HttpMethod /*method*/,
                                               std::chrono::seconds /*timeout*/)
{
  throw CredentialError(
    "kvikio: RequestAuthorizer::authorize is not implemented by this authorizer");
}

AuthorizedRequest RequestAuthorizer::authorize_url(std::string_view url,
                                                   HttpMethod /*method*/,
                                                   std::chrono::seconds /*timeout*/)
{
  return AuthorizedRequest{std::string{url}, {}};
}

AuthorizedRequest RequestAuthorizer::authorize_list(std::string_view /*bucket*/,
                                                    std::string_view /*canonical_query*/,
                                                    std::chrono::seconds /*timeout*/)
{
  throw CredentialError(
    "kvikio: RequestAuthorizer::authorize_list is not supported by this authorizer");
}

// -------------------------------------------------------------------------------------------------
// SigV4PresignedAuthorizer & SigV4HeaderAuthorizer

#ifdef KVIKIO_IO_URING_HTTP_FOUND

struct SigV4PresignedAuthorizer::Impl {
  detail::http::s3::sigv4_authorizer_core core;
  std::chrono::seconds default_ttl;

  Impl(S3Credentials credentials,
       std::string region,
       std::string endpoint,
       std::chrono::seconds ttl)
    : core{std::move(credentials), std::move(region), std::move(endpoint)}, default_ttl{ttl}
  {
    if (default_ttl.count() <= 0) {
      throw CredentialError("kvikio: SigV4PresignedAuthorizer default_ttl must be positive");
    }
  }
};

SigV4PresignedAuthorizer::SigV4PresignedAuthorizer(S3Credentials credentials,
                                                   std::string region,
                                                   std::string endpoint,
                                                   std::chrono::seconds default_ttl)
  : _impl{std::make_unique<Impl>(
      std::move(credentials), std::move(region), std::move(endpoint), default_ttl)}
{
}

SigV4PresignedAuthorizer::~SigV4PresignedAuthorizer() noexcept = default;

AuthorizedRequest SigV4PresignedAuthorizer::authorize(ObjectRef const& object,
                                                      HttpMethod method,
                                                      std::chrono::seconds timeout)
{
  return _impl->core.authorize_presigned(object, method, timeout, _impl->default_ttl);
}

AuthorizedRequest SigV4PresignedAuthorizer::authorize_list(std::string_view bucket,
                                                           std::string_view canonical_query,
                                                           std::chrono::seconds timeout)
{
  return _impl->core.authorize_list_presigned(bucket, canonical_query, timeout, _impl->default_ttl);
}

struct SigV4HeaderAuthorizer::Impl {
  detail::http::s3::sigv4_authorizer_core core;

  Impl(S3Credentials credentials, std::string region, std::string endpoint)
    : core{std::move(credentials), std::move(region), std::move(endpoint)}
  {
  }
};

SigV4HeaderAuthorizer::SigV4HeaderAuthorizer(S3Credentials credentials,
                                             std::string region,
                                             std::string endpoint)
  : _impl{std::make_unique<Impl>(std::move(credentials), std::move(region), std::move(endpoint))}
{
}

SigV4HeaderAuthorizer::~SigV4HeaderAuthorizer() noexcept = default;

AuthorizedRequest SigV4HeaderAuthorizer::authorize(ObjectRef const& object,
                                                   HttpMethod method,
                                                   std::chrono::seconds /*timeout*/)
{
  return _impl->core.authorize_header(object, method);
}

AuthorizedRequest SigV4HeaderAuthorizer::authorize_list(std::string_view bucket,
                                                        std::string_view canonical_query,
                                                        std::chrono::seconds /*timeout*/)
{
  return _impl->core.authorize_list_header(bucket, canonical_query);
}

#else

struct SigV4PresignedAuthorizer::Impl {};
struct SigV4HeaderAuthorizer::Impl {};

SigV4PresignedAuthorizer::SigV4PresignedAuthorizer(S3Credentials /*credentials*/,
                                                   std::string /*region*/,
                                                   std::string /*endpoint*/,
                                                   std::chrono::seconds /*default_ttl*/)
{
  throw_http_not_supported();
}

SigV4PresignedAuthorizer::~SigV4PresignedAuthorizer() noexcept = default;

AuthorizedRequest SigV4PresignedAuthorizer::authorize(ObjectRef const& /*object*/,
                                                      HttpMethod /*method*/,
                                                      std::chrono::seconds /*timeout*/)
{
  throw_http_not_supported();
}

AuthorizedRequest SigV4PresignedAuthorizer::authorize_list(std::string_view /*bucket*/,
                                                           std::string_view /*canonical_query*/,
                                                           std::chrono::seconds /*timeout*/)
{
  throw_http_not_supported();
}

SigV4HeaderAuthorizer::SigV4HeaderAuthorizer(S3Credentials /*credentials*/,
                                             std::string /*region*/,
                                             std::string /*endpoint*/)
{
  throw_http_not_supported();
}

SigV4HeaderAuthorizer::~SigV4HeaderAuthorizer() noexcept = default;

AuthorizedRequest SigV4HeaderAuthorizer::authorize(ObjectRef const& /*object*/,
                                                   HttpMethod /*method*/,
                                                   std::chrono::seconds /*timeout*/)
{
  throw_http_not_supported();
}

AuthorizedRequest SigV4HeaderAuthorizer::authorize_list(std::string_view /*bucket*/,
                                                        std::string_view /*canonical_query*/,
                                                        std::chrono::seconds /*timeout*/)
{
  throw_http_not_supported();
}

#endif

// -------------------------------------------------------------------------------------------------
// HttpOptions::validate

void HttpOptions::validate() const
{
  if (request_timeout_s < 0) { throw_invalid_option("request_timeout_s", "must be >= 0"); }
  if (stall_speed_limit_bytes < 0) {
    throw_invalid_option("stall_speed_limit_bytes", "must be >= 0");
  }
  if (stall_time_s < 0) { throw_invalid_option("stall_time_s", "must be >= 0"); }
  if (max_connections == 0U || max_connections > 4096U) {
    throw_invalid_option("max_connections", "must be in [1, 4096]");
  }
  if (upkeep_interval.count() < 0) { throw_invalid_option("upkeep_interval", "must be >= 0"); }
  if (conn_max_age.count() < 0) { throw_invalid_option("conn_max_age", "must be >= 0"); }
  if (max_retry_attempts == 0U) { throw_invalid_option("max_retry_attempts", "must be >= 1"); }
  if (max_auth_retry_attempts == 0U) {
    throw_invalid_option("max_auth_retry_attempts", "must be >= 1");
  }
  if (retry_backoff_base.count() < 0) {
    throw_invalid_option("retry_backoff_base", "must be >= 0");
  }
  if (retry_jitter.count() < 0) { throw_invalid_option("retry_jitter", "must be >= 0"); }
  if (min_segment_bytes == 0U) { throw_invalid_option("min_segment_bytes", "must be > 0"); }
  if (max_segment_bytes < min_segment_bytes) {
    throw_invalid_option("max_segment_bytes", "must be >= min_segment_bytes");
  }
  constexpr std::size_t k_min_recv_buf = std::size_t{16} << 10;
  constexpr std::size_t k_max_recv_buf = std::size_t{4} << 20;
  if (receive_buffer_bytes < k_min_recv_buf || receive_buffer_bytes > k_max_recv_buf) {
    throw_invalid_option("receive_buffer_bytes", "must be in [16 KiB, 4 MiB]");
  }
  if (max_recv_iovecs == 0U || max_recv_iovecs > 1024U) {
    throw_invalid_option("max_recv_iovecs", "must be in [1, 1024]");
  }
  if (queue_depth < 2U * max_connections || queue_depth > 32768U) {
    throw_invalid_option("queue_depth", "must be in [2 * max_connections, 32768]");
  }
  if (wait_mode != HttpWaitMode::EPOLL && wait_mode != HttpWaitMode::URING) {
    throw_invalid_option("wait_mode", "must be EPOLL or URING");
  }
  if (defer_taskrun && sqpoll) {
    throw_invalid_option("defer_taskrun", "cannot be combined with sqpoll");
  }
  if (defer_taskrun && wait_mode != HttpWaitMode::URING) {
    throw_invalid_option("defer_taskrun", "requires wait_mode == HttpWaitMode::URING");
  }
  if (copy_poll_interval.count() <= 0) {
    throw_invalid_option("copy_poll_interval", "must be > 0");
  }
  if (dns_ttl.count() <= 0) { throw_invalid_option("dns_ttl", "must be > 0"); }
  if (dns_max_addresses == 0U || dns_max_addresses > 4096U) {
    throw_invalid_option("dns_max_addresses", "must be in [1, 4096]");
  }
  if (connect_timeout.count() <= 0) { throw_invalid_option("connect_timeout", "must be > 0"); }
  // Reserve half the steady clock range for the current epoch when computing deadlines.
  // Cast the bound down before comparing: converting an oversized option can itself overflow.
  auto check_duration = [](std::string_view field, auto value) {
    constexpr auto limit = std::chrono::steady_clock::duration::max() / 2;
    if (value > std::chrono::duration_cast<decltype(value)>(limit)) {
      throw_invalid_option(field, "too large for a steady clock deadline");
    }
  };
  check_duration("request_timeout_s", std::chrono::seconds{request_timeout_s});
  check_duration("stall_time_s", std::chrono::seconds{stall_time_s});
  check_duration("upkeep_interval", upkeep_interval);
  check_duration("conn_max_age", conn_max_age);
  check_duration("dns_ttl", dns_ttl);
  check_duration("connect_timeout", connect_timeout);
  if (keepalive_idle_s <= 0) { throw_invalid_option("keepalive_idle_s", "must be > 0"); }
  if (keepalive_interval_s <= 0) { throw_invalid_option("keepalive_interval_s", "must be > 0"); }
  if (keepalive_count < 0) { throw_invalid_option("keepalive_count", "must be >= 0"); }
  if (so_rcvbuf < 0) { throw_invalid_option("so_rcvbuf", "must be >= 0"); }
  if (so_sndbuf < 0) { throw_invalid_option("so_sndbuf", "must be >= 0"); }
  if (busy_poll_us < 0) { throw_invalid_option("busy_poll_us", "must be >= 0"); }
  constexpr std::size_t k_max_mtu = 65535U + 60U + 12U;
  if (min_mtu > k_max_mtu) { throw_invalid_option("min_mtu", "exceeds maximum TCP/IPv6 MTU"); }
  if (mtu_reject_max_attempts == 0U) {
    throw_invalid_option("mtu_reject_max_attempts", "must be >= 1");
  }
  if (fan_out == 0U) { throw_invalid_option("fan_out", "must be >= 1"); }
  if (std::any_of(cpus.begin(), cpus.end(), [](int cpu) { return cpu < 0; })) {
    throw_invalid_option("cpus", "CPU IDs must be nonnegative");
  }
  if (num_reactors > 0U && fan_out > num_reactors && fan_out != 2U) {
    throw_invalid_option("fan_out",
                         "explicit non-default fan_out must not exceed configured num_reactors");
  }
  constexpr std::size_t k_max_footer_probe = std::size_t{1024} << 20;
  if (footer_probe_bytes > k_max_footer_probe) {
    throw_invalid_option("footer_probe_bytes", "must be <= 1 GiB");
  }
  if (list_max_matches == 0U) { throw_invalid_option("list_max_matches", "must be > 0"); }
  if (list_max_scanned == 0U) { throw_invalid_option("list_max_scanned", "must be > 0"); }

  // TLS options
  if (!is_valid_tls_version(tls.min_version)) {
    throw_invalid_option("tls.min_version", "must be TLS_1_2 or TLS_1_3");
  }
  if (tls.max_version.has_value()) {
    if (!is_valid_tls_version(*tls.max_version)) {
      throw_invalid_option("tls.max_version", "must be TLS_1_2 or TLS_1_3");
    }
    if (tls.min_version == TlsVersionBound::TLS_1_3 &&
        *tls.max_version == TlsVersionBound::TLS_1_2) {
      throw_invalid_option("tls.max_version", "must be >= tls.min_version");
    }
  }
  if (tls.ktls != KtlsMode::PREFER && tls.ktls != KtlsMode::REQUIRE &&
      tls.ktls != KtlsMode::DISABLE) {
    throw_invalid_option("tls.ktls", "must be PREFER, REQUIRE, or DISABLE");
  }
  if (tls.fallback_rx != HttpTlsUserSpaceRx::RECORD_LAYER &&
      tls.fallback_rx != HttpTlsUserSpaceRx::LIBRARY) {
    throw_invalid_option("tls.fallback_rx", "must be RECORD_LAYER or LIBRARY");
  }
  if (tls.recv_placement != HttpRecvPlacement::AUTOMATIC &&
      tls.recv_placement != HttpRecvPlacement::IOWQ &&
      tls.recv_placement != HttpRecvPlacement::INLINE) {
    throw_invalid_option("tls.recv_placement", "must be AUTOMATIC, IOWQ, or INLINE");
  }
  if (tls.session_cache && tls.session_cache_per_endpoint == 0U) {
    throw_invalid_option("tls.session_cache_per_endpoint",
                         "must be > 0 when tls.session_cache is enabled");
  }
  if (tls.client_cert_file.empty() != tls.client_key_file.empty()) {
    throw_invalid_option("tls.client_cert_file",
                         "tls.client_cert_file and tls.client_key_file must both be set or both be "
                         "empty");
  }

  validate_http_host_staging(host_staging, num_reactors);
  detail::http::validate_static_headers(default_headers);
}

// -------------------------------------------------------------------------------------------------
// planned_http_reactor_cpus

#ifdef KVIKIO_IO_URING_HTTP_FOUND
detail::http::http_placement_config::http_placement_config(HttpOptions const& options)
  : cpus(options.cpus),
    num_reactors(options.num_reactors),
    interface(options.interface),
    pin_to_irq_cpus(options.pin_to_irq_cpus),
    raise_reactor_priority(options.raise_reactor_priority)
{
}
#endif

std::vector<int> planned_http_reactor_cpus(HttpOptions const& options)
{
#ifdef KVIKIO_IO_URING_HTTP_FOUND
  options.validate();
  return detail::http::planned_http_reactor_cpus(detail::http::http_placement_config{options});
#else
  (void)options;
  throw_http_not_supported();
#endif
}

}  // namespace kvikio::experimental
