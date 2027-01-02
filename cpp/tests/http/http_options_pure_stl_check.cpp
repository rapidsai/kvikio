/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Deliberately includes ONLY `<kvikio/experimental/http_options.hpp>` and is compiled with only
// KvikIO's public include directories (no CUDA, no stdexec, no OpenSSL, no liburing, no GTest).
#include <kvikio/experimental/http_options.hpp>

#if defined(CUDA_VERSION) || defined(__cuda_cuda_h__) || defined(__CUDA_RUNTIME_H__)
#error "http_options.hpp must not transitively include CUDA headers"
#endif

#if defined(OPENSSL_VERSION_NUMBER) || defined(HEADER_SSL_H) || defined(OPENSSL_EVP_H) || \
  defined(OPENSSL_SSL_H)
#error "http_options.hpp must not transitively include OpenSSL headers"
#endif

#if defined(LIB_URING_H) || defined(LIBURING_H) || defined(IORING_SETUP_SQPOLL)
#error "http_options.hpp must not transitively include liburing headers"
#endif

#if defined(STDEXEC_GCC) || defined(STDEXEC_CLANG) || defined(STDEXEC_USE_MODULES)
#error "http_options.hpp must not transitively include stdexec headers"
#endif

#include <chrono>
#include <type_traits>

namespace kvikio::experimental::test {

static_assert(default_list_max_matches == 100'000U);
static_assert(default_list_max_scanned == 1'000'000U);
static_assert(HttpOptions::footer_resolve_auto == std::numeric_limits<std::size_t>::max());

static_assert(std::is_same_v<decltype(&RequestAuthorizer::authorize),
                             AuthorizedRequest (RequestAuthorizer::*)(
                               ObjectRef const&, HttpMethod, std::chrono::seconds)>);
static_assert(std::is_same_v<decltype(&RequestAuthorizer::handles_url_auth),
                             bool (RequestAuthorizer::*)() const noexcept>);
static_assert(std::is_same_v<decltype(&RequestAuthorizer::authorize_url),
                             AuthorizedRequest (RequestAuthorizer::*)(
                               std::string_view, HttpMethod, std::chrono::seconds)>);
static_assert(std::is_same_v<decltype(&RequestAuthorizer::authorize_list),
                             AuthorizedRequest (RequestAuthorizer::*)(
                               std::string_view, std::string_view, std::chrono::seconds)>);

static_assert(std::is_base_of_v<std::runtime_error, ObjectChangedError>);
static_assert(std::is_base_of_v<std::runtime_error, CredentialError>);
static_assert(std::is_base_of_v<RequestAuthorizer, SigV4PresignedAuthorizer>);
static_assert(std::is_base_of_v<RequestAuthorizer, SigV4HeaderAuthorizer>);

bool verify_http_options_pure_stl_tu()
{
  OpenOptions open_opts{};
  if (open_opts.open_hint != OpenHint::NONE) { return false; }
  if (open_opts.known_size.has_value() || !open_opts.etag.empty() || !open_opts.headers.empty()) {
    return false;
  }

  HttpOptions opts{};
  if (!opts.cpus.empty() || opts.num_reactors != 0U || !opts.interface.empty() ||
      !opts.pin_to_irq_cpus || opts.raise_reactor_priority) {
    return false;
  }
  if (opts.fan_out != 2U || opts.wait_mode != HttpWaitMode::EPOLL ||
      opts.tls.ktls != KtlsMode::PREFER ||
      opts.tls.fallback_rx != HttpTlsUserSpaceRx::RECORD_LAYER ||
      opts.tls.recv_placement != HttpRecvPlacement::AUTOMATIC ||
      opts.tls.min_version != TlsVersionBound::TLS_1_2) {
    return false;
  }

  ObjectRef ref{"bucket", "key"};
  AuthorizedRequest req{"https://example.com/a", {HttpHeader{"X-Custom", "1"}}};
  ListObjectsV2Page page{};
  page.entries.push_back(ListEntry{"k", 42U, "\"e\""});
  page.key_count = 1U;

  HttpTransportStats zero{};
  HttpTransportStats nz{};
  nz.mss_min = 1448;
  nz.mss_max = 1448;
  // 0 merged with non-zero takes non-zero.
  zero.merge(nz);
  if (zero.mss_min != 1448U || zero.mss_max != 1448U) { return false; }
  // non-zero merged with 0 preserves non-zero.
  HttpTransportStats empty_stats{};
  zero.merge(empty_stats);
  if (zero.mss_min != 1448U || zero.mss_max != 1448U) { return false; }

  HttpTransportStats a{};
  HttpTransportStats b{};
  a.gets         = 3;
  a.max_inflight = 4;
  a.mss_min      = 1448;
  b.gets         = 5;
  b.max_inflight = 9;
  b.mss_min      = 1200;
  b.mss_max      = 8948;
  a.merge(b);

  return ref.bucket == "bucket" && req.headers.size() == 1U && page.entries.size() == 1U &&
         a.gets == 8U && a.max_inflight == 9U && a.mss_min == 1200U && a.mss_max == 8948U;
}

}  // namespace kvikio::experimental::test
