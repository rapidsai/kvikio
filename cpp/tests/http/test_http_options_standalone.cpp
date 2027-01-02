/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <kvikio/experimental/http_options.hpp>

namespace kvikio::experimental::test {
bool verify_http_options_pure_stl_tu();
}

namespace {

namespace kx = kvikio::experimental;
using namespace std::chrono_literals;

template <typename Fn>
bool throws_not_supported(Fn&& fn)
{
  try {
    fn();
  } catch (std::system_error const& e) {
    return e.code() == std::errc::not_supported;
  }
  return false;
}

TEST(HttpOptionsStandaloneTest, pure_stl_translation_unit_compiles_and_runs)
{
  EXPECT_TRUE(kvikio::experimental::test::verify_http_options_pure_stl_tu());
}

TEST(HttpOptionsStandaloneTest, validate_defaults_and_rejects_out_of_range_fields)
{
  kx::HttpOptions defaults{};
  EXPECT_NO_THROW(defaults.validate());

  // Check representability before converting to the finer steady clock duration.
  auto reject_overflow = [&](auto field, auto value) {
    auto o   = defaults;
    o.*field = value;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  };
  reject_overflow(&kx::HttpOptions::connect_timeout, std::chrono::milliseconds::max());
  reject_overflow(&kx::HttpOptions::upkeep_interval, std::chrono::milliseconds::max());
  reject_overflow(&kx::HttpOptions::conn_max_age, std::chrono::seconds::max());
  reject_overflow(&kx::HttpOptions::dns_ttl, std::chrono::seconds::max());
  if constexpr (std::numeric_limits<long>::digits >= 63) {
    reject_overflow(&kx::HttpOptions::request_timeout_s, std::numeric_limits<long>::max());
    reject_overflow(&kx::HttpOptions::stall_time_s, std::numeric_limits<long>::max());
  }

  {
    auto o              = defaults;
    o.request_timeout_s = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o                    = defaults;
    o.stall_speed_limit_bytes = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o         = defaults;
    o.stall_time_s = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.max_connections = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.max_connections = 4097;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.upkeep_interval = -1ms;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o         = defaults;
    o.conn_max_age = 0s;
    EXPECT_NO_THROW(o.validate());
    o.conn_max_age = -1s;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o               = defaults;
    o.max_retry_attempts = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o                    = defaults;
    o.max_auth_retry_attempts = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o               = defaults;
    o.retry_backoff_base = -1ms;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o         = defaults;
    o.retry_jitter = -1ms;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o              = defaults;
    o.min_segment_bytes = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o              = defaults;
    o.min_segment_bytes = std::size_t{8} << 20;
    o.max_segment_bytes = std::size_t{4} << 20;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o                 = defaults;
    o.receive_buffer_bytes = (std::size_t{16} << 10) - 1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
    o.receive_buffer_bytes = (std::size_t{4} << 20) + 1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.max_recv_iovecs = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
    o.max_recv_iovecs = 1025;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.max_connections = 64;
    o.queue_depth     = 127;
    EXPECT_THROW(o.validate(), std::invalid_argument);
    o.queue_depth = 32769;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o          = defaults;
    o.defer_taskrun = true;
    o.wait_mode     = kx::HttpWaitMode::EPOLL;
    EXPECT_THROW(o.validate(), std::invalid_argument);
    o.wait_mode = kx::HttpWaitMode::URING;
    EXPECT_NO_THROW(o.validate());
    o.sqpoll = true;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o               = defaults;
    o.copy_poll_interval = 0us;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o    = defaults;
    o.dns_ttl = 0s;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o              = defaults;
    o.dns_max_addresses = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
    o.dns_max_addresses = 4097;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.connect_timeout = 0ms;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o             = defaults;
    o.keepalive_idle_s = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o                 = defaults;
    o.keepalive_interval_s = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o            = defaults;
    o.keepalive_count = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o      = defaults;
    o.so_rcvbuf = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o      = defaults;
    o.so_sndbuf = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o         = defaults;
    o.busy_poll_us = -1;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o    = defaults;
    o.min_mtu = 65608;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o                    = defaults;
    o.mtu_reject_max_attempts = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    // fan_out rules: 0 invalid; explicit non-default > num_reactors invalid; default 2 clamps;
    // auto pool (num_reactors == 0) allows any fan_out >= 1.
    auto o    = defaults;
    o.fan_out = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o.num_reactors = 1;
    o.fan_out      = 2;
    EXPECT_NO_THROW(o.validate());

    o.num_reactors = 1;
    o.fan_out      = 3;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o.num_reactors = 0;
    o.fan_out      = 4;
    EXPECT_NO_THROW(o.validate());
  }
  {
    // footer_resolve_max_inflight == 0 (rollback switch) and footer_resolve_stash_budget <
    // footer_probe_bytes are permitted by validate() per spec; only footer_probe_bytes > 1 GiB is
    // rejected here.
    auto o               = defaults;
    o.footer_probe_bytes = 0;
    EXPECT_NO_THROW(o.validate());
    o.footer_resolve_stash_budget = 0;
    EXPECT_NO_THROW(o.validate());

    o.footer_probe_bytes          = std::size_t{512} << 10;
    o.footer_resolve_stash_budget = std::size_t{256} << 10;
    EXPECT_NO_THROW(o.validate());

    o.footer_resolve_max_inflight = 0;
    EXPECT_NO_THROW(o.validate());

    o.footer_probe_bytes          = (std::size_t{1024} << 20) + 1;
    o.footer_resolve_stash_budget = kx::HttpOptions::footer_resolve_auto;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o             = defaults;
    o.list_max_matches = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o             = defaults;
    o.list_max_scanned = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    // Valid and invalid TLS version bounds & invalid cast enum values
    auto o            = defaults;
    o.tls.min_version = kx::TlsVersionBound::TLS_1_2;
    o.tls.max_version = kx::TlsVersionBound::TLS_1_2;
    EXPECT_NO_THROW(o.validate());

    o.tls.min_version = kx::TlsVersionBound::TLS_1_2;
    o.tls.max_version = kx::TlsVersionBound::TLS_1_3;
    EXPECT_NO_THROW(o.validate());

    o.tls.min_version = kx::TlsVersionBound::TLS_1_3;
    o.tls.max_version = kx::TlsVersionBound::TLS_1_3;
    EXPECT_NO_THROW(o.validate());

    o.tls.min_version = kx::TlsVersionBound::TLS_1_3;
    o.tls.max_version = kx::TlsVersionBound::TLS_1_2;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o           = defaults;
    o.wait_mode = static_cast<kx::HttpWaitMode>(99);
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                 = defaults;
    o.tls.min_version = static_cast<kx::TlsVersionBound>(99);
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                 = defaults;
    o.tls.max_version = static_cast<kx::TlsVersionBound>(99);
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o          = defaults;
    o.tls.ktls = static_cast<kx::KtlsMode>(99);
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                 = defaults;
    o.tls.fallback_rx = static_cast<kx::HttpTlsUserSpaceRx>(99);
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                    = defaults;
    o.tls.recv_placement = static_cast<kx::HttpRecvPlacement>(99);
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    auto o                           = defaults;
    o.tls.session_cache              = true;
    o.tls.session_cache_per_endpoint = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    // mTLS client cert and key must be configured as a pair
    auto o                 = defaults;
    o.tls.client_cert_file = "/etc/ssl/client.pem";
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                     = defaults;
    o.tls.client_key_file = "/etc/ssl/client.key";
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                      = defaults;
    o.tls.client_cert_file = "/etc/ssl/client.pem";
    o.tls.client_key_file  = "/etc/ssl/client.key";
    EXPECT_NO_THROW(o.validate());
  }
  {
    // host_staging positive and negative invariants
    alignas(4096) std::array<std::byte, 4U * 4096U> slab{};
    void* const p0 = slab.data();
    void* const p1 = slab.data() + 4096U;
    void* const p2 = slab.data() + 8192U;

    // Positive: budget_bytes > 0 with auto num_reactors == 0 and explicit num_reactors > 0
    {
      auto o                      = defaults;
      o.num_reactors              = 0;
      o.host_staging.budget_bytes = std::size_t{2} << 20;
      o.host_staging.block_bytes  = std::size_t{1} << 20;
      EXPECT_NO_THROW(o.validate());

      o.num_reactors = 2;
      EXPECT_NO_THROW(o.validate());
    }

    // Positive: valid 4 KiB-aligned non-overlapping caller blocks (unsorted adjacent) + owner
    {
      auto o                      = defaults;
      o.num_reactors              = 2;
      o.host_staging.block_bytes  = 4096;
      o.host_staging.blocks       = {p2, p0, p1};
      o.host_staging.blocks_owner = std::make_shared<int>(42);
      EXPECT_NO_THROW(o.validate());
    }

    // Negative: both budget_bytes and blocks set
    auto o                      = defaults;
    o.host_staging.budget_bytes = std::size_t{2} << 20;
    o.host_staging.blocks       = {p0};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: blocks_owner without blocks
    o                           = defaults;
    o.host_staging.blocks_owner = std::make_shared<int>(1);
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: block_bytes == 0 with budget_bytes > 0 or with blocks
    o                           = defaults;
    o.host_staging.budget_bytes = std::size_t{2} << 20;
    o.host_staging.block_bytes  = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                          = defaults;
    o.host_staging.blocks      = {p0};
    o.host_staging.block_bytes = 0;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: misaligned block_bytes with budget_bytes or with blocks
    o                           = defaults;
    o.host_staging.budget_bytes = std::size_t{2} << 20;
    o.host_staging.block_bytes  = 1000;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o                          = defaults;
    o.host_staging.blocks      = {p0};
    o.host_staging.block_bytes = 1000;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: budget_bytes < block_bytes
    o                           = defaults;
    o.host_staging.budget_bytes = 4096;
    o.host_staging.block_bytes  = 8192;
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: null pointer in blocks
    o                          = defaults;
    o.host_staging.block_bytes = 4096;
    o.host_staging.blocks      = {nullptr};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: fewer blocks than explicit num_reactors
    o                          = defaults;
    o.num_reactors             = 2;
    o.host_staging.block_bytes = 4096;
    o.host_staging.blocks      = {p0};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: misaligned block pointer
    o                          = defaults;
    o.host_staging.block_bytes = 4096;
    o.host_staging.blocks      = {slab.data() + 1U};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: duplicate block pointers
    o                          = defaults;
    o.host_staging.block_bytes = 4096;
    o.host_staging.blocks      = {p0, p0};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: partially overlapping blocks ([0, 8192) vs [4096, 12288))
    o                          = defaults;
    o.host_staging.block_bytes = 8192;
    o.host_staging.blocks      = {p1, p0};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: address wraparound (addr + block_bytes overflows uintptr_t)
    o                          = defaults;
    o.host_staging.block_bytes = 8192;
    auto const high_aligned    = static_cast<std::uintptr_t>(
      std::numeric_limits<std::uintptr_t>::max() & ~std::uintptr_t{4095});
    o.host_staging.blocks = {reinterpret_cast<void*>(high_aligned)};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: size_t multiplication overflow on blocks.size() * block_bytes
    o                          = defaults;
    o.host_staging.block_bytes = std::numeric_limits<std::size_t>::max() & ~std::size_t{4095};
    o.host_staging.blocks      = {p0, p1};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    // Negative: size_t multiplication overflow on (budget_bytes / block_bytes) * num_reactors *
    // block_bytes
    o                           = defaults;
    o.num_reactors              = 2;
    o.host_staging.block_bytes  = 4096;
    o.host_staging.budget_bytes = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
  {
    // default_headers syntax & controlled-header ban
    auto o            = defaults;
    o.default_headers = {kx::HttpHeader{"X-Tenant-Id", "tenant-1"},
                         kx::HttpHeader{"Host", "example.com:8443"},
                         kx::HttpHeader{"Authorization", "Bearer tok"}};
    EXPECT_NO_THROW(o.validate());

    o.default_headers = {kx::HttpHeader{"Range", "bytes=0-10"}};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o.default_headers = {kx::HttpHeader{"X-Bad Name", "v"}};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o.default_headers = {kx::HttpHeader{"X-Inject", "ok\r\nEvil: 1"}};
    EXPECT_THROW(o.validate(), std::invalid_argument);

    o.default_headers = {kx::HttpHeader{"Host", "bad host"}};
    EXPECT_THROW(o.validate(), std::invalid_argument);
  }
}

TEST(HttpOptionsStandaloneTest, object_changed_and_credential_errors_redact_http_queries)
{
  {
    std::string const url =
      "https://store.example/data/part.parquet?X-Amz-Signature=supersecret&foo=bar#frag";
    kx::ObjectChangedError err{url, "\"v1\"", "\"v2\""};
    EXPECT_EQ(err.object_path(), url);
    EXPECT_EQ(err.expected_tag(), "\"v1\"");
    EXPECT_EQ(err.observed_tag(), "\"v2\"");
    std::string_view const what{err.what()};
    EXPECT_NE(what.find("https://store.example/data/part.parquet"), std::string_view::npos);
    EXPECT_EQ(what.find("supersecret"), std::string_view::npos);
    EXPECT_EQ(what.find("X-Amz-Signature"), std::string_view::npos);
    EXPECT_EQ(what.find("frag"), std::string_view::npos);
    EXPECT_NE(what.find("differs"), std::string_view::npos);
  }
  {
    std::string const s3 = "s3://my-bucket/dir/file?version=1#literal";
    kx::ObjectChangedError err{s3, "\"v1\"", ""};
    EXPECT_EQ(err.object_path(), s3);
    std::string_view const what{err.what()};
    EXPECT_NE(what.find(s3), std::string_view::npos);
    EXPECT_NE(what.find("no matching validator"), std::string_view::npos);
  }
  {
    kx::CredentialError err1{
      std::string{"auth failed for https://host.example/obj?token=secret&x=1 (403) and "
                  "s3://bucket/key?v=1"}};
    std::string_view const w1{err1.what()};
    EXPECT_NE(w1.find("https://host.example/obj (403)"), std::string_view::npos);
    EXPECT_EQ(w1.find("secret"), std::string_view::npos);
    EXPECT_NE(w1.find("s3://bucket/key?v=1"), std::string_view::npos);

    kx::CredentialError err2{"HTTP://example.com:8080/p?sig=leak"};
    std::string_view const w2{err2.what()};
    EXPECT_EQ(w2, "HTTP://example.com:8080/p");

    kx::CredentialError quoted{
      "denied https://host/O'Neil?sig=SECRET and https://h/k?q='a&sig=SECRET"};
    EXPECT_STREQ(quoted.what(), "denied https://host/O'Neil and https://h/k");

    kx::CredentialError wrapped{
      R"(denied "https://h/k?name="a"&sig=SECRET" and <https://h/a<b>c?sig=SECRET>)"};
    EXPECT_STREQ(wrapped.what(), R"(denied "https://h/k" and <https://h/a<b>c>)");

    kx::CredentialError err_null{static_cast<char const*>(nullptr)};
    EXPECT_EQ(std::string_view{err_null.what()}, "");
  }
}

TEST(HttpOptionsStandaloneTest, request_authorizer_defaults)
{
  kx::RequestAuthorizer base{};
  EXPECT_FALSE(base.handles_url_auth());
  EXPECT_THROW((void)base.authorize(kx::ObjectRef{"b", "k"}, kx::HttpMethod::GET, 5s),
               kx::CredentialError);
  EXPECT_THROW((void)base.authorize_list("b", "list-type=2", 5s), kx::CredentialError);

  auto const passthrough =
    base.authorize_url("https://example.com/a/b?sig=1", kx::HttpMethod::GET, 5s);
  EXPECT_EQ(passthrough.url, "https://example.com/a/b?sig=1");
  EXPECT_TRUE(passthrough.headers.empty());
}

TEST(HttpOptionsStandaloneTest, explicit_reactor_count_and_cpu_ids)
{
  kx::HttpOptions opts;
  opts.cpus         = {3, 1};
  opts.num_reactors = 4;
  EXPECT_NO_THROW(opts.validate());
  opts.cpus[0] = -1;
  EXPECT_THROW(opts.validate(), std::invalid_argument);
}

TEST(HttpOptionsStandaloneTest, planned_cpus_and_sigv4_match_build_feature)
{
  kx::HttpOptions opts{};
  opts.pin_to_irq_cpus = false;
  kx::S3Credentials creds{"AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", ""};

#ifdef KVIKIO_IO_URING_HTTP_FOUND
  EXPECT_TRUE(kx::planned_http_reactor_cpus(opts).empty());

  auto const default_cpus = kx::planned_http_reactor_cpus(kx::HttpOptions{});
  EXPECT_TRUE(std::is_sorted(default_cpus.begin(), default_cpus.end()));
  EXPECT_EQ(std::adjacent_find(default_cpus.begin(), default_cpus.end()), default_cpus.end());
  for (int const cpu : default_cpus) {
    EXPECT_GE(cpu, 0);
  }

  kx::HttpOptions bad{};
  bad.max_connections = 0;
  EXPECT_THROW((void)kx::planned_http_reactor_cpus(bad), std::invalid_argument);

  kx::SigV4PresignedAuthorizer presigned{creds, "us-east-1", "https://s3.us-east-1.amazonaws.com"};
  auto const p_req =
    presigned.authorize(kx::ObjectRef{"bucket", "a/b.parquet"}, kx::HttpMethod::GET, 60s);
  EXPECT_NE(p_req.url.find("https://s3.us-east-1.amazonaws.com/bucket/a/b.parquet?"),
            std::string::npos);
  EXPECT_NE(p_req.url.find("X-Amz-Signature="), std::string::npos);
  EXPECT_TRUE(p_req.headers.empty());

  kx::SigV4HeaderAuthorizer header{creds, "us-east-1", "https://s3.us-east-1.amazonaws.com:443"};
  auto const h_req =
    header.authorize(kx::ObjectRef{"bucket", "a/b.parquet"}, kx::HttpMethod::HEAD, 60s);
  EXPECT_EQ(h_req.url, "https://s3.us-east-1.amazonaws.com/bucket/a/b.parquet");
  EXPECT_GE(h_req.headers.size(), 4U);
#else
  EXPECT_TRUE(throws_not_supported([&] { (void)kx::planned_http_reactor_cpus(opts); }));
  EXPECT_TRUE(throws_not_supported([&] {
    kx::SigV4PresignedAuthorizer authorizer{
      creds, "us-east-1", "https://s3.us-east-1.amazonaws.com"};
  }));
  EXPECT_TRUE(throws_not_supported([&] {
    kx::SigV4HeaderAuthorizer authorizer{creds, "us-east-1", "https://s3.us-east-1.amazonaws.com"};
  }));
#endif
}

}  // namespace
