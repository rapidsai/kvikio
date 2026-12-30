/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_http_dns.cpp
 * @brief Unit tests for `net::dns_resolver` and its `shared_services` integration.
 */

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/errc.hpp"
#include "experimental/http/net/dns_resolver.hpp"
#include "experimental/http/net/shared_services.hpp"

namespace {

namespace net  = kvikio::experimental::detail::net;
namespace http = kvikio::experimental::detail::http;
namespace tls  = kvikio::experimental::detail::tls;
using namespace std::chrono_literals;

std::uint64_t mono_ns() noexcept
{
  timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

sockaddr_storage make_ipv4(char const* ip, std::uint16_t port)
{
  sockaddr_storage out{};
  auto* sin       = reinterpret_cast<sockaddr_in*>(&out);
  sin->sin_family = AF_INET;
  sin->sin_port   = htons(port);
  EXPECT_EQ(::inet_pton(AF_INET, ip, &sin->sin_addr), 1);
  return out;
}

sockaddr_storage make_ipv6(char const* ip, std::uint16_t port)
{
  sockaddr_storage out{};
  auto* sin6        = reinterpret_cast<sockaddr_in6*>(&out);
  sin6->sin6_family = AF_INET6;
  sin6->sin6_port   = htons(port);
  EXPECT_EQ(::inet_pton(AF_INET6, ip, &sin6->sin6_addr), 1);
  return out;
}

struct pick_wait_result {
  net::dns_resolver::status st{net::dns_resolver::status::pending};
  sockaddr_storage addr{};
  socklen_t len{0};
};

struct thread_pool_guard {
  std::atomic<bool>& stop;
  std::vector<std::thread> threads;

  explicit thread_pool_guard(std::atomic<bool>& s) noexcept : stop(s) {}
  ~thread_pool_guard()
  {
    stop.store(true, std::memory_order_release);
    for (auto& t : threads) {
      if (t.joinable()) { t.join(); }
    }
  }
  thread_pool_guard(thread_pool_guard const&)            = delete;
  thread_pool_guard& operator=(thread_pool_guard const&) = delete;
};

struct temp_dir_guard {
  std::filesystem::path path;
  explicit temp_dir_guard(std::filesystem::path p) : path(std::move(p)) {}
  ~temp_dir_guard()
  {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
  temp_dir_guard(temp_dir_guard const&)            = delete;
  temp_dir_guard& operator=(temp_dir_guard const&) = delete;
};

pick_wait_result wait_for_pick(net::dns_resolver& r,
                               std::uint32_t handle,
                               std::chrono::milliseconds timeout = 5000ms)
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    sockaddr_storage out{};
    socklen_t len{0};
    auto const st = r.pick(handle, out, len, mono_ns());
    if (st != net::dns_resolver::status::pending) { return {st, out, len}; }
    std::this_thread::sleep_for(2ms);
  }
  return {net::dns_resolver::status::pending, {}, 0};
}

TEST(HttpDnsTest, ParseIpLiteralFormatAndSameAddress)
{
  sockaddr_storage out{};
  socklen_t len{0};

  ASSERT_TRUE(net::parse_ip_literal("127.0.0.1", 8080, out, len));
  EXPECT_EQ(out.ss_family, AF_INET);
  EXPECT_EQ(len, static_cast<socklen_t>(sizeof(sockaddr_in)));
  EXPECT_EQ(net::sockaddr_length(out), len);
  EXPECT_EQ(net::format_address(out), "127.0.0.1:8080");
  EXPECT_TRUE(net::same_address(out, make_ipv4("127.0.0.1", 8080)));
  EXPECT_FALSE(net::same_address(out, make_ipv4("127.0.0.1", 8081)));

  ASSERT_TRUE(net::parse_ip_literal("::1", 443, out, len));
  EXPECT_EQ(out.ss_family, AF_INET6);
  EXPECT_EQ(len, static_cast<socklen_t>(sizeof(sockaddr_in6)));
  EXPECT_EQ(net::format_address(out), "[::1]:443");
  EXPECT_TRUE(net::same_address(out, make_ipv6("::1", 443)));

  ASSERT_TRUE(net::parse_ip_literal("[2001:db8::1]", 9000, out, len));
  EXPECT_EQ(out.ss_family, AF_INET6);
  EXPECT_EQ(net::format_address(out), "[2001:db8::1]:9000");

  // Reject malformed / non-literal / embedded NUL / bracketed IPv4.
  EXPECT_FALSE(net::parse_ip_literal("", 80, out, len));
  EXPECT_FALSE(net::parse_ip_literal("example.com", 80, out, len));
  EXPECT_FALSE(net::parse_ip_literal("[127.0.0.1]", 80, out, len));
  EXPECT_FALSE(net::parse_ip_literal("[::1", 80, out, len));
  EXPECT_FALSE(net::parse_ip_literal("[]", 80, out, len));
  EXPECT_FALSE(net::parse_ip_literal(std::string_view{"127.0.0.1\0bad", 13}, 80, out, len));
  EXPECT_FALSE(net::parse_ip_literal(std::string(200, '1'), 80, out, len));
}

TEST(HttpDnsTest, AsyncResolutionRoundRobinAndReuseOfHandle)
{
  struct state {
    std::atomic<int> calls{0};
  } st;

  net::dns_options opts{};
  opts.lookup_ctx = &st;
  opts.lookup =
    [](void* ctx, char const* host, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    auto* s = static_cast<state*>(ctx);
    s->calls.fetch_add(1);
    EXPECT_STREQ(host, "s3.example.test");
    out.push_back(make_ipv4("10.0.0.1", port));
    out.push_back(make_ipv4("10.0.0.2", port));
    out.push_back(make_ipv4("10.0.0.3", port));
    return 0;
  };

  net::dns_resolver r{opts};
  EXPECT_TRUE(r.thread_started());

  std::error_code ec;
  auto const h1 = r.intern("s3.example.test", 443, ec);
  ASSERT_NE(h1, net::dns_resolver::invalid);
  EXPECT_FALSE(ec);
  EXPECT_EQ(r.intern("s3.example.test", 443, ec), h1);

  auto const first = wait_for_pick(r, h1);
  ASSERT_EQ(first.st, net::dns_resolver::status::ok);
  EXPECT_EQ(r.address_count(h1), 3u);
  EXPECT_EQ(st.calls.load(), 1);
  EXPECT_EQ(r.lookups(), 1u);

  std::vector<std::string> seen;
  seen.push_back(net::format_address(first.addr));
  for (int i = 0; i < 5; ++i) {
    sockaddr_storage out{};
    socklen_t len{0};
    ASSERT_EQ(r.pick(h1, out, len, mono_ns()), net::dns_resolver::status::ok);
    seen.push_back(net::format_address(out));
  }
  EXPECT_EQ(seen[0], "10.0.0.1:443");
  EXPECT_EQ(seen[1], "10.0.0.2:443");
  EXPECT_EQ(seen[2], "10.0.0.3:443");
  EXPECT_EQ(seen[3], "10.0.0.1:443");
  EXPECT_EQ(seen[4], "10.0.0.2:443");
  EXPECT_EQ(seen[5], "10.0.0.3:443");
}

TEST(HttpDnsTest, AccumulateMergesDeduplicatesCapsAndAgesOut)
{
  struct state {
    std::atomic<int> round{0};
    std::atomic<bool> allow_age_out{false};
  } st;

  net::dns_options opts{};
  opts.ttl           = 30ms;
  opts.accumulate    = true;
  opts.max_addresses = 4;
  opts.accum_max_age = 150ms;
  opts.lookup_ctx    = &st;
  opts.lookup =
    [](void* ctx, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    auto* s     = static_cast<state*>(ctx);
    int const n = s->round.fetch_add(1);
    if (n == 0) {
      out.push_back(make_ipv4("10.1.0.1", port));
      out.push_back(make_ipv4("10.1.0.2", port));
    } else if (!s->allow_age_out.load(std::memory_order_acquire)) {
      out.push_back(make_ipv4("10.1.0.2", port));
      out.push_back(make_ipv4("10.1.0.3", port));
      out.push_back(make_ipv4("10.1.0.4", port));
      out.push_back(make_ipv4("10.1.0.5", port));
    } else {
      out.push_back(make_ipv4("10.1.0.9", port));
    }
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("accum.test", 443);
  ASSERT_NE(h, net::dns_resolver::invalid);

  auto const init = wait_for_pick(r, h);
  ASSERT_EQ(init.st, net::dns_resolver::status::ok);
  EXPECT_EQ(r.address_count(h), 2u);

  // Wait for round 1's merged & capped snapshot to be published (must exceed round 0's 2 addrs
  // and cap at max_addresses == 4).
  auto const dl1 = std::chrono::steady_clock::now() + 2000ms;
  while (r.address_count(h) <= 2u && std::chrono::steady_clock::now() < dl1) {
    sockaddr_storage out{};
    socklen_t len{0};
    (void)r.pick(h, out, len, mono_ns());
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_GT(r.address_count(h), 2u);
  EXPECT_EQ(r.address_count(h), 4u);

  // Advance to age-out phase where only 10.1.0.9 is returned; wait past accum_max_age.
  st.allow_age_out.store(true, std::memory_order_release);
  auto const dl2 = std::chrono::steady_clock::now() + 2000ms;
  bool only_nine = false;
  while (std::chrono::steady_clock::now() < dl2) {
    sockaddr_storage out{};
    socklen_t len{0};
    if (r.pick(h, out, len, mono_ns()) == net::dns_resolver::status::ok &&
        r.address_count(h) == 1u && net::format_address(out) == "10.1.0.9:443") {
      only_nine = true;
      break;
    }
    std::this_thread::sleep_for(10ms);
  }
  EXPECT_TRUE(only_nine);
}

TEST(HttpDnsTest, BenchingSkipsDeadIpFallsBackWhenAllBenchedAndExpires)
{
  net::dns_options opts{};
  opts.ttl = 60s;
  opts.lookup =
    [](void*, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    out.push_back(make_ipv4("10.2.0.1", port));
    out.push_back(make_ipv4("10.2.0.2", port));
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("bench.test", 443);
  ASSERT_EQ(wait_for_pick(r, h).st, net::dns_resolver::status::ok);

  auto const ip1 = make_ipv4("10.2.0.1", 443);
  auto const ip2 = make_ipv4("10.2.0.2", 443);
  auto const now = mono_ns();
  r.bench(h, ip1, 80ms, now);

  for (int i = 0; i < 6; ++i) {
    sockaddr_storage out{};
    socklen_t len{0};
    ASSERT_EQ(r.pick(h, out, len, now + 1'000'000ULL), net::dns_resolver::status::ok);
    EXPECT_EQ(net::format_address(out), "10.2.0.2:443");
  }

  // Bench second IP too: must fall back to round-robin rather than failing!
  r.bench(h, ip2, 80ms, now);
  bool saw_ip1 = false;
  bool saw_ip2 = false;
  for (int i = 0; i < 6; ++i) {
    sockaddr_storage out{};
    socklen_t len{0};
    ASSERT_EQ(r.pick(h, out, len, now + 2'000'000ULL), net::dns_resolver::status::ok);
    auto const s = net::format_address(out);
    if (s == "10.2.0.1:443") { saw_ip1 = true; }
    if (s == "10.2.0.2:443") { saw_ip2 = true; }
  }
  EXPECT_TRUE(saw_ip1);
  EXPECT_TRUE(saw_ip2);

  // All cached addresses failed. Retry discovery well before the 60 s TTL.
  auto const deadline = std::chrono::steady_clock::now() + 1s;
  while (r.lookups() == 1 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_GT(r.lookups(), 1U);

  // Past bench duration (virtual time now + 100ms), ip1 is unbenched again.
  auto const later = now + 100'000'000ULL;
  r.bench(h, ip2, 80ms, later);
  for (int i = 0; i < 4; ++i) {
    sockaddr_storage out{};
    socklen_t len{0};
    ASSERT_EQ(r.pick(h, out, len, later + 1'000'000ULL), net::dns_resolver::status::ok);
    EXPECT_EQ(net::format_address(out), "10.2.0.1:443");
  }
}

TEST(HttpDnsTest, LookupFailureRecoveryAndStaleSnapshotPreservation)
{
  struct state {
    std::atomic<bool> fail_now{true};
    std::atomic<int> calls{0};
  } st;

  net::dns_options opts{};
  opts.ttl        = 30ms;
  opts.min_retry  = 25ms;
  opts.max_retry  = 100ms;
  opts.lookup_ctx = &st;
  opts.lookup =
    [](void* ctx, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    auto* s = static_cast<state*>(ctx);
    s->calls.fetch_add(1);
    if (s->fail_now.load()) { return EIO; }
    out.push_back(make_ipv4("10.3.0.1", port));
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("flaky.test", 443);

  // Initial failure reports status::failed.
  auto const failed = wait_for_pick(r, h);
  EXPECT_EQ(failed.st, net::dns_resolver::status::failed);
  EXPECT_GE(r.failures(), 1u);

  // Flip to succeed: retry backoff should recover.
  st.fail_now.store(false);
  auto const dl1 = std::chrono::steady_clock::now() + 2000ms;
  bool recovered = false;
  while (std::chrono::steady_clock::now() < dl1) {
    sockaddr_storage out{};
    socklen_t len{0};
    if (r.pick(h, out, len, mono_ns()) == net::dns_resolver::status::ok) {
      EXPECT_EQ(net::format_address(out), "10.3.0.1:443");
      recovered = true;
      break;
    }
    std::this_thread::sleep_for(10ms);
  }
  ASSERT_TRUE(recovered);

  // Flip back to failing: refresh keeps the stale good snapshot alive!
  auto const fail_before = r.failures();
  st.fail_now.store(true, std::memory_order_release);
  auto const dl2 = std::chrono::steady_clock::now() + 2000ms;
  while (r.failures() == fail_before && std::chrono::steady_clock::now() < dl2) {
    sockaddr_storage out{};
    socklen_t len{0};
    EXPECT_EQ(r.pick(h, out, len, mono_ns()), net::dns_resolver::status::ok);
    EXPECT_EQ(net::format_address(out), "10.3.0.1:443");
    std::this_thread::sleep_for(10ms);
  }
  EXPECT_GT(r.failures(), fail_before);

  sockaddr_storage out{};
  socklen_t len{0};
  EXPECT_EQ(r.pick(h, out, len, mono_ns()), net::dns_resolver::status::ok);
  EXPECT_EQ(net::format_address(out), "10.3.0.1:443");
}

TEST(HttpDnsTest, TableFullReturnsNonRetriableErrorWithoutDisturbingExistingEntries)
{
  net::dns_options opts{};
  opts.ttl = 60s;
  opts.lookup =
    [](void*, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    out.push_back(make_ipv4("10.9.0.1", port));
    return 0;
  };

  net::dns_resolver r{opts};

  // Fill all 256 fixed slots.
  std::vector<std::uint32_t> handles;
  handles.reserve(net::dns_resolver::max_hosts);
  for (std::size_t i = 0; i < net::dns_resolver::max_hosts; ++i) {
    std::error_code ec;
    auto const h = r.intern("host-" + std::to_string(i) + ".test", 443, ec);
    ASSERT_NE(h, net::dns_resolver::invalid) << "entry " << i;
    ASSERT_FALSE(ec) << "entry " << i;
    handles.push_back(h);
  }
  ASSERT_EQ(wait_for_pick(r, handles.front()).st, net::dns_resolver::status::ok);
  ASSERT_EQ(wait_for_pick(r, handles.back()).st, net::dns_resolver::status::ok);

  // 257th distinct endpoint fails immediately with non-retriable errc::dns_table_full.
  std::error_code ec;
  EXPECT_EQ(r.intern("overflow-host.test", 443, ec), net::dns_resolver::invalid);
  EXPECT_EQ(ec, http::make_error_code(http::errc::dns_table_full));
  EXPECT_FALSE(http::is_retriable(ec));

  // Existing endpoints still intern to their existing handles and pick cleanly.
  ec.clear();
  EXPECT_EQ(r.intern("host-0.test", 443, ec), handles.front());
  EXPECT_FALSE(ec);
  EXPECT_EQ(r.intern("host-255.test", 443, ec), handles.back());
  EXPECT_FALSE(ec);

  sockaddr_storage out{};
  socklen_t len{0};
  EXPECT_EQ(r.pick(handles.front(), out, len, mono_ns()), net::dns_resolver::status::ok);
  EXPECT_EQ(r.pick(handles.back(), out, len, mono_ns()), net::dns_resolver::status::ok);
}

TEST(HttpDnsTest, ConcurrentPickersAndRefreshesAreThreadSafe)
{
  struct state {
    std::atomic<int> tick{0};
  } st;

  net::dns_options opts{};
  opts.ttl           = 20ms;
  opts.accumulate    = true;
  opts.max_addresses = 8;
  opts.lookup_ctx    = &st;
  opts.lookup =
    [](void* ctx, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    int const t = static_cast<state*>(ctx)->tick.fetch_add(1);
    out.push_back(make_ipv4("10.4.0.1", port));
    out.push_back(make_ipv4((t % 2 == 0) ? "10.4.0.2" : "10.4.0.3", port));
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("concurrent.test", 443);
  ASSERT_EQ(wait_for_pick(r, h).st, net::dns_resolver::status::ok);

  std::atomic<bool> stop{false};
  std::atomic<std::size_t> picks{0};
  {
    thread_pool_guard pool{stop};
    pool.threads.reserve(4);
    for (int t = 0; t < 4; ++t) {
      pool.threads.emplace_back([&] {
        while (!stop.load(std::memory_order_relaxed)) {
          sockaddr_storage out{};
          socklen_t len{0};
          auto const res = r.pick(h, out, len, mono_ns());
          EXPECT_EQ(res, net::dns_resolver::status::ok);
          EXPECT_EQ(out.ss_family, AF_INET);
          picks.fetch_add(1, std::memory_order_relaxed);
        }
      });
    }
    std::this_thread::sleep_for(120ms);
  }
  EXPECT_GT(picks.load(), 100u);
}

TEST(HttpDnsTest, ConcurrentInternAndBenchAreThreadSafe)
{
  net::dns_options opts{};
  opts.ttl = 20ms;
  opts.lookup =
    [](void*, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    out.push_back(make_ipv4("10.5.0.1", port));
    out.push_back(make_ipv4("10.5.0.2", port));
    out.push_back(make_ipv4("10.5.0.3", port));
    return 0;
  };

  // 1) Racing same-host intern() across 8 threads yields the exact same handle, while concurrent
  //    bench() and pick() execute cleanly under TSAN.
  {
    net::dns_resolver r{opts};
    std::array<std::atomic<std::uint32_t>, 8> handles{};
    for (auto& h : handles) {
      h.store(net::dns_resolver::invalid);
    }
    std::atomic<bool> stop{false};
    {
      thread_pool_guard pool{stop};
      pool.threads.reserve(8);
      for (std::size_t t = 0; t < 8; ++t) {
        pool.threads.emplace_back([&, t] {
          std::error_code ec;
          auto const h = r.intern("race-same.test", 443, ec);
          EXPECT_FALSE(ec);
          EXPECT_NE(h, net::dns_resolver::invalid);
          handles[t].store(h, std::memory_order_release);
          auto const ip1 = make_ipv4("10.5.0.1", 443);
          auto const ip2 = make_ipv4("10.5.0.2", 443);
          for (int i = 0; i < 200; ++i) {
            auto const now = mono_ns();
            r.bench(h, (i % 2 == 0) ? ip1 : ip2, 5ms, now);
            sockaddr_storage out{};
            socklen_t len{0};
            auto const st = r.pick(h, out, len, now);
            EXPECT_TRUE(st == net::dns_resolver::status::ok ||
                        st == net::dns_resolver::status::pending);
          }
        });
      }
    }
    auto const expected = handles[0].load(std::memory_order_acquire);
    ASSERT_NE(expected, net::dns_resolver::invalid);
    for (std::size_t t = 1; t < 8; ++t) {
      EXPECT_EQ(handles[t].load(std::memory_order_acquire), expected);
    }
  }

  // 2) Racing distinct-host intern() across 4 threads exceeding the 256-entry cap assigns exactly
  //    256 unique handles and fails the remainder with errc::dns_table_full.
  {
    net::dns_resolver r{opts};
    constexpr std::size_t num_threads      = 4;
    constexpr std::size_t hosts_per_thread = 80;  // 320 > 256
    std::atomic<std::size_t> succeeded{0};
    std::atomic<std::size_t> table_full{0};
    std::mutex handles_mu;
    std::set<std::uint32_t> unique_handles;
    std::atomic<bool> stop{false};
    {
      thread_pool_guard pool{stop};
      pool.threads.reserve(num_threads);
      for (std::size_t t = 0; t < num_threads; ++t) {
        pool.threads.emplace_back([&, t] {
          for (std::size_t i = 0; i < hosts_per_thread; ++i) {
            std::error_code ec;
            auto const h =
              r.intern("distinct-" + std::to_string(t) + "-" + std::to_string(i) + ".test", 80, ec);
            if (h != net::dns_resolver::invalid) {
              EXPECT_FALSE(ec);
              succeeded.fetch_add(1, std::memory_order_relaxed);
              std::lock_guard<std::mutex> g(handles_mu);
              unique_handles.insert(h);
            } else {
              EXPECT_EQ(ec, http::make_error_code(http::errc::dns_table_full));
              table_full.fetch_add(1, std::memory_order_relaxed);
            }
          }
        });
      }
    }
    EXPECT_EQ(succeeded.load(), net::dns_resolver::max_hosts);
    EXPECT_EQ(unique_handles.size(), net::dns_resolver::max_hosts);
    EXPECT_EQ(table_full.load(), num_threads * hosts_per_thread - net::dns_resolver::max_hosts);
  }
}

TEST(HttpDnsTest, RealGetaddrinfoLocalhostResolvesLoopback)
{
  net::dns_resolver r{};
  std::error_code ec;
  auto const h = r.intern("localhost", 8080, ec);
  ASSERT_NE(h, net::dns_resolver::invalid);
  ASSERT_FALSE(ec);

  auto const res = wait_for_pick(r, h);
  ASSERT_EQ(res.st, net::dns_resolver::status::ok);
  EXPECT_GE(r.address_count(h), 1u);
  auto const formatted = net::format_address(res.addr);
  EXPECT_TRUE(formatted == "127.0.0.1:8080" || formatted == "[::1]:8080")
    << "unexpected localhost address: " << formatted;
}

TEST(HttpDnsTest, NonAccumulateReplacesPreviousSetAndCapsAtMaxAddresses)
{
  struct state {
    std::atomic<bool> phase2{false};
  } st;

  net::dns_options opts{};
  opts.ttl           = 30ms;
  opts.accumulate    = false;
  opts.max_addresses = 2;
  opts.lookup_ctx    = &st;
  opts.lookup =
    [](void* ctx, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    auto* s = static_cast<state*>(ctx);
    if (!s->phase2.load(std::memory_order_acquire)) {
      out.push_back(make_ipv4("10.6.0.1", port));
      out.push_back(make_ipv4("10.6.0.1", port));  // duplicate
      out.push_back(make_ipv4("10.6.0.2", port));
      out.push_back(make_ipv4("10.6.0.3", port));
      out.push_back(make_ipv4("10.6.0.4", port));
    } else {
      out.push_back(make_ipv4("10.6.0.9", port));
    }
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("replace.test", 443);
  ASSERT_NE(h, net::dns_resolver::invalid);

  auto const init = wait_for_pick(r, h);
  ASSERT_EQ(init.st, net::dns_resolver::status::ok);
  EXPECT_EQ(r.address_count(h), 2u);

  st.phase2.store(true, std::memory_order_release);
  auto const dl = std::chrono::steady_clock::now() + 2000ms;
  bool replaced = false;
  while (std::chrono::steady_clock::now() < dl) {
    sockaddr_storage out{};
    socklen_t len{0};
    if (r.pick(h, out, len, mono_ns()) == net::dns_resolver::status::ok &&
        r.address_count(h) == 1u && net::format_address(out) == "10.6.0.9:443") {
      replaced = true;
      break;
    }
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_TRUE(replaced);
}

TEST(HttpDnsTest, IdleStopHaltsRefreshesWhenUnpickedAndResumesOnPick)
{
  net::dns_options opts{};
  opts.ttl       = 30ms;
  opts.idle_stop = 60ms;
  opts.lookup =
    [](void*, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    out.push_back(make_ipv4("10.7.0.1", port));
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("idle-stop.test", 443);
  ASSERT_EQ(wait_for_pick(r, h).st, net::dns_resolver::status::ok);

  // Stop picking and wait past idle_stop + one refresh cycle so last_pick < resolved_at_ns.
  std::this_thread::sleep_for(130ms);
  auto const lookups_while_idle = r.lookups();
  std::this_thread::sleep_for(150ms);
  EXPECT_EQ(r.lookups(), lookups_while_idle) << "resolver kept refreshing after idle_stop elapsed";

  // Picking again past TTL sets e.refresh and resumes background refresh.
  sockaddr_storage out{};
  socklen_t len{0};
  ASSERT_EQ(r.pick(h, out, len, mono_ns()), net::dns_resolver::status::ok);
  auto const dl = std::chrono::steady_clock::now() + 2000ms;
  while (r.lookups() == lookups_while_idle && std::chrono::steady_clock::now() < dl) {
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_GT(r.lookups(), lookups_while_idle);
}

TEST(HttpDnsTest, ResolverThreadRecoversFromLookupOomException)
{
  struct state {
    std::atomic<int> calls{0};
  } st;

  net::dns_options opts{};
  opts.ttl        = 60s;
  opts.min_retry  = 25ms;
  opts.max_retry  = 100ms;
  opts.lookup_ctx = &st;
  opts.lookup =
    [](void* ctx, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    if (static_cast<state*>(ctx)->calls.fetch_add(1) == 0) { throw std::bad_alloc{}; }
    out.push_back(make_ipv4("10.8.0.1", port));
    return 0;
  };

  net::dns_resolver r{opts};
  auto const h = r.intern("oom.test", 443);
  ASSERT_NE(h, net::dns_resolver::invalid);

  auto const dl  = std::chrono::steady_clock::now() + 2000ms;
  bool recovered = false;
  while (std::chrono::steady_clock::now() < dl) {
    sockaddr_storage out{};
    socklen_t len{0};
    if (r.pick(h, out, len, mono_ns()) == net::dns_resolver::status::ok &&
        net::format_address(out) == "10.8.0.1:443") {
      recovered = true;
      break;
    }
    std::this_thread::sleep_for(5ms);
  }
  EXPECT_TRUE(recovered);
  EXPECT_GE(r.failures(), 1u);
}

TEST(HttpDnsTest, FailureBackoffHonoredPastTtlWithoutLookupStorm)
{
  // 1) Empty failed snapshot: repeated pick() past TTL must NOT bypass backoff or cause a storm.
  {
    net::dns_options opts{};
    opts.ttl       = 20ms;
    opts.min_retry = 250ms;
    opts.max_retry = 1000ms;
    opts.lookup    = [](void*, char const*, std::uint16_t, std::vector<sockaddr_storage>&) -> int {
      return EIO;
    };

    net::dns_resolver r{opts};
    auto const h = r.intern("always-fail.test", 443);
    ASSERT_EQ(wait_for_pick(r, h).st, net::dns_resolver::status::failed);
    EXPECT_EQ(r.lookups(), 1u);

    // Hammer pick() for 120ms (> 5x ttl, < min_retry=250ms): lookups MUST remain 1!
    auto const until = std::chrono::steady_clock::now() + 120ms;
    while (std::chrono::steady_clock::now() < until) {
      sockaddr_storage out{};
      socklen_t len{0};
      EXPECT_EQ(r.pick(h, out, len, mono_ns()), net::dns_resolver::status::failed);
      std::this_thread::sleep_for(5ms);
    }
    EXPECT_EQ(r.lookups(), 1u);
  }

  // 2) Stale cached snapshot under repeated refresh failures: pick() sets e.refresh past TTL,
  //    but due_ns() MUST still honor consecutive_failures backoff instead of storming lookup()!
  {
    struct state {
      std::atomic<bool> fail_now{false};
    } st;

    net::dns_options opts{};
    opts.ttl        = 20ms;
    opts.min_retry  = 250ms;
    opts.max_retry  = 1000ms;
    opts.lookup_ctx = &st;
    opts.lookup =
      [](void* ctx, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
      if (static_cast<state*>(ctx)->fail_now.load(std::memory_order_acquire)) { return EIO; }
      out.push_back(make_ipv4("10.8.8.8", port));
      return 0;
    };

    net::dns_resolver r{opts};
    auto const h = r.intern("stale-backoff.test", 443);
    ASSERT_EQ(wait_for_pick(r, h).st, net::dns_resolver::status::ok);

    st.fail_now.store(true, std::memory_order_release);
    auto const dl = std::chrono::steady_clock::now() + 2000ms;
    while (r.failures() == 0 && std::chrono::steady_clock::now() < dl) {
      std::this_thread::sleep_for(5ms);
    }
    ASSERT_GE(r.failures(), 1u);
    auto const lookups_after_first_fail = r.lookups();

    // Hammer pick() for 120ms (> 5x ttl, < min_retry=250ms): stale snapshot stays ok AND ZERO
    // extra lookups fire during the backoff window!
    auto const until = std::chrono::steady_clock::now() + 120ms;
    while (std::chrono::steady_clock::now() < until) {
      sockaddr_storage out{};
      socklen_t len{0};
      EXPECT_EQ(r.pick(h, out, len, mono_ns()), net::dns_resolver::status::ok);
      EXPECT_EQ(net::format_address(out), "10.8.8.8:443");
      std::this_thread::sleep_for(5ms);
    }
    EXPECT_EQ(r.lookups(), lookups_after_first_fail);
  }
}

TEST(HttpDnsTest, ThreadStartFailureThrowsSystemErrorFromResolverAndSharedServices)
{
  struct reset_guard {
    ~reset_guard() { net::dns_resolver::fail_thread_starts_for_testing(0); }
  } guard;

  net::dns_resolver::fail_thread_starts_for_testing(2);

  // 1) Direct dns_resolver ctor throws std::system_error(EAGAIN).
  try {
    net::dns_resolver r;
    FAIL() << "expected std::system_error";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code().value(), EAGAIN);
  }

  // 2) shared_services ctor propagates std::system_error(EAGAIN) and rolls back cleanly.
  tls::config tls_cfg{};
  tls_cfg.verify = false;
  try {
    net::shared_services svc{tls_cfg};
    FAIL() << "expected std::system_error from shared_services";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code().value(), EAGAIN);
  }

  // 3) Next construction succeeds cleanly once counter is exhausted.
  net::shared_services svc{tls_cfg};
  EXPECT_TRUE(svc.dns().thread_started());
  EXPECT_NE(svc.tls(), nullptr);
}

TEST(HttpDnsTest, Ec2PlatformAndKtlsRecvAsyncPolicy)
{
  EXPECT_TRUE(net::ktls_recv_async(tls::recv_placement::iowq, false));
  EXPECT_TRUE(net::ktls_recv_async(tls::recv_placement::iowq, true));
  EXPECT_FALSE(net::ktls_recv_async(tls::recv_placement::inline_, false));
  EXPECT_FALSE(net::ktls_recv_async(tls::recv_placement::inline_, true));
  EXPECT_FALSE(net::ktls_recv_async(tls::recv_placement::automatic, false));
  EXPECT_TRUE(net::ktls_recv_async(tls::recv_placement::automatic, true));
  // Missing sysfs root cleanly returns false without throwing.
  EXPECT_FALSE(net::ec2_platform("/nonexistent/sysfs/root"));

  // Positive and negative fake-sysfs checks for DMI vendors and hypervisor UUID.
  auto const base =
    std::filesystem::temp_directory_path() /
    ("kvikio-sysfs-" + std::to_string(::getpid()) + "-" + std::to_string(mono_ns()));
  temp_dir_guard cleanup{base};

  auto const dmi = base / "devices/virtual/dmi/id";
  std::filesystem::create_directories(dmi);
  EXPECT_FALSE(net::ec2_platform(base.string()));

  {
    std::ofstream f(dmi / "sys_vendor");
    f << "Dell Inc.\n";
  }
  EXPECT_FALSE(net::ec2_platform(base.string()));

  {
    std::ofstream f(dmi / "board_vendor");
    f << "Amazon EC2\n";
  }
  EXPECT_TRUE(net::ec2_platform(base.string()));

  std::filesystem::remove(dmi / "board_vendor");
  {
    std::ofstream f(dmi / "sys_vendor");
    f << "Amazon EC2\n";
  }
  EXPECT_TRUE(net::ec2_platform(base.string()));

  std::filesystem::remove_all(base / "devices");
  auto const hyp = base / "hypervisor";
  std::filesystem::create_directories(hyp);
  {
    std::ofstream f(hyp / "uuid");
    f << "00001916-9099-7caf-fd21-012345abcdef\n";
  }
  EXPECT_FALSE(net::ec2_platform(base.string()));
  {
    std::ofstream f(hyp / "uuid");
    f << "ec2e1916-9099-7caf-fd21-012345abcdef\n";
  }
  EXPECT_TRUE(net::ec2_platform(base.string()));
  {
    std::ofstream f(hyp / "uuid");
    f << "EC2E1916-9099-7CAF-FD21-012345ABCDEF\n";
  }
  EXPECT_TRUE(net::ec2_platform(base.string()));
}

}  // namespace
