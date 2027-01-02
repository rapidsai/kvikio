/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_http_net_transport.cpp
 * @brief Unit and loopback integration tests for `net::cipher_ring`, `net::parse_url`,
 * `net::shared_services`, `net::tls_stream`, and `net::uring_transport`.
 */

#include <arpa/inet.h>
#include <fcntl.h>
#include <liburing.h>
#include <netinet/in.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/errc.hpp"
#include "experimental/http/net/cipher_ring.hpp"
#include "experimental/http/net/common.hpp"
#include "experimental/http/net/dns_resolver.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/net/streams.hpp"
#include "experimental/http/net/tls_stream.hpp"
#include "experimental/http/net/uring_transport.hpp"
#include "loopback_range_server.hpp"
#include "tls_test_pki.hpp"

namespace {

namespace net  = kvikio::experimental::detail::net;
namespace http = kvikio::experimental::detail::http;
namespace tls  = kvikio::experimental::detail::tls;
namespace kt   = kvikio::test;
using namespace std::chrono_literals;

struct unique_fd {
  int fd{-1};
  unique_fd() = default;
  explicit unique_fd(int f) noexcept : fd(f) {}
  unique_fd(unique_fd const&)            = delete;
  unique_fd& operator=(unique_fd const&) = delete;
  unique_fd(unique_fd&& o) noexcept : fd(std::exchange(o.fd, -1)) {}
  unique_fd& operator=(unique_fd&& o) noexcept
  {
    if (this != &o) {
      reset();
      fd = std::exchange(o.fd, -1);
    }
    return *this;
  }
  ~unique_fd() { reset(); }
  void reset(int new_fd = -1) noexcept
  {
    if (fd >= 0) { ::close(fd); }
    fd = new_fd;
  }
  [[nodiscard]] int get() const noexcept { return fd; }
  [[nodiscard]] bool valid() const noexcept { return fd >= 0; }
};

bool send_all_raw(int fd, std::string_view data) noexcept
{
  std::size_t off = 0;
  while (off < data.size()) {
    ssize_t const n = ::send(fd, data.data() + off, data.size() - off, MSG_NOSIGNAL);
    if (n > 0) {
      off += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) { continue; }
    return false;
  }
  return true;
}

void set_sock_timeouts(int fd, int seconds = 5) noexcept
{
  timeval tv{};
  tv.tv_sec  = seconds;
  tv.tv_usec = 0;
  (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

int epoll_wait_us(int epfd,
                  epoll_event* events,
                  int max_events,
                  std::chrono::microseconds timeout) noexcept
{
#ifdef SYS_epoll_pwait2
  timespec ts{};
  timespec const* tsp = nullptr;
  if (timeout.count() >= 0) {
    ts.tv_sec  = static_cast<time_t>(timeout.count() / 1'000'000);
    ts.tv_nsec = static_cast<long>((timeout.count() % 1'000'000) * 1'000);
    tsp        = &ts;
  }
  long const rc =
    ::syscall(SYS_epoll_pwait2, epfd, events, max_events, tsp, nullptr, sizeof(sigset_t));
  if (rc >= 0 || errno != ENOSYS) { return static_cast<int>(rc); }
#endif
  int const ms = timeout.count() < 0 ? -1 : static_cast<int>((timeout.count() + 999) / 1000);
  return ::epoll_wait(epfd, events, max_events, ms);
}

std::vector<std::uint8_t> make_pattern(std::size_t size, std::uint8_t seed = 0x3Au)
{
  std::vector<std::uint8_t> out(size);
  for (std::size_t i = 0; i < size; ++i) {
    out[i] = static_cast<std::uint8_t>((i * 131u + seed) & 0xFFu);
  }
  return out;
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

net::shared_services make_plain_services(net::dns_options dns_opts = {})
{
  tls::config tls_cfg{};
  tls_cfg.verify = false;
  return net::shared_services{tls_cfg, dns_opts};
}

net::shared_services make_https_services(kt::tls::ca_file const& ca,
                                         tls::ktls_mode ktls_mode = tls::ktls_mode::prefer,
                                         bool verify              = true,
                                         std::optional<tls::version_bound> max_ver = std::nullopt,
                                         net::dns_options dns_opts                 = {})
{
  tls::config tls_cfg{};
  tls_cfg.verify      = verify;
  tls_cfg.ca_file     = ca.path();
  tls_cfg.ktls        = ktls_mode;
  tls_cfg.max_version = max_ver;
  return net::shared_services{tls_cfg, dns_opts};
}

net::transport_services services_of(net::shared_services& svc)
{
  return net::transport_services{&svc.dns(), svc.tls()};
}

net::transport_options make_transport_opts(std::size_t max_conns = 4)
{
  net::transport_options opts{};
  opts.max_connections = max_conns;
  opts.connect_timeout = 5000ms;
  return opts;
}

std::optional<net::uring_transport::completion> run_single_exchange(
  net::uring_transport& tr,
  std::size_t slot,
  net::exchange x,
  std::chrono::milliseconds timeout = 5000ms)
{
  tr.submit(slot, std::move(x));
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    auto& done = tr.poll();
    for (auto& c : done) {
      if (c.slot == slot) { return std::move(c); }
    }
    tr.wait(20'000us);
  }
  return std::nullopt;
}

// =================================================================================================
// 1. cipher_ring invariants
// =================================================================================================

TEST(HttpNetTransportTest, CipherRingWrapLinearPeekConsumeAndAppend)
{
  net::cipher_ring<16> ring;
  EXPECT_EQ(ring.capacity, 16u);
  EXPECT_TRUE(ring.empty());
  EXPECT_EQ(ring.size(), 0u);
  EXPECT_EQ(ring.free_space(), 16u);

  // Linear append of 10 bytes.
  auto bytes = [](std::string_view s) {
    return std::span<std::byte const>{reinterpret_cast<std::byte const*>(s.data()), s.size()};
  };
  ASSERT_TRUE(ring.append(bytes("0123456789")));
  EXPECT_EQ(ring.size(), 10u);
  EXPECT_EQ(ring.free_space(), 6u);
  EXPECT_FALSE(ring.wrapped());

  // Consume 7 bytes -> head=7, tail=10, remaining "789".
  ring.consume(7);
  EXPECT_EQ(ring.size(), 3u);
  EXPECT_EQ(ring.free_space(), 13u);

  // recv_iov exposes 2 free spans across wrap (6 at tail, 7 at front).
  iovec iov[2]{};
  ASSERT_EQ(ring.recv_iov(iov), 2u);
  EXPECT_EQ(iov[0].iov_len, 6u);
  EXPECT_EQ(iov[1].iov_len, 7u);
  std::memcpy(iov[0].iov_base, "abcdef", 6);
  std::memcpy(iov[1].iov_base, "ghijkl", 6);
  ring.produce(12);
  EXPECT_TRUE(ring.wrapped());
  EXPECT_EQ(ring.size(), 15u);
  EXPECT_EQ(ring.free_space(), 1u);

  // Append exceeding free_space fails without mutating ring.
  EXPECT_FALSE(ring.append(bytes("XY")));
  EXPECT_EQ(ring.size(), 15u);

  // Peek across wrap boundary.
  std::array<std::byte, 15> peeked{};
  EXPECT_TRUE(ring.peek(0, peeked.data(), peeked.size()));
  EXPECT_EQ(std::string_view(reinterpret_cast<char const*>(peeked.data()), peeked.size()),
            "789abcdefghijkl");
  std::array<std::byte, 16> too_big{};
  EXPECT_FALSE(ring.peek(0, too_big.data(), too_big.size()));

  // Segments expose both spans in FIFO order.
  auto const seg = ring.segments();
  EXPECT_EQ(seg.a.size(), 9u);  // "789abcdef"
  EXPECT_EQ(seg.b.size(), 6u);  // "ghijkl"

  // Read across wrap and verify clean reset to unwrapped empty state.
  std::array<std::byte, 15> drained{};
  EXPECT_EQ(ring.read(drained), 15u);
  EXPECT_EQ(std::string_view(reinterpret_cast<char const*>(drained.data()), drained.size()),
            "789abcdefghijkl");
  EXPECT_TRUE(ring.empty());
  EXPECT_FALSE(ring.wrapped());

  // Linear compact test.
  ASSERT_TRUE(ring.append(bytes("hello")));
  ring.consume(2);
  EXPECT_EQ(ring.compact(), 3u);
  EXPECT_EQ(ring.tail_space(), 13u);
  auto const rd = ring.readable();
  EXPECT_EQ(std::string_view(reinterpret_cast<char const*>(rd.data()), rd.size()), "llo");
}

// =================================================================================================
// 2. Strict RFC 3986 parse_url & origin()
// =================================================================================================

TEST(HttpNetTransportTest, ParseUrlStrictRfc3986AndOrigin)
{
  {
    auto const p = net::parse_url("http://example.com/path/to/obj?a=1#frag");
    EXPECT_FALSE(p.tls);
    EXPECT_FALSE(p.is_ipv6);
    EXPECT_EQ(p.host, "example.com");
    EXPECT_EQ(p.port, 80);
    EXPECT_EQ(p.authority, "example.com");
    EXPECT_EQ(p.target, "/path/to/obj?a=1");
    EXPECT_EQ(p.origin(), "http://example.com:80");
  }
  {
    auto const p = net::parse_url("https://example.com:8443");
    EXPECT_TRUE(p.tls);
    EXPECT_EQ(p.host, "example.com");
    EXPECT_EQ(p.port, 8443);
    EXPECT_EQ(p.authority, "example.com:8443");
    EXPECT_EQ(p.target, "/");
    EXPECT_EQ(p.origin(), "https://example.com:8443");
  }
  {
    // Query without slash inserts leading '/'.
    auto const p = net::parse_url("https://example.com?list-type=2");
    EXPECT_EQ(p.target, "/?list-type=2");
  }
  {
    // Zero-prefixed port preserved verbatim in authority for SigV4, canonical numeric port parsed.
    auto const p = net::parse_url("http://127.0.0.1:08080/b/k");
    EXPECT_EQ(p.host, "127.0.0.1");
    EXPECT_EQ(p.port, 8080);
    EXPECT_EQ(p.authority, "127.0.0.1:08080");
    EXPECT_EQ(p.origin(), "http://127.0.0.1:8080");
  }
  {
    // IPv6 literal preserves brackets in origin() and unbrackets host.
    auto const p = net::parse_url("https://[::1]:9443/b/k");
    EXPECT_TRUE(p.tls);
    EXPECT_TRUE(p.is_ipv6);
    EXPECT_EQ(p.host, "::1");
    EXPECT_EQ(p.port, 9443);
    EXPECT_EQ(p.authority, "[::1]:9443");
    EXPECT_EQ(p.origin(), "https://[::1]:9443");
  }

  // Reject malformed / dangerous URLs.
  EXPECT_THROW((void)net::parse_url("ftp://example.com/a"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://user:pass@example.com/a"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http:///path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com:/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com:0/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com:65536/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com:abc/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://[::1/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://[]/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://[::1]extra/path"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com/a\r\nb"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com/a\tb"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url("http://example.com/\x7f"), std::invalid_argument);
  EXPECT_THROW((void)net::parse_url(std::string_view{"http://example.com/a\0b", 22}),
               std::invalid_argument);
}

// =================================================================================================
// 3. shared_services eager validation & transport startup rollback
// =================================================================================================

TEST(HttpNetTransportTest, SharedServicesEagerlyValidatesTlsAtConstruction)
{
  tls::config bad_tls{};
  bad_tls.verify  = true;
  bad_tls.ca_file = "/nonexistent/kvikio/missing-ca-bundle.pem";
  EXPECT_THROW((void)net::shared_services{bad_tls}, std::system_error);
}

TEST(HttpNetTransportTest, TransportStartupValidationAndWatchFdErrors)
{
  auto svc = make_plain_services();

  // max_connections == 0 throws invalid_argument.
  {
    net::transport_options bad_opts{};
    bad_opts.max_connections = 0;
    EXPECT_THROW((void)net::uring_transport(bad_opts, services_of(svc)), std::invalid_argument);
  }
  // receive_buffer_bytes == 0 throws invalid_argument (prevents 0-byte recv EOF loop).
  {
    auto bad_opts                 = make_transport_opts(2);
    bad_opts.receive_buffer_bytes = 0;
    EXPECT_THROW((void)net::uring_transport(bad_opts, services_of(svc)), std::invalid_argument);
  }
  // Overflowing max_connections / queue_depth throws invalid_argument (no unsigned wrap).
  {
    auto bad_opts            = make_transport_opts(2);
    bad_opts.max_connections = static_cast<std::size_t>(std::numeric_limits<unsigned>::max());
    EXPECT_THROW((void)net::uring_transport(bad_opts, services_of(svc)), std::invalid_argument);
  }

  // Invalid watch_fd passed to constructor throws std::system_error(EBADF).
  auto bad_watch     = make_transport_opts(2);
  bad_watch.watch_fd = 999999;
  try {
    net::uring_transport tr{bad_watch, services_of(svc)};
    FAIL() << "expected std::system_error(EBADF)";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code().value(), EBADF);
  }

  // Invalid watch_fd passed to watch_fd() throws std::system_error(EBADF) and leaves transport
  // usable.
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};
  try {
    tr.watch_fd(999999);
    FAIL() << "expected std::system_error(EBADF)";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code().value(), EBADF);
  }
  EXPECT_FALSE(tr.ring_faulted());
  EXPECT_FALSE(tr.watch_failed());
  tr.shutdown();
}

// =================================================================================================
// 4. Plain HTTP loopback: GET iovec/buffer/discard, HEAD, suffix range, keep-alive, Host, ETag
// =================================================================================================

TEST(HttpNetTransportTest, PlainHttpGetIovecBufferDiscardHeadAndSuffixRange)
{
  auto const object = make_pattern(256 * 1024);
  kt::range_fault_policy fault{};
  fault.successful_get_etag  = "\"etag-v1\"";
  fault.successful_head_etag = "\"etag-v1\"";
  kt::loopback_range_server srv{object, fault};

  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(4), services_of(svc)};

  // 1) Ranged GET into scatter-gather iovec sink.
  {
    std::vector<std::uint8_t> part_a(10000);
    std::vector<std::uint8_t> part_b(22768);
    std::array<iovec, 2> iovs{{
      {part_a.data(), part_a.size()},
      {part_b.data(), part_b.size()},
    }};

    net::exchange x{};
    x.url = srv.endpoint() + "/bucket/obj";
    x.range =
      std::pair<std::uint64_t, std::uint64_t>{4096, 4096 + part_a.size() + part_b.size() - 1};
    x.target = net::body_target::sink;
    x.sink   = iovs;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 206);
    EXPECT_FALSE(res->result.reused);
    EXPECT_EQ(res->result.body_bytes, part_a.size() + part_b.size());
    EXPECT_TRUE(res->result.body_complete);
    EXPECT_EQ(res->result.meta.etag.view(), "\"etag-v1\"");
    ASSERT_TRUE(res->result.meta.range.has_value());
    EXPECT_EQ(res->result.meta.range->first, 4096u);
    EXPECT_EQ(res->result.meta.range->complete, object.size());
    EXPECT_EQ(std::memcmp(part_a.data(), object.data() + 4096, part_a.size()), 0);
    EXPECT_EQ(std::memcmp(part_b.data(), object.data() + 4096 + part_a.size(), part_b.size()), 0);
  }

  // 2) Suffix range GET into bounded buffer (reuses pooled connection!).
  {
    net::exchange x{};
    x.url          = srv.endpoint() + "/bucket/obj";
    x.suffix_bytes = 4096;
    x.target       = net::body_target::buffer;
    x.buffer_limit = 8192;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 206);
    EXPECT_TRUE(res->result.reused);
    EXPECT_EQ(res->result.body_bytes, 4096u);
    EXPECT_FALSE(res->result.truncated);
    ASSERT_EQ(res->result.body.size(), 4096u);
    EXPECT_EQ(std::memcmp(res->result.body.data(), object.data() + object.size() - 4096, 4096), 0);
  }

  // 3) Discard body mode + HEAD request (all reusing connection #1!).
  {
    net::exchange x{};
    x.url          = srv.endpoint() + "/bucket/obj";
    x.target       = net::body_target::discard;
    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_TRUE(res->result.reused);
    EXPECT_EQ(res->result.meta.content_length, object.size());
    EXPECT_EQ(res->result.body_bytes, 0u);
    EXPECT_TRUE(res->result.body.empty());
  }
  {
    net::exchange x{};
    x.method       = http::method::head;
    x.url          = srv.endpoint() + "/bucket/obj";
    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_TRUE(res->result.reused);
    EXPECT_EQ(res->result.meta.content_length, object.size());
    EXPECT_EQ(res->result.body_bytes, 0u);
    EXPECT_EQ(res->result.meta.etag.view(), "\"etag-v1\"");
  }
  EXPECT_EQ(srv.accepted_connection_count(), 1u);

  // 4) Buffered body with buffer_limit smaller than response sets truncated and retires connection.
  {
    net::exchange x{};
    x.url          = srv.endpoint() + "/bucket/obj";
    x.range        = std::pair<std::uint64_t, std::uint64_t>{0, 1023};
    x.target       = net::body_target::buffer;
    x.buffer_limit = 128;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_TRUE(res->result.reused);
    EXPECT_EQ(res->result.body_bytes, 128u);
    EXPECT_TRUE(res->result.truncated);
    EXPECT_EQ(res->result.body.size(), 128u);
    EXPECT_FALSE(tr.established(0));
  }

  tr.shutdown();
}

TEST(HttpNetTransportTest, PoolRetirementFreshMaxAgeMaxBytesTrailingGarbageAndStaleConn)
{
  auto const object = make_pattern(8192);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  {
    kt::scripted_response s{};
    s.trailing_garbage = 16;
    scripts["garbage"].gets.push_back(std::move(s));
  }

  kt::loopback_range_server srv{object, {}, {}, std::move(scripts)};
  auto svc = make_plain_services();

  auto opts                 = make_transport_opts(2);
  opts.max_connection_bytes = 12000;
  opts.conn_max_age         = 80ms;
  net::uring_transport tr{opts, services_of(svc)};

  // 1) First GET opens conn #1 (8192 bytes < 12000).
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/clean";
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_FALSE(res->result.reused);
  }
  // 2) Second GET reuses conn #1 -> total bytes 16384 >= 12000 -> retired on completion!
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/clean";
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_TRUE(res->result.reused);
  }
  // 3) Third GET opens conn #2 because conn #1 was retired on byte cap.
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/clean";
    x.range  = std::pair<std::uint64_t, std::uint64_t>{0, 99};
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_FALSE(res->result.reused);
  }
  // 4) Wait past conn_max_age -> conn #2 expired -> opens conn #3.
  std::this_thread::sleep_for(110ms);
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/clean";
    x.range  = std::pair<std::uint64_t, std::uint64_t>{0, 99};
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_FALSE(res->result.reused);
  }
  // 5) fresh_connection bypasses pool -> opens conn #4.
  {
    net::exchange x{};
    x.url              = srv.endpoint() + "/b/clean";
    x.range            = std::pair<std::uint64_t, std::uint64_t>{0, 99};
    x.target           = net::body_target::discard;
    x.fresh_connection = true;
    auto res           = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_FALSE(res->result.reused);
  }
  // 6) Trailing garbage response retires connection so next GET opens a new one.
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/garbage";
    x.range  = std::pair<std::uint64_t, std::uint64_t>{0, 99};
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_TRUE(res->result.reused);
  }
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/clean";
    x.range  = std::pair<std::uint64_t, std::uint64_t>{0, 99};
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_FALSE(res->result.reused);
  }

  // 7) Server closes idle connection -> healthy_idle proactively detects peer FIN and opens a
  //    fresh connection (or send/recv races with close and reports stale_connection).
  srv.drop_all_clients();
  std::this_thread::sleep_for(30ms);
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/clean";
    x.range  = std::pair<std::uint64_t, std::uint64_t>{0, 99};
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    if (res->result.ec) {
      EXPECT_TRUE(res->result.reused);
      EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::stale_connection));
    } else {
      EXPECT_FALSE(res->result.reused);
    }
  }

  tr.shutdown();
}

TEST(HttpNetTransportTest, DeterministicStaleConnectionOnReusedSocketCloseAfterSend)
{
  // Raw peer keeps the socket open while idle (so healthy_idle() passes cleanly), waits for the
  // second request's bytes to arrive, and immediately closes without replying -> MUST
  // deterministically complete with errc::stale_connection, reused == true, and
  // counters().stale_failures == 1!
  unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
  ASSERT_TRUE(lfd.valid());
  int one = 1;
  (void)::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in sin{};
  sin.sin_family      = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port        = 0;
  ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
  ASSERT_EQ(::listen(lfd.get(), 4), 0);
  socklen_t slen = sizeof(sin);
  ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
  std::uint16_t const port = ntohs(sin.sin_port);

  struct peer_guard {
    unique_fd& lfd;
    std::thread th;
    ~peer_guard()
    {
      if (lfd.valid()) { ::shutdown(lfd.get(), SHUT_RDWR); }
      lfd.reset();
      if (th.joinable()) { th.join(); }
    }
  } peer{lfd, {}};

  peer.th = std::thread([fd = lfd.get()] {
    unique_fd cfd{::accept(fd, nullptr, nullptr)};
    if (!cfd.valid()) { return; }
    set_sock_timeouts(cfd.get());
    std::string req1;
    char buf[1024];
    while (req1.find("\r\n\r\n") == std::string::npos) {
      ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
      if (n <= 0) { return; }
      req1.append(buf, static_cast<std::size_t>(n));
    }
    std::string const ok =
      "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nOK";
    if (!send_all_raw(cfd.get(), ok)) { return; }
    // Keep socket alive while idle; as soon as request #2 arrives, close with no response!
    ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
    (void)n;
  });

  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};
  std::string const url = "http://127.0.0.1:" + std::to_string(port) + "/b/stale";

  // Request #1 populates the keep-alive connection.
  {
    net::exchange x{};
    x.url          = url;
    x.target       = net::body_target::buffer;
    x.buffer_limit = 16;
    auto res       = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    ASSERT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_FALSE(res->result.reused);
    EXPECT_TRUE(tr.established(0));
  }
  // Request #2 reuses the healthy idle socket; peer closes upon receiving request #2.
  {
    net::exchange x{};
    x.url    = url;
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::stale_connection));
    EXPECT_TRUE(res->result.reused);
    EXPECT_EQ(tr.counters().stale_failures, 1u);
    EXPECT_FALSE(tr.established(0));
  }

  tr.shutdown();
}

TEST(HttpNetTransportTest, HostOverrideZeroPrefixedAuthorityAndLongEtag)
{
  auto const object           = make_pattern(1024);
  std::string const long_etag = "\"" + std::string(1500, 'E') + "\"";
  kt::range_fault_policy fault{};
  fault.successful_get_etag = long_etag;
  kt::loopback_range_server srv{object, fault};

  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};

  // 1) Zero-prefixed port preserved in Host header + capture_full_etag (>1024B).
  {
    net::exchange x{};
    x.url               = "http://127.0.0.1:0" + std::to_string(srv.port()) + "/b/k";
    x.target            = net::body_target::discard;
    x.capture_full_etag = true;
    x.if_match          = "\"prev-etag\"";

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_EQ(res->result.full_etag, long_etag);
    EXPECT_TRUE(
      res->result.meta.etag.truncated);  // fixed 1024B meta slot truncated, full_etag exact!

    auto const reqs = srv.get_requests();
    ASSERT_EQ(reqs.size(), 1u);
    ASSERT_EQ(reqs[0].host.size(), 1u);
    EXPECT_EQ(reqs[0].host[0], "127.0.0.1:0" + std::to_string(srv.port()));
    ASSERT_EQ(reqs[0].if_match.size(), 1u);
    EXPECT_EQ(reqs[0].if_match[0], "\"prev-etag\"");
  }

  // 2) Case-insensitive explicit Host header override ("Host", "host", "HOST", "hOST") +
  //    expected_etag fast path (no full_etag copy).
  std::array<char const*, 4> const host_names{"Host", "host", "HOST", "hOST"};
  for (std::size_t i = 0; i < host_names.size(); ++i) {
    net::exchange x{};
    x.url           = srv.endpoint() + "/b/k";
    x.headers       = {{host_names[i], "virtual-host-" + std::to_string(i) + ".example.test"}};
    x.target        = net::body_target::discard;
    x.expected_etag = long_etag;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_EQ(res->result.meta.etag_match, http::etag_match_state::matched);
  }
  {
    auto const reqs = srv.get_requests();
    ASSERT_EQ(reqs.size(), 1u + host_names.size());
    for (std::size_t i = 0; i < host_names.size(); ++i) {
      ASSERT_EQ(reqs[1u + i].host.size(), 1u) << "name=" << host_names[i];
      EXPECT_EQ(reqs[1u + i].host[0], "virtual-host-" + std::to_string(i) + ".example.test");
    }
  }

  // 3) Duplicate Host headers follow last-wins precedence and emit a single Host header.
  {
    net::exchange x{};
    x.url           = srv.endpoint() + "/b/k";
    x.headers       = {{"Host", "first-host.example.test"}, {"host", "second-host.example.test"}};
    x.target        = net::body_target::discard;
    x.expected_etag = long_etag;
    auto const res  = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    auto const reqs = srv.get_requests();
    ASSERT_EQ(reqs.size(), 2u + host_names.size());
    ASSERT_EQ(reqs.back().host.size(), 1u);
    EXPECT_EQ(reqs.back().host[0], "second-host.example.test");
  }

  tr.shutdown();
}

TEST(HttpNetTransportTest, FramingChunkedAndCloseDelimited)
{
  auto const object = make_pattern(4096);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  {
    kt::scripted_response s{};
    s.chunked_transfer_encoding = true;
    scripts["chunked"].gets.push_back(std::move(s));
  }

  kt::loopback_range_server srv_chunked{object, {}, {}, std::move(scripts)};
  kt::range_fault_policy close_fault{};
  close_fault.close_delimited_get = true;
  kt::loopback_range_server srv_close{object, close_fault};

  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};

  // 1) Multi-chunk response accepted into buffer when require_length == false.
  {
    net::exchange x{};
    x.url            = srv_chunked.endpoint() + "/b/chunked";
    x.target         = net::body_target::buffer;
    x.buffer_limit   = 8192;
    x.require_length = false;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_TRUE(res->result.body_complete);
    EXPECT_EQ(res->result.body_bytes, object.size());
    ASSERT_EQ(res->result.body.size(), object.size());
    EXPECT_EQ(std::memcmp(res->result.body.data(), object.data(), object.size()), 0);
  }

  // 2) Chunked rejected on body_target::sink even when require_length == false.
  {
    std::vector<std::uint8_t> dst(object.size());
    iovec iov{dst.data(), dst.size()};
    net::exchange x{};
    x.url            = srv_chunked.endpoint() + "/b/chunked";
    x.target         = net::body_target::sink;
    x.sink           = {&iov, 1};
    x.require_length = false;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::http_unsupported_framing));
  }

  // 3) Chunked rejected when require_length == true.
  {
    net::exchange x{};
    x.url            = srv_chunked.endpoint() + "/b/chunked";
    x.target         = net::body_target::discard;
    x.require_length = true;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::http_unsupported_framing));
  }

  // A server ignoring Range returns 200 instead of 206. A framing error still precludes fallback.
  for (auto const& url :
       {srv_chunked.endpoint() + "/b/chunked", srv_close.endpoint() + "/b/close"}) {
    net::exchange x{};
    x.url            = url;
    x.accept_status  = 206;
    x.require_length = true;
    auto const res   = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::http_unsupported_framing));
    EXPECT_FALSE(tr.established(0));
  }

  // 4) Close-delimited body always rejected with http_unsupported_framing.
  {
    net::exchange x{};
    x.url            = srv_close.endpoint() + "/b/close";
    x.target         = net::body_target::discard;
    x.require_length = false;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::http_unsupported_framing));
  }

  tr.shutdown();

  // 5) Chunked full-scratch guard: chunk-size line longer than receive_buffer_bytes fails with
  //    http_bad_message instead of issuing a 0-byte recv that looks like EOF!
  {
    unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
    ASSERT_TRUE(lfd.valid());
    int one = 1;
    (void)::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sin{};
    sin.sin_family      = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port        = 0;
    ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
    ASSERT_EQ(::listen(lfd.get(), 4), 0);
    socklen_t slen = sizeof(sin);
    ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
    std::uint16_t const port = ntohs(sin.sin_port);

    struct peer_guard {
      unique_fd& lfd;
      std::thread th;
      ~peer_guard()
      {
        if (lfd.valid()) { ::shutdown(lfd.get(), SHUT_RDWR); }
        lfd.reset();
        if (th.joinable()) { th.join(); }
      }
    } peer{lfd, {}};

    peer.th = std::thread([fd = lfd.get()] {
      unique_fd cfd{::accept(fd, nullptr, nullptr)};
      if (!cfd.valid()) { return; }
      set_sock_timeouts(cfd.get());
      std::string req;
      char buf[512];
      while (req.find("\r\n\r\n") == std::string::npos) {
        ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
        if (n <= 0) { return; }
        req.append(buf, static_cast<std::size_t>(n));
      }
      // Header fits inside 128 bytes; chunk size line has > 128 bytes before CRLF.
      std::string const resp = "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1;" +
                               std::string(200, 'x') + "\r\nA\r\n0\r\n\r\n";
      (void)send_all_raw(cfd.get(), resp);
    });

    auto small_opts                 = make_transport_opts(1);
    small_opts.receive_buffer_bytes = 128;
    net::uring_transport tr_small{small_opts, services_of(svc)};

    net::exchange x{};
    x.url            = "http://127.0.0.1:" + std::to_string(port) + "/b/overlong-chunk-line";
    x.target         = net::body_target::buffer;
    x.buffer_limit   = 1024;
    x.require_length = false;
    auto const res   = run_single_exchange(tr_small, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::http_bad_message));
    tr_small.shutdown();
  }
}

TEST(HttpNetTransportTest, PutFixedGeneratorAndExpectContinue)
{
  auto const dummy = make_pattern(64);
  kt::loopback_range_server srv_ok{dummy};

  kt::range_fault_policy reject_fault{};
  reject_fault.reject_expect_continue_status = 412;
  kt::loopback_range_server srv_reject{dummy, reject_fault};

  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};

  // 1) Multi-iovec scattered fixed-body PUT (> 64 KiB across 3 disjoint buffers).
  auto part1 = make_pattern(25000, 0x11u);
  auto part2 = make_pattern(30000, 0x33u);
  auto part3 = make_pattern(20000, 0x55u);
  std::vector<std::uint8_t> payload1;
  payload1.reserve(part1.size() + part2.size() + part3.size());
  payload1.insert(payload1.end(), part1.begin(), part1.end());
  payload1.insert(payload1.end(), part2.begin(), part2.end());
  payload1.insert(payload1.end(), part3.begin(), part3.end());
  {
    net::exchange x{};
    x.method      = http::method::put;
    x.url         = srv_ok.endpoint() + "/b/put1";
    x.has_body    = true;
    x.body_length = payload1.size();
    x.body        = {
      iovec{part1.data(), part1.size()},
      iovec{part2.data(), part2.size()},
      iovec{part3.data(), part3.size()},
    };
    x.target = net::body_target::discard;

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_FALSE(res->result.reused);
  }

  // 2) Generator body PUT + Expect: 100-continue (reuses connection, sends body after 100
  // Continue).
  auto payload2 = make_pattern(65536, 0x22u);
  {
    std::size_t off = 0;
    iovec chunk_iov{};
    net::exchange x{};
    x.method          = http::method::put;
    x.url             = srv_ok.endpoint() + "/b/put2";
    x.has_body        = true;
    x.body_length     = payload2.size();
    x.expect_continue = true;
    x.target          = net::body_target::discard;
    x.body_next       = [&]() -> std::span<iovec const> {
      if (off >= payload2.size()) { return {}; }
      std::size_t const n = std::min<std::size_t>(16384, payload2.size() - off);
      chunk_iov           = iovec{payload2.data() + off, n};
      off += n;
      return {&chunk_iov, 1};
    };

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_TRUE(res->result.reused);
    EXPECT_EQ(off, payload2.size());
  }

  auto const puts = srv_ok.put_requests();
  ASSERT_EQ(puts.size(), 2u);
  EXPECT_EQ(puts[0].body, payload1);
  EXPECT_FALSE(puts[0].had_expect_continue);
  EXPECT_EQ(puts[1].body, payload2);
  EXPECT_TRUE(puts[1].had_expect_continue);

  // 3) Expect: 100-continue rejected early with 412 (generator NOT called, connection retired!).
  {
    bool generator_called = false;
    net::exchange x{};
    x.method          = http::method::put;
    x.url             = srv_reject.endpoint() + "/b/put3";
    x.has_body        = true;
    x.body_length     = 4096;
    x.expect_continue = true;
    x.target          = net::body_target::discard;
    x.body_next       = [&]() -> std::span<iovec const> {
      generator_called = true;
      return {};
    };

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 412);
    EXPECT_FALSE(generator_called);
    EXPECT_FALSE(tr.established(0));
  }

  tr.shutdown();
}

TEST(HttpNetTransportTest, RejectInvalidRequestBodyAndReleaseSlot)
{
  auto data = make_pattern(8);
  kt::loopback_range_server srv{data};
  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(1), services_of(svc)};
  auto check = [&](bool generated, std::size_t size, bool throws = false) {
    net::exchange x{};
    x.url         = srv.endpoint() + "/b/obj";
    x.method      = http::method::put;
    x.has_body    = true;
    x.body_length = 4;
    x.timeout     = 1000ms;
    iovec part{data.data(), size};
    bool emitted = false;
    if (generated) {
      x.body_next = [&]() -> std::span<iovec const> {
        if (throws) { throw 7; }
        if (std::exchange(emitted, true)) { return {}; }
        return {&part, 1};
      };
    } else {
      x.body = {part};
    }
    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec,
              http::make_error_code(throws ? http::errc::unhandled_exception
                                           : http::errc::invalid_argument));
    EXPECT_FALSE(tr.busy(0));
    EXPECT_FALSE(tr.established(0));
  };
  for (bool generated : {true, false}) {
    for (auto size : {0U, 3U, 5U}) {
      check(generated, size);
    }
  }
  check(true, 4U, true);
  net::exchange ok{};
  ok.url         = srv.endpoint() + "/b/obj";
  auto const res = run_single_exchange(tr, 0, std::move(ok));
  ASSERT_TRUE(res.has_value());
  EXPECT_FALSE(res->result.ec);
}

TEST(HttpNetTransportTest, WarmupAndMtuProbeRejectAndFallback)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  // Warmup opens idle connections for all unconnected slots and reuses them.
  {
    net::uring_transport tr{make_transport_opts(3), services_of(svc)};
    tr.warmup(srv.endpoint());
    auto const deadline = std::chrono::steady_clock::now() + 3000ms;
    while (tr.established_count() < 3 && std::chrono::steady_clock::now() < deadline) {
      tr.poll();
      tr.wait(10'000us);
    }
    EXPECT_EQ(tr.established_count(), 3u);
    EXPECT_EQ(srv.accepted_connection_count(), 3u);

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec);
    EXPECT_TRUE(res->result.reused);
    tr.shutdown();
  }

  // MTU probe hook: rejects low-MTU connections up to mtu_reject_max_attempts, then falls back
  // and increments mtu_fallbacks!
  struct mtu_reset_guard {
    ~mtu_reset_guard() { net::set_mtu_probe_for_testing(nullptr); }
  } guard;

  net::set_mtu_probe_for_testing([](int) noexcept -> net::mtu_sample {
    return net::mtu_sample{.ok = true, .mss = 1460, .timestamps = false, .ipv6 = false};
  });

  {
    auto opts                    = make_transport_opts(2);
    opts.min_mtu                 = 9001;
    opts.mtu_reject_max_attempts = 2;
    net::uring_transport tr{opts, services_of(svc)};

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 2u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 1u);

    // Same origin is now in MTU fallback cooldown: a fresh connection on slot 1 skips repeated
    // rejects and falls back immediately on its first connect.
    net::exchange x2{};
    x2.url    = srv.endpoint() + "/b/obj";
    x2.target = net::body_target::discard;
    auto res2 = run_single_exchange(tr, 1, std::move(x2));
    ASSERT_TRUE(res2.has_value());
    EXPECT_FALSE(res2->result.ec) << res2->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 2u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 2u);

    // Different origin (distinct port) is unaffected by the first origin's cooldown and probes.
    kt::loopback_range_server srv_other{object};
    net::exchange x3{};
    x3.url    = srv_other.endpoint() + "/b/obj";
    x3.target = net::body_target::discard;
    auto res3 = run_single_exchange(tr, 1, std::move(x3));
    ASSERT_TRUE(res3.has_value());
    EXPECT_FALSE(res3->result.ec) << res3->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 4u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 3u);

    // A jumbo MTU probe on the first origin clears its cooldown so a later low-MTU connect probes.
    // Linux aligns TCP_MAXSEG down to 4 bytes on AWS ENA MTU 9001: mss = 8948 + 40 + 12 = 9000,
    // which must pass `min_mtu = 9001` via `effective_min_mtu_threshold(9001) == 9000`.
    static_assert(net::effective_min_mtu_threshold(0U) == 0U);
    static_assert(net::effective_min_mtu_threshold(1501U) == 1501U);
    static_assert(net::effective_min_mtu_threshold(1504U) == 1504U);
    static_assert(net::effective_min_mtu_threshold(8000U) == 8000U);
    static_assert(net::effective_min_mtu_threshold(9000U) == 9000U);
    static_assert(net::effective_min_mtu_threshold(9001U) == 9000U);
    net::set_mtu_probe_for_testing([](int) noexcept -> net::mtu_sample {
      return net::mtu_sample{.ok = true, .mss = 8948, .timestamps = true, .ipv6 = false};
    });
    net::exchange x4{};
    x4.url              = srv.endpoint() + "/b/obj";
    x4.target           = net::body_target::discard;
    x4.fresh_connection = true;
    auto res4           = run_single_exchange(tr, 0, std::move(x4));
    ASSERT_TRUE(res4.has_value());
    EXPECT_FALSE(res4->result.ec) << res4->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 4u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 3u);

    net::set_mtu_probe_for_testing([](int) noexcept -> net::mtu_sample {
      return net::mtu_sample{.ok = true, .mss = 1460, .timestamps = false, .ipv6 = false};
    });
    net::exchange x5{};
    x5.url              = srv.endpoint() + "/b/obj";
    x5.target           = net::body_target::discard;
    x5.fresh_connection = true;
    auto res5           = run_single_exchange(tr, 0, std::move(x5));
    ASSERT_TRUE(res5.has_value());
    EXPECT_FALSE(res5->result.ec) << res5->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 6u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 4u);

    // Because this origin was confirmed jumbo-capable, a single unlucky fallback must NOT
    // re-enter 60 s cooldown (mixed-MTU VIP pool such as AWS S3): the next connection keeps
    // probing.
    net::exchange x6{};
    x6.url              = srv.endpoint() + "/b/obj";
    x6.target           = net::body_target::discard;
    x6.fresh_connection = true;
    auto res6           = run_single_exchange(tr, 0, std::move(x6));
    ASSERT_TRUE(res6.has_value());
    EXPECT_FALSE(res6->result.ec) << res6->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 8u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 5u);

    // After k_jumbo_reenter_fallbacks (16) consecutive full fallbacks with zero jumbo hits,
    // cooldown re-engages (2 already occurred above; run 14 more -> 16th enters cooldown).
    for (int i = 0; i < 14; ++i) {
      net::exchange xi{};
      xi.url              = srv.endpoint() + "/b/obj";
      xi.target           = net::body_target::discard;
      xi.fresh_connection = true;
      auto resi           = run_single_exchange(tr, 0, std::move(xi));
      ASSERT_TRUE(resi.has_value());
      EXPECT_FALSE(resi->result.ec) << resi->result.ec.message();
    }
    EXPECT_EQ(tr.counters().mtu_rejects, 36u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 19u);

    // Now back in cooldown: next connect skips probing (mtu_rejects unchanged).
    net::exchange x7{};
    x7.url              = srv.endpoint() + "/b/obj";
    x7.target           = net::body_target::discard;
    x7.fresh_connection = true;
    auto res7           = run_single_exchange(tr, 0, std::move(x7));
    ASSERT_TRUE(res7.has_value());
    EXPECT_FALSE(res7->result.ec) << res7->result.ec.message();
    EXPECT_EQ(tr.counters().mtu_rejects, 36u);
    EXPECT_EQ(tr.counters().mtu_fallbacks, 20u);
    tr.shutdown();
  }
}

TEST(HttpNetTransportTest, KtlsRecvAsyncSetsIosqeAsyncOnPhaseHeadAndBody)
{
  auto const small_obj = make_pattern(4096, 0x33u);
  auto const large_obj = make_pattern(512 * 1024, 0x44u);
  kt::tls::ca_file const ca{kt::tls::default_pki()};

  kt::tls::server_ctx_options srv_tls_opts{};
  srv_tls_opts.min_version = TLS1_2_VERSION;
  srv_tls_opts.max_version = TLS1_3_VERSION;

  kt::loopback_range_server small_srv{
    small_obj,
    {},
    {},
    {},
    kt::loopback_tls{.enabled = true,
                     .ctx     = kt::tls::make_server_ctx(kt::tls::default_pki(), srv_tls_opts)}};
  kt::loopback_range_server large_srv{
    large_obj,
    {},
    {},
    {},
    kt::loopback_tls{.enabled = true,
                     .ctx     = kt::tls::make_server_ctx(kt::tls::default_pki(), srv_tls_opts)}};

  struct sqe_probe {
    static std::size_t& recv_sqes() noexcept
    {
      static std::size_t n = 0;
      return n;
    }
    static std::size_t& recvmsg_sqes() noexcept
    {
      static std::size_t n = 0;
      return n;
    }
    static std::size_t& async_recv_sqes() noexcept
    {
      static std::size_t n = 0;
      return n;
    }

    static void reset() noexcept
    {
      recv_sqes()       = 0;
      recvmsg_sqes()    = 0;
      async_recv_sqes() = 0;
    }

    static int hook(io_uring* ring, std::size_t, bool) noexcept
    {
      for (unsigned idx = ring->sq.sqe_head; idx != ring->sq.sqe_tail; ++idx) {
        auto const& sqe = ring->sq.sqes[idx & ring->sq.ring_mask];
        if (sqe.opcode == IORING_OP_RECV || sqe.opcode == IORING_OP_RECVMSG) {
          ++recv_sqes();
          if (sqe.opcode == IORING_OP_RECVMSG) { ++recvmsg_sqes(); }
          if ((sqe.flags & IOSQE_ASYNC) != 0U) { ++async_recv_sqes(); }
        }
      }
      return io_uring_submit(ring);
    }
  };

  // 1. ktls_recv_async = true: small (head-only, < 256 KiB scratch) AND large (head + body)
  //    kTLS receives must BOTH submit every kTLS RECVMSG SQE (and 100% of keep-alive RECV/RECVMSG
  //    SQEs) with IOSQE_ASYNC.
  {
    auto svc             = make_https_services(ca, tls::ktls_mode::prefer, true);
    auto opts            = make_transport_opts(2);
    opts.ktls_recv_async = true;
    net::uring_transport tr{opts, services_of(svc)};
    tr.set_submit_hook_for_testing(&sqe_probe::hook);

    sqe_probe::reset();
    std::vector<std::uint8_t> dst_small(small_obj.size());
    iovec iov_small{dst_small.data(), dst_small.size()};
    net::exchange x1{};
    x1.url    = small_srv.endpoint() + "/b/small";
    x1.target = net::body_target::sink;
    x1.sink   = {&iov_small, 1};
    auto res1 = run_single_exchange(tr, 0, std::move(x1));
    ASSERT_TRUE(res1.has_value());
    ASSERT_FALSE(res1->result.ec) << res1->result.ec.message();
    EXPECT_EQ(dst_small, small_obj);

    if (tr.counters().ktls_sessions == 0U) {
      tr.set_submit_hook_for_testing(nullptr);
      tr.shutdown();
      GTEST_SKIP() << "kernel TLS module unavailable on this host";
    }
    // Post-handshake kTLS receives for a 4 KiB (head-only) GET must set IOSQE_ASYNC.
    EXPECT_GT(sqe_probe::async_recv_sqes(), 0U);
    EXPECT_GE(sqe_probe::async_recv_sqes(), sqe_probe::recvmsg_sqes());

    // Keep-alive reuse (zero handshake): 100% of all RECV/RECVMSG SQEs for head-only GET are async.
    sqe_probe::reset();
    std::fill(dst_small.begin(), dst_small.end(), 0u);
    net::exchange x1_reuse{};
    x1_reuse.url    = small_srv.endpoint() + "/b/small";
    x1_reuse.target = net::body_target::sink;
    x1_reuse.sink   = {&iov_small, 1};
    auto res1_reuse = run_single_exchange(tr, 0, std::move(x1_reuse));
    ASSERT_TRUE(res1_reuse.has_value());
    ASSERT_FALSE(res1_reuse->result.ec) << res1_reuse->result.ec.message();
    EXPECT_TRUE(res1_reuse->result.reused);
    EXPECT_EQ(dst_small, small_obj);
    EXPECT_GT(sqe_probe::recv_sqes(), 0U);
    EXPECT_EQ(sqe_probe::async_recv_sqes(), sqe_probe::recv_sqes());

    sqe_probe::reset();
    std::vector<std::uint8_t> dst_large(large_obj.size());
    // Several windows span multiple buffers even after the initial head receive.
    std::array<iovec, 8> iov_large{};
    auto const chunk = dst_large.size() / iov_large.size();
    for (std::size_t i = 0; i < iov_large.size(); ++i) {
      iov_large[i] = {dst_large.data() + i * chunk, chunk};
    }
    net::exchange x2{};
    x2.url    = large_srv.endpoint() + "/b/large";
    x2.target = net::body_target::sink;
    x2.sink   = iov_large;
    auto res2 = run_single_exchange(tr, 1, std::move(x2));
    ASSERT_TRUE(res2.has_value());
    ASSERT_FALSE(res2->result.ec) << res2->result.ec.message();
    EXPECT_EQ(dst_large, large_obj);
    EXPECT_GT(sqe_probe::async_recv_sqes(), 1U);

    // Keep-alive reuse on large GET (head + body): 100% of RECV/RECVMSG SQEs set IOSQE_ASYNC.
    sqe_probe::reset();
    std::fill(dst_large.begin(), dst_large.end(), 0u);
    net::exchange x2_reuse{};
    x2_reuse.url    = large_srv.endpoint() + "/b/large";
    x2_reuse.target = net::body_target::sink;
    x2_reuse.sink   = iov_large;
    auto res2_reuse = run_single_exchange(tr, 1, std::move(x2_reuse));
    ASSERT_TRUE(res2_reuse.has_value());
    ASSERT_FALSE(res2_reuse->result.ec) << res2_reuse->result.ec.message();
    EXPECT_TRUE(res2_reuse->result.reused);
    EXPECT_EQ(dst_large, large_obj);
    EXPECT_GT(sqe_probe::recv_sqes(), 1U);
    EXPECT_GT(sqe_probe::recvmsg_sqes(), 0U);
    EXPECT_EQ(sqe_probe::async_recv_sqes(), sqe_probe::recv_sqes());

    tr.set_submit_hook_for_testing(nullptr);
    tr.shutdown();
  }

  // 2. ktls_recv_async = false: no RECV/RECVMSG SQE sets IOSQE_ASYNC.
  {
    auto svc             = make_https_services(ca, tls::ktls_mode::prefer, true);
    auto opts            = make_transport_opts(2);
    opts.ktls_recv_async = false;
    net::uring_transport tr{opts, services_of(svc)};
    tr.set_submit_hook_for_testing(&sqe_probe::hook);

    sqe_probe::reset();
    std::vector<std::uint8_t> dst_small(small_obj.size());
    iovec iov_small{dst_small.data(), dst_small.size()};
    net::exchange x1{};
    x1.url    = small_srv.endpoint() + "/b/small";
    x1.target = net::body_target::sink;
    x1.sink   = {&iov_small, 1};
    auto res1 = run_single_exchange(tr, 0, std::move(x1));
    ASSERT_TRUE(res1.has_value());
    ASSERT_FALSE(res1->result.ec) << res1->result.ec.message();
    EXPECT_EQ(dst_small, small_obj);
    EXPECT_GT(sqe_probe::recv_sqes(), 0U);
    EXPECT_EQ(sqe_probe::async_recv_sqes(), 0U);

    tr.set_submit_hook_for_testing(nullptr);
    tr.shutdown();
  }
}

// =================================================================================================
// 5. HTTPS loopback: TLS 1.3 & 1.2, kTLS modes, Tier 2 & Tier 1, KeyUpdate, body drop, bad CA
// =================================================================================================

TEST(HttpNetTransportTest, HttpsTls13UserSpaceTiersKeyUpdateKeepAliveDropAndBadCa)
{
  auto const object = make_pattern(128 * 1024, 0x55u);
  kt::tls::ca_file const ca{kt::tls::default_pki()};

  std::unordered_map<std::string, kt::key_response_script> scripts;
  {
    kt::response_body_policy ku_policy{};
    ku_policy.chunk_bytes            = 16384;
    ku_policy.key_update_after_bytes = 32768;
    kt::scripted_response s1{};
    s1.body = ku_policy;
    scripts["keyupdate"].gets.push_back(std::move(s1));

    kt::response_body_policy drop_policy{};
    drop_policy.chunk_bytes      = 16384;
    drop_policy.drop_after_bytes = 20000;
    kt::scripted_response s2{};
    s2.body = drop_policy;
    scripts["drop"].gets.push_back(std::move(s2));
  }

  kt::tls::server_ctx_options srv_tls_opts{};
  srv_tls_opts.min_version = TLS1_3_VERSION;
  srv_tls_opts.max_version = TLS1_3_VERSION;
  srv_tls_opts.num_tickets = 2;

  kt::loopback_range_server srv{
    object,
    {},
    {},
    std::move(scripts),
    kt::loopback_tls{.enabled = true,
                     .ctx     = kt::tls::make_server_ctx(kt::tls::default_pki(), srv_tls_opts)}};

  // Test: mode 0 = Tier 2 (built-in record layer), mode 1 = Tier 1 (OpenSSL library),
  // mode 2 = Tier 2 with MSG_WAITALL enabled.
  struct tier_guard {
    ~tier_guard() { net::tls_stream::force_rx_tier_for_testing(-1); }
  } guard;

  for (int mode = 0; mode < 3; ++mode) {
    net::tls_stream::force_rx_tier_for_testing(mode == 1 ? 0 : 1);
    auto svc                = make_https_services(ca, tls::ktls_mode::disable, true);
    auto opts               = make_transport_opts(2);
    opts.user_space.waitall = (mode == 2);
    net::uring_transport tr{opts, services_of(svc)};

    // Normal GET + keep-alive reuse over TLS 1.3 (with NewSessionTicket handling).
    for (int iter = 0; iter < 2; ++iter) {
      std::vector<std::uint8_t> dst(object.size());
      iovec iov{dst.data(), dst.size()};
      net::exchange x{};
      x.url    = srv.endpoint() + "/b/plain";
      x.target = net::body_target::sink;
      x.sink   = {&iov, 1};

      auto const res = run_single_exchange(tr, 0, std::move(x));
      ASSERT_TRUE(res.has_value()) << "mode=" << mode << " iter=" << iter;
      EXPECT_FALSE(res->result.ec) << "mode=" << mode << " ec=" << res->result.ec.message();
      EXPECT_EQ(res->result.meta.status, 200);
      EXPECT_EQ(res->result.reused, iter > 0);
      EXPECT_EQ(dst, object);
    }

    // Mid-body TLS 1.3 KeyUpdate (tier 2 and tier 1 both handle KeyUpdate + reply!).
    {
      std::vector<std::uint8_t> dst(object.size());
      iovec iov{dst.data(), dst.size()};
      net::exchange x{};
      x.url    = srv.endpoint() + "/b/keyupdate";
      x.target = net::body_target::sink;
      x.sink   = {&iov, 1};

      auto const res = run_single_exchange(tr, 0, std::move(x));
      ASSERT_TRUE(res.has_value()) << "mode=" << mode;
      EXPECT_FALSE(res->result.ec) << "mode=" << mode << " ec=" << res->result.ec.message();
      EXPECT_EQ(res->result.meta.status, 200);
      EXPECT_EQ(dst, object);
    }

    // Mid-body abrupt drop without close_notify must report truncated / TLS error.
    {
      net::exchange x{};
      x.url          = srv.endpoint() + "/b/drop";
      x.target       = net::body_target::discard;
      auto const res = run_single_exchange(tr, 0, std::move(x));
      ASSERT_TRUE(res.has_value());
      EXPECT_TRUE(res->result.ec);
    }

    tr.shutdown();
  }
  EXPECT_GE(srv.key_updates_sent(), 3u);
  EXPECT_GE(srv.body_drops(), 3u);

  // Untrusted CA must fail TLS verification with tls_verify_failed.
  {
    net::tls_stream::force_rx_tier_for_testing(-1);
    auto const other_pki = kt::tls::make_pki();
    kt::tls::ca_file const wrong_ca{other_pki};
    auto svc = make_https_services(wrong_ca, tls::ktls_mode::disable, true);
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url          = srv.endpoint() + "/b/plain";
    x.target       = net::body_target::discard;
    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::tls_verify_failed));
    tr.shutdown();
  }
}

TEST(HttpNetTransportTest, HttpsTls12KtlsRequireFallbackAndAsymmetricFailure)
{
  auto const object = make_pattern(32768, 0x77u);
  kt::tls::ca_file const ca{kt::tls::default_pki()};

  kt::tls::server_ctx_options srv_tls_opts{};
  srv_tls_opts.min_version = TLS1_2_VERSION;
  srv_tls_opts.max_version = TLS1_2_VERSION;

  kt::loopback_range_server srv{
    object,
    {},
    {},
    {},
    kt::loopback_tls{.enabled = true,
                     .ctx     = kt::tls::make_server_ctx(kt::tls::default_pki(), srv_tls_opts)}};

  struct ktls_hook_guard {
    ~ktls_hook_guard() { net::tls_support::set_ktls_install_for_testing(nullptr); }
  } guard;

  // Both directions fail -> ktls::prefer falls back cleanly and increments ktls_fallbacks!
  net::tls_support::set_ktls_install_for_testing([](int,
                                                    tls::traffic_keys const&,
                                                    tls::traffic_keys const&,
                                                    bool) noexcept -> tls::ktls::install_result {
    tls::ktls::install_result r{};
    r.rx    = false;
    r.tx    = false;
    r.error = std::make_error_code(std::errc::protocol_not_supported);
    return r;
  });

  {
    auto svc = make_https_services(ca, tls::ktls_mode::prefer, true, tls::version_bound::tls1_2);
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    std::vector<std::uint8_t> dst(object.size());
    iovec iov{dst.data(), dst.size()};
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::sink;
    x.sink   = {&iov, 1};

    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(dst, object);
    EXPECT_GE(tr.counters().ktls_fallbacks, 1u);
    EXPECT_GE(tr.counters().userspace_tls_sessions, 1u);
    tr.shutdown();
  }

  // ktls::require fails hard with ktls_unavailable.
  {
    auto svc = make_https_services(ca, tls::ktls_mode::require, true, tls::version_bound::tls1_2);
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url          = srv.endpoint() + "/b/obj";
    x.target       = net::body_target::discard;
    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::ktls_unavailable));
    tr.shutdown();
  }

  // Asymmetric failure (rx installed, tx refused) cannot fall back -> ktls_unavailable!
  net::tls_support::set_ktls_install_for_testing([](int,
                                                    tls::traffic_keys const&,
                                                    tls::traffic_keys const&,
                                                    bool) noexcept -> tls::ktls::install_result {
    tls::ktls::install_result r{};
    r.rx    = true;
    r.tx    = false;
    r.error = std::make_error_code(std::errc::protocol_not_supported);
    return r;
  });
  {
    auto svc = make_https_services(ca, tls::ktls_mode::prefer, true, tls::version_bound::tls1_2);
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url          = srv.endpoint() + "/b/obj";
    x.target       = net::body_target::discard;
    auto const res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::ktls_unavailable));
    tr.shutdown();
  }
}

TEST(HttpNetTransportTest, KtlsReplyStateMachineHandlesEagainDoneAndFailed)
{
  net::ktls_reply reply{};
  EXPECT_FALSE(reply.owed);

  // EAGAIN -> wait_writable, owed stays true.
  auto st1 = reply.flush(0, nullptr, [](int, tls::ktls::rekey_state*) noexcept {
    return std::make_error_code(std::errc::resource_unavailable_try_again);
  });
  EXPECT_EQ(st1, net::ktls_reply::step::wait_writable);
  EXPECT_TRUE(reply.owed);

  // Succeeds on retry -> done, owed cleared.
  auto st2 = reply.flush(
    0, nullptr, [](int, tls::ktls::rekey_state*) noexcept { return std::error_code{}; });
  EXPECT_EQ(st2, net::ktls_reply::step::done);
  EXPECT_FALSE(reply.owed);

  // Hard error -> failed.
  auto st3 = reply.flush(0, nullptr, [](int, tls::ktls::rekey_state*) noexcept {
    return std::make_error_code(std::errc::broken_pipe);
  });
  EXPECT_EQ(st3, net::ktls_reply::step::failed);
  EXPECT_TRUE(reply.owed);
}

// =================================================================================================
// 6. Timeouts, stall detector, microsecond wait, DNS fallback & table full, IPv6
// =================================================================================================

TEST(HttpNetTransportTest, RequestTimeoutStallDetectorAndMicrosecondWait)
{
  auto const object = make_pattern(65536);

  // 1) Request timeout on held response.
  {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard release{control};
    kt::range_fault_policy fault{};
    fault.body.hold_after_bytes = 0;
    fault.body.control          = control;
    kt::loopback_range_server srv{object, fault};

    auto svc = make_plain_services();
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url     = srv.endpoint() + "/b/obj";
    x.target  = net::body_target::discard;
    x.timeout = 120ms;
    auto res  = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::request_timeout));
    tr.shutdown();
  }

  // 2) Stall detector triggers when body progress stops after initial bytes.
  {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard release{control};
    kt::range_fault_policy fault{};
    fault.body.chunk_bytes      = 4096;
    fault.body.hold_after_bytes = 4096;
    fault.body.control          = control;
    kt::loopback_range_server srv{object, fault};

    auto svc = make_plain_services();
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url               = srv.endpoint() + "/b/obj";
    x.target            = net::body_target::discard;
    x.timeout           = 5000ms;
    x.stall_bytes_per_s = 1024;
    x.stall_time        = 1s;
    auto res            = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::request_timeout));
    EXPECT_GE(tr.counters().stalls, 1u);
    tr.shutdown();
  }

  // A large request header must not count towards the first receive window.
  {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard release{control};
    kt::range_fault_policy fault{};
    fault.body.hold_after_bytes = 0;
    fault.body.control          = control;
    kt::loopback_range_server srv{object, fault};
    auto svc = make_plain_services();
    net::uring_transport tr{make_transport_opts(1), services_of(svc)};
    net::exchange x{};
    x.url               = srv.endpoint() + "/b/stall";
    x.headers           = {{"X-Test", std::string(2048, 'a')}};
    x.stall_bytes_per_s = 1024;
    x.stall_time        = 1s;
    x.timeout           = 1700ms;
    auto const res      = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::request_timeout));
    EXPECT_EQ(tr.counters().stalls, 1U);
  }

  // 3) Microsecond precision of timeout_us() + BOTH wait modes (EPOLL & URING) + defer_flush
  //    staged-SQE deadline tracking.
  {
    auto const small = make_pattern(1024);
    kt::loopback_range_server srv{small};
    auto svc = make_plain_services();

    // 3a) URING wait mode (`defer_flush = true`, wait() submits + waits in one syscall).
    {
      auto opts        = make_transport_opts(1);
      opts.defer_flush = true;
      net::uring_transport tr{opts, services_of(svc)};

      net::exchange x{};
      x.url          = srv.endpoint() + "/b/uring-wait";
      x.target       = net::body_target::buffer;
      x.buffer_limit = 4096;
      x.timeout      = 2000ms;
      tr.submit(0, std::move(x));
      // Before flush(): SQE is staged, timeout_us() MUST already be non-negative and <= timeout!
      EXPECT_EQ(tr.staged_count(), 1u);
      auto const staged_rem = tr.timeout_us();
      EXPECT_GE(staged_rem, 0us);
      EXPECT_LE(staged_rem, 2000ms);

      std::optional<net::uring_transport::completion> done;
      auto const dl = std::chrono::steady_clock::now() + 3000ms;
      while (!done && std::chrono::steady_clock::now() < dl) {
        auto const w = tr.timeout_us();
        tr.wait(w >= 0us ? std::min(w, 20'000us) : 20'000us);
        for (auto& c : tr.poll()) {
          if (c.slot == 0) { done = std::move(c); }
        }
      }
      ASSERT_TRUE(done.has_value());
      EXPECT_FALSE(done->result.ec) << done->result.ec.message();
      EXPECT_EQ(done->result.meta.status, 200);
      EXPECT_EQ(done->result.body.size(), small.size());
      tr.shutdown();
    }

    // 3b) EPOLL wait mode via completion_fd() + epoll_pwait2(timeout_us()).
    {
      net::uring_transport tr{make_transport_opts(1), services_of(svc)};
      unique_fd epfd{::epoll_create1(EPOLL_CLOEXEC)};
      ASSERT_TRUE(epfd.valid());
      epoll_event ev{};
      ev.events  = EPOLLIN;
      ev.data.fd = tr.completion_fd();
      ASSERT_EQ(::epoll_ctl(epfd.get(), EPOLL_CTL_ADD, tr.completion_fd(), &ev), 0);

      net::exchange x{};
      x.url          = srv.endpoint() + "/b/epoll-wait";
      x.target       = net::body_target::buffer;
      x.buffer_limit = 4096;
      x.timeout      = 2000ms;
      tr.submit(0, std::move(x));
      tr.flush();

      std::optional<net::uring_transport::completion> done;
      int epoll_wakes = 0;
      auto const dl   = std::chrono::steady_clock::now() + 3000ms;
      while (!done && std::chrono::steady_clock::now() < dl) {
        for (auto& c : tr.poll()) {
          if (c.slot == 0) { done = std::move(c); }
        }
        if (done) { break; }
        tr.flush();
        auto const rem = tr.timeout_us();
        epoll_event out_ev{};
        int const n =
          epoll_wait_us(epfd.get(), &out_ev, 1, rem >= 0us ? std::min(rem, 50'000us) : 50'000us);
        if (n > 0) { ++epoll_wakes; }
      }
      ASSERT_TRUE(done.has_value());
      EXPECT_FALSE(done->result.ec) << done->result.ec.message();
      EXPECT_EQ(done->result.meta.status, 200);
      EXPECT_EQ(done->result.body.size(), small.size());
      EXPECT_GE(epoll_wakes, 1);
      tr.shutdown();
    }

    // 3c) Sub-millisecond microsecond precision of timeout_us() vs rounded-up timeout_ms().
    {
      auto control = std::make_shared<kt::range_response_control>();
      kt::response_release_guard release{control};
      kt::range_fault_policy fault{};
      fault.body.hold_after_bytes = 0;
      fault.body.control          = control;
      kt::loopback_range_server held_srv{small, fault};

      auto opts        = make_transport_opts(1);
      opts.defer_flush = true;
      net::uring_transport tr{opts, services_of(svc)};

      net::exchange x{};
      x.url     = held_srv.endpoint() + "/b/sub-ms";
      x.target  = net::body_target::discard;
      x.timeout = 4ms;
      tr.submit(0, std::move(x));

      bool saw_sub_ms_non_multiple = false;
      auto const dl                = std::chrono::steady_clock::now() + 20ms;
      while (std::chrono::steady_clock::now() < dl) {
        auto const rem_us = tr.timeout_us();
        if (rem_us > 0us && rem_us < 1000us && (rem_us.count() % 1000 != 0)) {
          saw_sub_ms_non_multiple = true;
          EXPECT_EQ(tr.timeout_ms(), 1);
          break;
        }
      }
      EXPECT_TRUE(saw_sub_ms_non_multiple);

      // Even without calling flush(), poll() expires the staged exchange on timeout!
      std::this_thread::sleep_for(6ms);
      auto& done = tr.poll();
      ASSERT_EQ(done.size(), 1u);
      EXPECT_EQ(done[0].result.ec, http::make_error_code(http::errc::request_timeout));
      tr.shutdown();
    }
  }

  // 4) Response that landed before the deadline is reaped cleanly even on a late poll()!
  {
    unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
    ASSERT_TRUE(lfd.valid());
    int one = 1;
    (void)::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sin{};
    sin.sin_family      = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port        = 0;
    ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
    ASSERT_EQ(::listen(lfd.get(), 4), 0);
    socklen_t slen = sizeof(sin);
    ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
    std::uint16_t const port = ntohs(sin.sin_port);

    struct peer_guard {
      unique_fd& lfd;
      std::thread th;
      ~peer_guard()
      {
        if (lfd.valid()) { ::shutdown(lfd.get(), SHUT_RDWR); }
        lfd.reset();
        if (th.joinable()) { th.join(); }
      }
    } peer{lfd, {}};

    peer.th = std::thread([fd = lfd.get()] {
      unique_fd cfd{::accept(fd, nullptr, nullptr)};
      if (!cfd.valid()) { return; }
      set_sock_timeouts(cfd.get());
      std::string req;
      char buf[512];
      while (req.find("\r\n\r\n") == std::string::npos) {
        ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
        if (n <= 0) { return; }
        req.append(buf, static_cast<std::size_t>(n));
      }
      std::this_thread::sleep_for(60ms);
      std::string const resp =
        "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nok";
      (void)send_all_raw(cfd.get(), resp);
    });

    auto svc = make_plain_services();
    net::uring_transport tr{make_transport_opts(1), services_of(svc)};

    net::exchange x{};
    x.url          = "http://127.0.0.1:" + std::to_string(port) + "/b/late-poll";
    x.target       = net::body_target::buffer;
    x.buffer_limit = 64;
    x.timeout      = 250ms;
    tr.submit(0, std::move(x));
    tr.flush();

    // Pump connect + send until we are waiting in RECV, then stop polling until PAST timeout!
    auto const recv_dl = std::chrono::steady_clock::now() + 40ms;
    while (std::chrono::steady_clock::now() < recv_dl) {
      ASSERT_TRUE(tr.poll().empty());
      tr.wait(2'000us);
    }
    std::this_thread::sleep_for(320ms);  // response arrived at ~60ms; deadline passed at 250ms

    auto& done = tr.poll();
    ASSERT_EQ(done.size(), 1u);
    EXPECT_FALSE(done[0].result.ec) << done[0].result.ec.message();
    EXPECT_EQ(done[0].result.meta.status, 200);
    EXPECT_EQ(std::string_view(reinterpret_cast<char const*>(done[0].result.body.data()),
                               done[0].result.body.size()),
              "ok");
    EXPECT_EQ(tr.counters().timeouts, 0u);
    tr.shutdown();
  }
}

TEST(HttpNetTransportTest, ConnMaxAgeZeroErrorBody64KiB412StalledErrorBodyAndPhaseDnsShutdown)
{
  auto const object = make_pattern(4096);

  // 1) conn_max_age == 0 disables idle age eviction (connection remains reused after idle wait).
  {
    kt::loopback_range_server srv{object};
    auto svc          = make_plain_services();
    auto opts         = make_transport_opts(2);
    opts.conn_max_age = 0ms;
    net::uring_transport tr{opts, services_of(svc)};

    net::exchange x1{};
    x1.url    = srv.endpoint() + "/b/obj";
    x1.target = net::body_target::discard;
    auto r1   = run_single_exchange(tr, 0, std::move(x1));
    ASSERT_TRUE(r1.has_value());
    EXPECT_FALSE(r1->result.ec);
    EXPECT_FALSE(r1->result.reused);

    std::this_thread::sleep_for(60ms);

    net::exchange x2{};
    x2.url    = srv.endpoint() + "/b/obj";
    x2.target = net::body_target::discard;
    auto r2   = run_single_exchange(tr, 0, std::move(x2));
    ASSERT_TRUE(r2.has_value());
    EXPECT_FALSE(r2->result.ec);
    EXPECT_TRUE(r2->result.reused);
    EXPECT_EQ(srv.accepted_connection_count(), 1u);
    tr.shutdown();
  }

  // 2) Raw server: 412 with Content-Length: 1 that stalls before sending the 1-byte error body
  //    MUST still terminate as status 412 with ec == {} (NOT a transient request_timeout!),
  //    error bodies <= 64 KiB drain for keep-alive, and > 64 KiB skip drain and retire connection
  //    even when peer holds the socket open without sending the > 64 KiB body!
  {
    unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
    ASSERT_TRUE(lfd.valid());
    int one = 1;
    (void)::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sin{};
    sin.sin_family      = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port        = 0;
    ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
    ASSERT_EQ(::listen(lfd.get(), 8), 0);
    socklen_t slen = sizeof(sin);
    ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
    std::uint16_t const port = ntohs(sin.sin_port);

    std::atomic<bool> stop_srv{false};
    std::atomic<bool> race412_send_reply{false};
    struct raw_srv_guard {
      std::atomic<bool>& stop;
      unique_fd& lfd;
      std::thread th;
      ~raw_srv_guard()
      {
        stop.store(true, std::memory_order_release);
        if (lfd.valid()) { ::shutdown(lfd.get(), SHUT_RDWR); }
        lfd.reset();
        if (th.joinable()) { th.join(); }
      }
    } srv_guard{stop_srv, lfd, {}};

    srv_guard.th = std::thread([fd = lfd.get(), &stop_srv, &race412_send_reply] {
      while (!stop_srv.load(std::memory_order_acquire)) {
        unique_fd cfd{::accept(fd, nullptr, nullptr)};
        if (!cfd.valid()) { break; }
        set_sock_timeouts(cfd.get());
        std::string req;
        char buf[1024];
        while (req.find("\r\n\r\n") == std::string::npos) {
          ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
          if (n <= 0) { break; }
          req.append(buf, static_cast<std::size_t>(n));
        }
        if (req.find("/stall412") != std::string::npos) {
          std::string const resp =
            "HTTP/1.1 412 Precondition Failed\r\nContent-Length: 1\r\nConnection: "
            "keep-alive\r\n\r\n";
          (void)send_all_raw(cfd.get(), resp);
          // Hold socket open without sending the 1-byte error body until client disconnects/stops.
          (void)::recv(cfd.get(), buf, sizeof(buf), 0);
        } else if (req.find("/race412") != std::string::npos) {
          while (!race412_send_reply.load(std::memory_order_acquire) &&
                 !stop_srv.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(1ms);
          }
          std::string const resp =
            "HTTP/1.1 412 Precondition Failed\r\nContent-Length: 10\r\nConnection: "
            "keep-alive\r\n\r\nERR";
          (void)send_all_raw(cfd.get(), resp);
          (void)::recv(cfd.get(), buf, sizeof(buf), 0);
        } else if (req.find("/chunked404") != std::string::npos) {
          std::string resp =
            "HTTP/1.1 404 Not Found\r\nTransfer-Encoding: chunked\r\n"
            "Connection: keep-alive\r\n\r\n3\r\nERR\r\n";
          if (req.find("/chunked404-complete") != std::string::npos) { resp += "0\r\n\r\n"; }
          (void)send_all_raw(cfd.get(), resp);
          (void)::recv(cfd.get(), buf, sizeof(buf), 0);
        } else if (req.find("/err64k") != std::string::npos) {
          std::string body(64 * 1024, 'x');
          std::string const head =
            "HTTP/1.1 404 Not Found\r\nContent-Length: " + std::to_string(body.size()) +
            "\r\nConnection: keep-alive\r\n\r\n";
          (void)send_all_raw(cfd.get(), head);
          (void)send_all_raw(cfd.get(), body);
          // Serve a second request on the same connection to prove keep-alive reuse!
          std::string req2;
          while (req2.find("\r\n\r\n") == std::string::npos) {
            ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
            if (n <= 0) { break; }
            req2.append(buf, static_cast<std::size_t>(n));
          }
          if (req2.find("\r\n\r\n") != std::string::npos) {
            std::string const ok =
              "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nOK";
            (void)send_all_raw(cfd.get(), ok);
          }
        } else if (req.find("/err65k") != std::string::npos) {
          std::string const head =
            "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 65537\r\nConnection: "
            "keep-alive\r\n\r\n";
          (void)send_all_raw(cfd.get(), head);
          // Hold socket open WITHOUT sending the 65537-byte body until client disconnects/stops.
          // Proves transport skips draining > 64 KiB error bodies instead of waiting for EOF/body!
          char tmp[16];
          (void)::recv(cfd.get(), tmp, sizeof(tmp), 0);
        }
      }
    });

    auto svc         = make_plain_services();
    auto opts        = make_transport_opts(2);
    opts.defer_flush = true;
    net::uring_transport tr{opts, services_of(svc)};
    std::string const base = "http://127.0.0.1:" + std::to_string(port);

    // 412 with stalled 1-byte error body finishes as status 412 (ec == {}), NOT request_timeout!
    {
      net::exchange x{};
      x.url     = base + "/stall412";
      x.target  = net::body_target::discard;
      x.timeout = 120ms;
      auto res  = run_single_exchange(tr, 0, std::move(x));
      ASSERT_TRUE(res.has_value());
      EXPECT_FALSE(res->result.ec) << res->result.ec.message();
      EXPECT_EQ(res->result.meta.status, 412);
      EXPECT_FALSE(tr.established(0));  // stalled connection closed, not pooled
    }

    // 412 head + partial error body arriving in the primary recv CQE that races with cancel /
    // request_timeout while still in phase::head MUST also preserve status 412 + ec == {} (and the
    // buffered error-body prefix), never turning into a retriable request_timeout.
    for (auto const drain :
         {net::sqe_state::none, net::sqe_state::staged, net::sqe_state::in_kernel}) {
      race412_send_reply.store(false, std::memory_order_release);
      auto const prev_sends = tr.counters().sends;
      net::exchange x{};
      x.url     = base + "/race412";
      x.target  = net::body_target::discard;
      x.timeout = 5000ms;
      tr.submit(0, std::move(x));
      tr.flush();
      // 1) Drive CONNECT to completion so post_send() stages op::send.
      auto const dl = std::chrono::steady_clock::now() + 3000ms;
      while (tr.counters().sends == prev_sends && std::chrono::steady_clock::now() < dl) {
        ASSERT_TRUE(tr.poll().empty());
        tr.flush();
        tr.wait(5'000us);
      }
      ASSERT_GT(tr.counters().sends, prev_sends);
      // 2) Submit op::send, wait for its CQE (the only CQE possible before race412_send_reply),
      //    poll it so post_recv_head() stages op::recv, and submit op::recv into the kernel.
      tr.flush();
      tr.wait(2'000'000us);
      ASSERT_TRUE(tr.poll().empty());
      tr.flush();
      ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);
      // 3) Release the server's 412 head + partial 3/10-byte error body, wait for the head RECV
      //    CQE to land in the CQ ring without draining it via poll(), then call abort().
      race412_send_reply.store(true, std::memory_order_release);
      tr.wait(2'000'000us);
      if (drain != net::sqe_state::none) {
        ASSERT_TRUE(tr.poll().empty());  // Parse the head and stage the best-effort body drain.
        if (drain == net::sqe_state::in_kernel) { tr.flush(); }
        ASSERT_EQ(tr.primary_sqe_state(0), drain);
      }
      tr.abort(0, http::make_error_code(http::errc::request_timeout));
      std::optional<net::uring_transport::completion> got;
      while (!got && std::chrono::steady_clock::now() < dl) {
        for (auto& c : tr.poll()) {
          if (c.slot == 0) { got = std::move(c); }
        }
        if (!got) { tr.wait(5'000us); }
      }
      ASSERT_TRUE(got.has_value());
      EXPECT_FALSE(got->result.ec) << got->result.ec.message();
      EXPECT_EQ(got->result.meta.status, 412);
      EXPECT_EQ(std::string(got->result.body.begin(), got->result.body.end()), "ERR");
      EXPECT_FALSE(tr.established(0));
    }

    // A chunked error has no known total length, even when the last chunk is already buffered.
    for (auto const* path : {"/chunked404-complete", "/chunked404-stalled"}) {
      std::string dst = "untouched";
      iovec iov{dst.data(), dst.size()};
      net::exchange x{};
      x.url            = base + path;
      x.target         = net::body_target::sink;
      x.sink           = {&iov, 1};
      x.require_length = true;
      x.timeout        = 4000ms;
      auto const t0    = std::chrono::steady_clock::now();
      auto const res   = run_single_exchange(tr, 0, std::move(x));
      ASSERT_TRUE(res.has_value());
      EXPECT_LT(std::chrono::steady_clock::now() - t0, 1000ms);
      EXPECT_FALSE(res->result.ec);
      EXPECT_EQ(res->result.meta.status, 404);
      EXPECT_EQ(dst, "untouched");
      EXPECT_TRUE(res->result.body.empty());
      EXPECT_FALSE(res->result.reused);
      EXPECT_FALSE(tr.established(0));
    }

    // 404 with 64 KiB error body drains cleanly and reuses the socket for the next request!
    {
      net::exchange x{};
      x.url    = base + "/err64k";
      x.target = net::body_target::discard;
      auto res = run_single_exchange(tr, 0, std::move(x));
      ASSERT_TRUE(res.has_value());
      EXPECT_FALSE(res->result.ec);
      EXPECT_EQ(res->result.meta.status, 404);
      EXPECT_FALSE(res->result.reused);
      EXPECT_EQ(res->result.body.size(), 64u * 1024u);
      EXPECT_TRUE(tr.established(0));

      net::exchange x2{};
      x2.url          = base + "/after64k";
      x2.target       = net::body_target::buffer;
      x2.buffer_limit = 16;
      auto res2       = run_single_exchange(tr, 0, std::move(x2));
      ASSERT_TRUE(res2.has_value());
      EXPECT_FALSE(res2->result.ec);
      EXPECT_EQ(res2->result.meta.status, 200);
      EXPECT_TRUE(res2->result.reused);
    }

    // 500 with > 64 KiB error body skips draining and returns promptly even while peer holds open!
    {
      auto const t0 = std::chrono::steady_clock::now();
      net::exchange x{};
      x.url              = base + "/err65k";
      x.target           = net::body_target::discard;
      x.fresh_connection = true;
      x.timeout          = 4000ms;
      auto res           = run_single_exchange(tr, 0, std::move(x));
      auto const elapsed = std::chrono::steady_clock::now() - t0;
      ASSERT_TRUE(res.has_value());
      EXPECT_FALSE(res->result.ec);
      EXPECT_EQ(res->result.meta.status, 500);
      EXPECT_TRUE(res->result.body.empty());
      EXPECT_FALSE(tr.established(0));
      EXPECT_LT(elapsed, 1000ms);
    }

    tr.shutdown();
  }

  // 3) phase::dns lifecycle: prompt shutdown (< 200ms), abort() on exchange, abort() & close_idle()
  //    on warmup slot, and exchange_deadline < connect_deadline reports request_timeout.
  {
    std::atomic<bool> release_dns{false};
    struct dns_release_guard {
      std::atomic<bool>& flag;
      ~dns_release_guard() { flag.store(true, std::memory_order_release); }
    } release_guard{release_dns};

    net::dns_options dns_opts{};
    dns_opts.lookup_ctx = &release_dns;
    dns_opts.lookup =
      [](void* raw, char const*, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
      auto* flag = static_cast<std::atomic<bool>*>(raw);
      for (int i = 0; i < 400 && !flag->load(std::memory_order_acquire); ++i) {
        std::this_thread::sleep_for(5ms);
      }
      out.push_back(make_ipv4("127.0.0.1", port));
      return 0;
    };

    auto svc             = make_plain_services(dns_opts);
    auto opts            = make_transport_opts(4);
    opts.connect_timeout = 5000ms;
    net::uring_transport tr{opts, services_of(svc)};

    // 3a) abort() while exchange slot 0 is in phase::dns completes immediately with
    //     operation_canceled.
    {
      net::exchange x{};
      x.url    = "http://slow-dns.test:80/b/abort";
      x.target = net::body_target::discard;
      tr.submit(0, std::move(x));
      ASSERT_TRUE(tr.busy(0));
      tr.abort(0);
      EXPECT_FALSE(tr.busy(0));
      auto& done = tr.poll();
      ASSERT_EQ(done.size(), 1u);
      EXPECT_EQ(done[0].slot, 0u);
      EXPECT_EQ(done[0].result.ec, std::make_error_code(std::errc::operation_canceled));
    }

    // 3b) exchange_deadline < connect_deadline in phase::dns: timeout_us() tracks exchange_deadline
    //     AND check_deadlines() reports request_timeout (NOT connect_timeout)!
    {
      net::exchange x{};
      x.url     = "http://slow-dns.test:80/b/short-timeout";
      x.target  = net::body_target::discard;
      x.timeout = 40ms;
      tr.submit(0, std::move(x));
      ASSERT_TRUE(tr.busy(0));
      auto const rem = tr.timeout_us();
      EXPECT_GE(rem, 0us);
      EXPECT_LE(rem, 40ms);
      std::this_thread::sleep_for(55ms);
      auto& done = tr.poll();
      ASSERT_EQ(done.size(), 1u);
      EXPECT_EQ(done[0].slot, 0u);
      EXPECT_EQ(done[0].result.ec, http::make_error_code(http::errc::request_timeout));
      EXPECT_FALSE(tr.busy(0));
    }

    // 3c) Warmup slots in phase::dns: abort() & close_idle() cleanly clear them with no spurious
    //     completion, and shutdown() finishes promptly (< 200ms) while remaining slot is in dns!
    tr.warmup("http://slow-dns.test:80");
    EXPECT_TRUE(tr.busy(0));
    EXPECT_TRUE(tr.busy(1));
    EXPECT_TRUE(tr.busy(2));

    tr.abort(0);
    EXPECT_FALSE(tr.busy(0));
    tr.close_idle(1);
    EXPECT_FALSE(tr.busy(1));
    EXPECT_TRUE(tr.poll().empty());

    auto const t0 = std::chrono::steady_clock::now();
    tr.shutdown();
    auto const elapsed = std::chrono::steady_clock::now() - t0;
    EXPECT_FALSE(tr.busy(2));
    EXPECT_LT(elapsed, 200ms);
  }
}

TEST(HttpNetTransportTest, DnsBenchFallbackAndTableFullThroughTransport)
{
  auto const object = make_pattern(2048);
  kt::loopback_range_server srv{object};

  // Obtain an unbound/closed loopback port so connect returns ECONNREFUSED.
  unique_fd closed_fd{::socket(AF_INET, SOCK_STREAM, 0)};
  ASSERT_TRUE(closed_fd.valid());
  sockaddr_in sin{};
  sin.sin_family      = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port        = 0;
  ASSERT_EQ(::bind(closed_fd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
  socklen_t slen = sizeof(sin);
  ASSERT_EQ(::getsockname(closed_fd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
  std::uint16_t const dead_port = ntohs(sin.sin_port);
  closed_fd.reset();

  struct lookup_ctx_t {
    std::uint16_t dead_port;
    std::uint16_t live_port;
  } ctx{dead_port, srv.port()};

  net::dns_options dns_opts{};
  dns_opts.lookup_ctx = &ctx;
  dns_opts.lookup =
    [](void* raw, char const* host, std::uint16_t port, std::vector<sockaddr_storage>& out) -> int {
    auto* c = static_cast<lookup_ctx_t*>(raw);
    if (std::strcmp(host, "dual.test") == 0) {
      out.push_back(make_ipv4("127.0.0.1", c->dead_port));
      out.push_back(make_ipv4("127.0.0.1", c->live_port));
      return 0;
    }
    out.push_back(make_ipv4("127.0.0.1", port));
    return 0;
  };

  auto svc = make_plain_services(dns_opts);
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};

  // First exchange hits dead_port -> connect fails, benches dead_port, and immediately falls back
  // to live_port within the same exchange!
  {
    net::exchange x{};
    x.url    = "http://dual.test:" + std::to_string(srv.port()) + "/b/obj";
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_EQ(tr.counters().connect_failures, 1u);
  }
  // Second exchange on a fresh connection skips the benched dead_port -> zero new connect failures!
  {
    net::exchange x{};
    x.url              = "http://dual.test:" + std::to_string(srv.port()) + "/b/obj";
    x.target           = net::body_target::discard;
    x.fresh_connection = true;
    auto res           = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 200);
    EXPECT_EQ(tr.counters().connect_failures, 1u);
  }

  // Fill remaining 255 DNS table entries -> 257th host fails with non-retriable dns_table_full!
  for (std::size_t i = 0; i < net::dns_resolver::max_hosts - 1; ++i) {
    (void)svc.dns().intern("fill-" + std::to_string(i) + ".test", 80);
  }
  {
    net::exchange x{};
    x.url    = "http://overflow-257.test:80/b/obj";
    x.target = net::body_target::discard;
    auto res = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::dns_table_full));
    EXPECT_FALSE(http::is_retriable(res->result.ec));
    // Pre-start_exchange failure must NOT leak stale response_meta from the prior 200 on slot 0.
    EXPECT_EQ(res->result.meta.status, 0u);
    EXPECT_FALSE(res->result.meta.retry_after_present);
    EXPECT_TRUE(res->result.meta.etag.empty());
  }

  tr.shutdown();
}

TEST(HttpNetTransportTest, Ipv6LoopbackHttpsWhenAvailable)
{
  unique_fd probe{::socket(AF_INET6, SOCK_STREAM, 0)};
  if (!probe.valid()) { GTEST_SKIP() << "IPv6 unavailable"; }
  sockaddr_in6 sin6{};
  sin6.sin6_family = AF_INET6;
  sin6.sin6_addr   = in6addr_loopback;
  sin6.sin6_port   = 0;
  bool const can_bind =
    (::bind(probe.get(), reinterpret_cast<sockaddr*>(&sin6), sizeof(sin6)) == 0);
  probe.reset();
  if (!can_bind) { GTEST_SKIP() << "IPv6 loopback [::1] unavailable"; }

  auto const object = make_pattern(16384, 0x99u);
  kt::tls::ca_file const ca{kt::tls::default_pki()};
  kt::loopback_range_server srv{
    object, {}, {}, {}, kt::loopback_tls{.enabled = true}, /*ipv6=*/true};

  auto svc = make_https_services(ca, tls::ktls_mode::disable, true);
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};

  std::vector<std::uint8_t> dst(object.size());
  iovec iov{dst.data(), dst.size()};
  net::exchange x{};
  x.url    = srv.endpoint() + "/b/obj";
  x.target = net::body_target::sink;
  x.sink   = {&iov, 1};

  auto const res = run_single_exchange(tr, 0, std::move(x));
  ASSERT_TRUE(res.has_value());
  EXPECT_FALSE(res->result.ec) << res->result.ec.message();
  EXPECT_EQ(res->result.meta.status, 200);
  EXPECT_EQ(dst, object);
  tr.shutdown();
}

// =================================================================================================
// 7. SQE 3-state machine & T1 fault isolation
// =================================================================================================

TEST(HttpNetTransportTest, StagedPrimarySqeRevokedInPlaceOnAbortBeforeSubmit)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  auto opts        = make_transport_opts(2);
  opts.defer_flush = true;
  net::uring_transport tr{opts, services_of(svc)};

  net::exchange x{};
  x.url    = srv.endpoint() + "/b/obj";
  x.target = net::body_target::discard;
  tr.submit(0, std::move(x));

  EXPECT_TRUE(tr.busy(0));
  EXPECT_EQ(tr.primary_sqe_state(0), net::sqe_state::staged);
  EXPECT_EQ(tr.cancel_sqe_state(0), net::sqe_state::none);
  EXPECT_EQ(tr.staged_count(), 1u);

  // Abort while STAGED: revokes primary SQE in place, stages ZERO cancel SQEs, completes
  // immediately.
  tr.abort(0);
  EXPECT_EQ(tr.primary_sqe_state(0), net::sqe_state::none);
  EXPECT_EQ(tr.cancel_sqe_state(0), net::sqe_state::none);
  EXPECT_EQ(tr.staged_count(), 0u);
  EXPECT_FALSE(tr.busy(0));

  auto& done = tr.poll();
  ASSERT_EQ(done.size(), 1u);
  EXPECT_EQ(done[0].slot, 0u);
  EXPECT_EQ(done[0].result.ec, std::make_error_code(std::errc::operation_canceled));

  // Flush the revoked NOP SQE and verify server never accepted any connection.
  tr.flush();
  tr.poll();
  std::this_thread::sleep_for(20ms);
  EXPECT_EQ(srv.accepted_connection_count(), 0u);
  tr.shutdown();
}

namespace submit_hook_state {
std::atomic<int> calls{0};
int partial_one_then_eio(io_uring* ring, std::size_t, bool) noexcept
{
  int const c = calls.fetch_add(1) + 1;
  if (c == 1) {
    // Submit ONLY the first 1 SQE to the real kernel, leave the remaining 2 unaccepted,
    // and return -EIO so submit_staged() observes accepted == 1 (via sq.khead delta) + -EIO!
    unsigned const orig_tail = ring->sq.sqe_tail;
    unsigned const head      = ring->sq.sqe_head;
    ring->sq.sqe_tail        = head + 1;
    int const ok             = ::io_uring_submit(ring);
    (void)ok;
    ring->sq.sqe_tail = orig_tail;
    return -EIO;
  }
  return ::io_uring_submit(ring);
}

int pure_eio(io_uring*, std::size_t, bool) noexcept
{
  calls.fetch_add(1);
  return -EIO;
}

int sqpoll_publish_then_eio(io_uring* ring, std::size_t, bool) noexcept
{
  calls.fetch_add(1);
  (void)::io_uring_submit(ring);
  return -EIO;
}

int swallow_submit_for_synthetic_cqe(io_uring* ring, std::size_t, bool) noexcept
{
  unsigned const n  = ring->sq.sqe_tail - ring->sq.sqe_head;
  ring->sq.sqe_head = ring->sq.sqe_tail;
  return static_cast<int>(n);
}

std::atomic<int> transient_rc{-EBUSY};
int transient_once_then_real(io_uring* ring, std::size_t, bool) noexcept
{
  if (calls.fetch_add(1) == 0) { return transient_rc.load(std::memory_order_relaxed); }
  return ::io_uring_submit(ring);
}

int sqpoll_single_submit_no_advance(io_uring*, std::size_t, bool) noexcept
{
  calls.fetch_add(1);
  // Returns > 0 without advancing sq.khead — simulates SQPOLL kernel thread not yet consuming
  // published SQEs. submit_staged() MUST exit after 1 call without busy-spinning!
  return 1;
}
}  // namespace submit_hook_state

TEST(HttpNetTransportTest, PartialSubmitFailureIsolatesAcceptedVsUnacceptedSqesWithoutResubmit)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  auto opts        = make_transport_opts(3);
  opts.defer_flush = true;
  net::uring_transport tr{opts, services_of(svc)};

  for (std::size_t i = 0; i < 3; ++i) {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    tr.submit(i, std::move(x));
  }
  ASSERT_EQ(tr.staged_count(), 3u);

  submit_hook_state::calls.store(0);
  tr.set_submit_hook_for_testing(&submit_hook_state::partial_one_then_eio);

  // Trigger flush(): slot 0 accepted by kernel (in_kernel), slots 1 & 2 revoked & failed with EIO!
  tr.flush();
  EXPECT_TRUE(tr.ring_faulted());
  EXPECT_EQ(tr.ring_fault_error(), std::errc::io_error);
  EXPECT_EQ(submit_hook_state::calls.load(), 1);
  EXPECT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);
  EXPECT_EQ(tr.primary_sqe_state(1), net::sqe_state::none);
  EXPECT_EQ(tr.primary_sqe_state(2), net::sqe_state::none);
  EXPECT_TRUE(tr.busy(0));
  EXPECT_FALSE(tr.busy(1));
  EXPECT_FALSE(tr.busy(2));

  // Collect slots 1 & 2 immediately from poll(), then reap slot 0 via zero-submit poll()!
  std::array<std::optional<std::error_code>, 3> got_ec;
  auto const deadline = std::chrono::steady_clock::now() + 3000ms;
  while ((!got_ec[0] || !got_ec[1] || !got_ec[2]) && std::chrono::steady_clock::now() < deadline) {
    for (auto const& c : tr.poll()) {
      got_ec[c.slot] = c.result.ec;
    }
    if (!got_ec[0]) { std::this_thread::sleep_for(5ms); }
  }
  for (std::size_t i = 0; i < 3; ++i) {
    ASSERT_TRUE(got_ec[i].has_value()) << "slot " << i;
    EXPECT_EQ(*got_ec[i], std::errc::io_error) << "slot " << i;
    EXPECT_FALSE(tr.busy(i));
  }
  EXPECT_EQ(submit_hook_state::calls.load(), 1);  // ZERO resubmits after ring fault!

  // New submit on a faulted ring fails immediately with EIO without touching io_uring_submit.
  {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    tr.submit(1, std::move(x));
    auto& done = tr.poll();
    ASSERT_EQ(done.size(), 1u);
    EXPECT_EQ(done[0].slot, 1u);
    EXPECT_EQ(done[0].result.ec, std::errc::io_error);
    EXPECT_EQ(submit_hook_state::calls.load(), 1);
  }

  tr.shutdown();
  EXPECT_EQ(submit_hook_state::calls.load(), 1);
}

TEST(HttpNetTransportTest, PureSubmitFailureRevokesAllStagedSqesWithZeroGhostWaits)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  auto opts        = make_transport_opts(2);
  opts.defer_flush = true;
  net::uring_transport tr{opts, services_of(svc)};

  for (std::size_t i = 0; i < 2; ++i) {
    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    tr.submit(i, std::move(x));
  }

  submit_hook_state::calls.store(0);
  tr.set_submit_hook_for_testing(&submit_hook_state::pure_eio);
  tr.flush();

  EXPECT_TRUE(tr.ring_faulted());
  EXPECT_EQ(tr.in_kernel_count(), 0u);
  EXPECT_EQ(tr.staged_count(), 0u);
  EXPECT_FALSE(tr.busy(0));
  EXPECT_FALSE(tr.busy(1));

  auto& done = tr.poll();
  ASSERT_EQ(done.size(), 2u);
  EXPECT_EQ(done[0].result.ec, std::errc::io_error);
  EXPECT_EQ(done[1].result.ec, std::errc::io_error);
  tr.shutdown();
}

TEST(HttpNetTransportTest, SqpollSubmitFailureKeepsPublishedSqesInKernelUntilReaped)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  auto opts        = make_transport_opts(2);
  opts.sqpoll      = true;
  opts.defer_flush = true;
  std::unique_ptr<net::uring_transport> tr;
  try {
    tr = std::make_unique<net::uring_transport>(opts, services_of(svc));
  } catch (std::system_error const&) {
    GTEST_SKIP() << "IORING_SETUP_SQPOLL not permitted in this environment";
  }

  net::exchange x{};
  x.url    = srv.endpoint() + "/b/obj";
  x.target = net::body_target::discard;
  tr->submit(0, std::move(x));

  submit_hook_state::calls.store(0);
  tr->set_submit_hook_for_testing(&submit_hook_state::sqpoll_publish_then_eio);
  tr->flush();

  EXPECT_TRUE(tr->ring_faulted());
  EXPECT_EQ(tr->primary_sqe_state(0), net::sqe_state::in_kernel);

  auto const deadline = std::chrono::steady_clock::now() + 3000ms;
  std::optional<std::error_code> ec;
  while (!ec && std::chrono::steady_clock::now() < deadline) {
    for (auto const& c : tr->poll()) {
      if (c.slot == 0) { ec = c.result.ec; }
    }
    if (!ec) { std::this_thread::sleep_for(5ms); }
  }
  ASSERT_TRUE(ec.has_value());
  EXPECT_EQ(*ec, std::errc::io_error);
  EXPECT_EQ(submit_hook_state::calls.load(), 1);
  EXPECT_EQ(srv.get_count(), 0u);
  EXPECT_FALSE(tr->busy(0));
  tr->shutdown();
}

TEST(HttpNetTransportTest, TransientSubmitEbusyEagainAndSqpollNoSpin)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  // 1) -EBUSY and -EAGAIN from io_uring_submit() do NOT hang and do NOT fault the ring; staged
  //    SQEs remain staged and complete cleanly on the next flush().
  for (int const err : {-EBUSY, -EAGAIN}) {
    auto opts        = make_transport_opts(1);
    opts.defer_flush = true;
    net::uring_transport tr{opts, services_of(svc)};

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/retry";
    x.target = net::body_target::discard;
    tr.submit(0, std::move(x));
    ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::staged);

    submit_hook_state::calls.store(0);
    submit_hook_state::transient_rc.store(err, std::memory_order_relaxed);
    tr.set_submit_hook_for_testing(&submit_hook_state::transient_once_then_real);

    tr.flush();  // Returns promptly on -EBUSY/-EAGAIN without faulting!
    EXPECT_EQ(submit_hook_state::calls.load(), 1);
    EXPECT_FALSE(tr.ring_faulted());
    EXPECT_EQ(tr.primary_sqe_state(0), net::sqe_state::staged);

    // Subsequent real flush() submits and completes the exchange normally.
    std::optional<net::uring_transport::completion> done;
    auto const dl = std::chrono::steady_clock::now() + 3000ms;
    while (!done && std::chrono::steady_clock::now() < dl) {
      tr.flush();
      for (auto& c : tr.poll()) {
        if (c.slot == 0) { done = std::move(c); }
      }
      if (!done) { tr.wait(10'000us); }
    }
    ASSERT_TRUE(done.has_value());
    EXPECT_FALSE(done->result.ec) << done->result.ec.message();
    EXPECT_EQ(done->result.meta.status, 200);
    tr.shutdown();
  }

  // 2) Under SQPOLL (when permitted), submit_staged() does NOT spin when rc > 0 while SQEs are
  //    still waiting to be picked up by the SQPOLL kernel thread.
  {
    auto opts        = make_transport_opts(1);
    opts.sqpoll      = true;
    opts.defer_flush = true;
    std::unique_ptr<net::uring_transport> tr;
    try {
      tr = std::make_unique<net::uring_transport>(opts, services_of(svc));
    } catch (std::system_error const&) {
      return;  // SQPOLL not permitted in this environment; part 1 already ran.
    }

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/sqpoll-nospin";
    x.target = net::body_target::discard;
    tr->submit(0, std::move(x));

    submit_hook_state::calls.store(0);
    tr->set_submit_hook_for_testing(&submit_hook_state::sqpoll_single_submit_no_advance);
    tr->flush();
    EXPECT_EQ(submit_hook_state::calls.load(), 1);
    EXPECT_FALSE(tr->ring_faulted());

    // Restore real submit hook and finish the exchange cleanly so ~uring_transport() drains
    // cleanly.
    tr->set_submit_hook_for_testing(nullptr);
    tr->abort(0);
    auto const dl = std::chrono::steady_clock::now() + 3000ms;
    while (tr->busy(0) && std::chrono::steady_clock::now() < dl) {
      tr->flush();
      (void)tr->poll();
      if (tr->busy(0)) { tr->wait(5'000us); }
    }
    tr->shutdown();
  }
}

TEST(HttpNetTransportTest, RingFaultDrainsBlockedInKernelRecvPromptlyWithZeroResubmits)
{
  // Regression: slot 0 has a blocked in-kernel RECV on a stalled peer while slot 1
  // triggers a submit -EIO ring fault. enter_ring_fault() nudges slot 0's socket via shutdown(),
  // timeout_us() returns a bounded <= 10ms drain slice, and poll()/wait() reaps slot 0 promptly
  // with zero further io_uring_submit() calls!
  auto const object = make_pattern(65536);
  auto control      = std::make_shared<kt::range_response_control>();
  kt::response_release_guard release{control};
  kt::range_fault_policy fault{};
  fault.body.chunk_bytes      = 4096;
  fault.body.hold_after_bytes = 4096;
  fault.body.control          = control;
  kt::loopback_range_server srv{object, fault};

  auto svc = make_plain_services();
  net::uring_transport tr{make_transport_opts(2), services_of(svc)};

  net::exchange x0{};
  x0.url     = srv.endpoint() + "/b/stalled";
  x0.target  = net::body_target::discard;
  x0.timeout = 10'000ms;
  tr.submit(0, std::move(x0));
  tr.flush();

  auto const hold_dl = std::chrono::steady_clock::now() + 3000ms;
  while (!control->wait_for_holds(1, 5ms) && std::chrono::steady_clock::now() < hold_dl) {
    ASSERT_TRUE(tr.poll().empty());
    tr.wait(5'000us);
  }
  ASSERT_TRUE(control->wait_for_holds(1, 0ms));
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(tr.poll().empty());
    tr.wait(5'000us);
  }
  ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);

  // Trigger a ring fault on slot 1 while slot 0 is blocked in-kernel on RECV.
  submit_hook_state::calls.store(0);
  tr.set_submit_hook_for_testing(&submit_hook_state::pure_eio);
  net::exchange x1{};
  x1.url    = srv.endpoint() + "/b/fault";
  x1.target = net::body_target::discard;
  tr.submit(1, std::move(x1));
  tr.flush();

  ASSERT_TRUE(tr.ring_faulted());
  EXPECT_EQ(submit_hook_state::calls.load(), 1);
  // Bounded drain timeout while in_kernel_count() > 0.
  if (tr.in_kernel_count() > 0) {
    auto const drain_us = tr.timeout_us();
    EXPECT_GE(drain_us, 0us);
    EXPECT_LE(drain_us, 10'000us);
  }

  std::array<std::optional<std::error_code>, 2> got_ec;
  auto const t0 = std::chrono::steady_clock::now();
  auto const dl = t0 + 1500ms;
  while ((!got_ec[0] || !got_ec[1]) && std::chrono::steady_clock::now() < dl) {
    for (auto const& c : tr.poll()) {
      got_ec[c.slot] = c.result.ec;
    }
    if (!got_ec[0] || !got_ec[1]) {
      auto const w = tr.timeout_us();
      tr.wait(w >= 0us ? w : 5'000us);
    }
  }
  auto const elapsed = std::chrono::steady_clock::now() - t0;
  ASSERT_TRUE(got_ec[0].has_value());
  ASSERT_TRUE(got_ec[1].has_value());
  EXPECT_EQ(*got_ec[0], std::errc::io_error);
  EXPECT_EQ(*got_ec[1], std::errc::io_error);
  EXPECT_LT(elapsed, 1000ms);
  EXPECT_FALSE(tr.busy(0));
  EXPECT_FALSE(tr.busy(1));
  EXPECT_EQ(tr.in_kernel_count(), 0u);
  EXPECT_EQ(submit_hook_state::calls.load(), 1);  // ZERO resubmits!
  tr.shutdown();
}

TEST(HttpNetTransportTest, AbortFlushWaitWithoutIntermediatePollCancelsPromptly)
{
  // Regression: abort(0) MUST stage the ASYNC_CANCEL SQE immediately so a caller
  // doing `abort(0); flush(); wait(...); poll();` wakes up promptly without an extra poll() first!
  auto const object = make_pattern(65536);
  auto control      = std::make_shared<kt::range_response_control>();
  kt::response_release_guard release{control};
  kt::range_fault_policy fault{};
  fault.body.chunk_bytes      = 4096;
  fault.body.hold_after_bytes = 4096;
  fault.body.control          = control;
  kt::loopback_range_server srv{object, fault};

  auto svc         = make_plain_services();
  auto opts        = make_transport_opts(1);
  opts.defer_flush = false;
  net::uring_transport tr{opts, services_of(svc)};

  net::exchange x{};
  x.url     = srv.endpoint() + "/b/stalled";
  x.target  = net::body_target::discard;
  x.timeout = 10'000ms;
  tr.submit(0, std::move(x));
  tr.flush();

  auto const hold_dl = std::chrono::steady_clock::now() + 3000ms;
  while (!control->wait_for_holds(1, 5ms) && std::chrono::steady_clock::now() < hold_dl) {
    ASSERT_TRUE(tr.poll().empty());
    tr.flush();
    tr.wait(5'000us);
  }
  ASSERT_TRUE(control->wait_for_holds(1, 0ms));
  for (int i = 0; i < 4; ++i) {
    ASSERT_TRUE(tr.poll().empty());
    tr.flush();
    tr.wait(5'000us);
  }
  ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);

  // Immediately abort -> cancel SQE MUST already be STAGED before any poll()!
  tr.abort(0);
  EXPECT_EQ(tr.cancel_sqe_state(0), net::sqe_state::staged);

  // EPOLL must arm a retry when the last flush before sleeping cannot submit the cancel.
  submit_hook_state::calls.store(0);
  submit_hook_state::transient_rc.store(-EAGAIN);
  tr.set_submit_hook_for_testing(&submit_hook_state::transient_once_then_real);
  tr.flush();
  ASSERT_EQ(tr.cancel_sqe_state(0), net::sqe_state::staged);
  EXPECT_GT(tr.timeout_us(), 0us);
  EXPECT_LE(tr.timeout_us(), 1ms);

  // Flush + wait directly (NO intermediate poll()!) -> wakes up promptly!
  auto const t0 = std::chrono::steady_clock::now();
  tr.flush();
  EXPECT_EQ(tr.cancel_sqe_state(0), net::sqe_state::in_kernel);
  tr.wait(2'000'000us);
  auto const wake_elapsed = std::chrono::steady_clock::now() - t0;
  EXPECT_LT(wake_elapsed, 500ms);

  std::optional<net::uring_transport::completion> done;
  auto const dl = std::chrono::steady_clock::now() + 2000ms;
  while (!done && std::chrono::steady_clock::now() < dl) {
    for (auto& c : tr.poll()) {
      if (c.slot == 0) { done = std::move(c); }
    }
    if (!done) { tr.wait(5'000us); }
  }
  ASSERT_TRUE(done.has_value());
  EXPECT_EQ(done->result.ec, std::make_error_code(std::errc::operation_canceled));
  EXPECT_FALSE(tr.busy(0));
  tr.shutdown();
}

// =================================================================================================
// 8. Dual-CQE reaping & primary error precedence (real loopback + deterministic CQE ordering)
// =================================================================================================

TEST(HttpNetTransportTest, RealLoopbackAbortMidFlightAndAbortRaceWithConnect)
{
  auto const object = make_pattern(65536);

  // 1) Real mid-flight abort on held response waits for BOTH primary and cancel CQEs.
  {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard release{control};
    kt::range_fault_policy fault{};
    fault.body.chunk_bytes      = 4096;
    fault.body.hold_after_bytes = 4096;
    fault.body.control          = control;
    kt::loopback_range_server srv{object, fault};

    auto svc = make_plain_services();
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    tr.submit(0, std::move(x));
    tr.flush();

    // Pump reactor while server sends headers + first 4096 bytes and reaches hold point.
    auto const hold_deadline = std::chrono::steady_clock::now() + 3000ms;
    while (!control->wait_for_holds(1, 5ms) && std::chrono::steady_clock::now() < hold_deadline) {
      ASSERT_TRUE(tr.poll().empty());
      tr.wait(5'000us);
    }
    ASSERT_TRUE(control->wait_for_holds(1, 0ms));
    for (int i = 0; i < 5; ++i) {
      ASSERT_TRUE(tr.poll().empty());
      tr.wait(5'000us);
    }
    ASSERT_TRUE(tr.busy(0));
    ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);

    tr.abort(0);
    std::vector<net::uring_transport::completion> collected;
    auto const deadline = std::chrono::steady_clock::now() + 3000ms;
    while (tr.busy(0) && std::chrono::steady_clock::now() < deadline) {
      for (auto& c : tr.poll()) {
        collected.push_back(std::move(c));
      }
      if (tr.busy(0)) { tr.wait(10'000us); }
    }
    for (auto& c : tr.poll()) {
      collected.push_back(std::move(c));
    }
    EXPECT_FALSE(tr.busy(0));
    ASSERT_EQ(collected.size(), 1u);
    EXPECT_EQ(collected[0].result.ec, std::make_error_code(std::errc::operation_canceled));
    tr.shutdown();
  }

  // 2) Real loopback CONNECT returns 0 while abort(0) is called BEFORE polling the connect CQE:
  //    must NOT proceed to send any HTTP request bytes and must complete ONCE with
  //    operation_canceled.
  {
    kt::loopback_range_server srv{object};
    auto svc = make_plain_services();
    net::uring_transport tr{make_transport_opts(2), services_of(svc)};

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    tr.submit(0, std::move(x));
    tr.flush();  // submit CONNECT into kernel WITHOUT polling its CQE yet

    std::this_thread::sleep_for(25ms);
    tr.abort(0);

    std::vector<net::uring_transport::completion> collected;
    auto const deadline = std::chrono::steady_clock::now() + 3000ms;
    while (tr.busy(0) && std::chrono::steady_clock::now() < deadline) {
      for (auto& c : tr.poll()) {
        collected.push_back(std::move(c));
      }
      if (tr.busy(0)) { tr.wait(10'000us); }
    }
    for (auto& c : tr.poll()) {
      collected.push_back(std::move(c));
    }
    EXPECT_FALSE(tr.busy(0));
    ASSERT_EQ(collected.size(), 1u);
    EXPECT_EQ(collected[0].result.ec, std::make_error_code(std::errc::operation_canceled));
    EXPECT_EQ(srv.get_count(), 0u);  // ZERO HTTP bytes sent after canceled CONNECT!
    tr.shutdown();
  }
}

TEST(HttpNetTransportTest, DeterministicDualCqeOrderingAndPrimaryErrorPrecedence)
{
  auto const object = make_pattern(4096);
  kt::loopback_range_server srv{object};
  auto svc = make_plain_services();

  auto run_dual_cqe_case = [&](bool connect_op,
                               bool primary_first,
                               int primary_res,
                               int cancel_res,
                               std::error_code expected_ec,
                               bool reuse = false) {
    auto opts        = make_transport_opts(1);
    opts.defer_flush = true;
    net::uring_transport tr{opts, services_of(svc)};
    if (reuse) {
      net::exchange warm{};
      warm.url         = srv.endpoint() + "/b/obj";
      auto const first = run_single_exchange(tr, 0, std::move(warm));
      ASSERT_TRUE(first.has_value());
      ASSERT_FALSE(first->result.ec);
      ASSERT_TRUE(tr.established(0));
    }
    tr.set_submit_hook_for_testing(&submit_hook_state::swallow_submit_for_synthetic_cqe);

    // RAII guard: if any ASSERT_* fails mid-case, synthesize remaining CQEs so ~uring_transport()
    // never hangs waiting on swallowed synthetic SQEs!
    struct synthetic_cqe_guard {
      net::uring_transport& tr;
      ~synthetic_cqe_guard()
      {
        auto const t = tr.slot_tags_for_testing(0);
        if (tr.primary_sqe_state(0) == net::sqe_state::in_kernel) {
          tr.dispatch_cqe_for_testing(t.primary, -ECANCELED, 0);
        }
        if (tr.cancel_sqe_state(0) == net::sqe_state::in_kernel) {
          tr.dispatch_cqe_for_testing(t.cancel, -ENOENT, 0);
        }
      }
    } cqe_guard{tr};

    net::exchange x{};
    x.url    = srv.endpoint() + "/b/obj";
    x.target = net::body_target::discard;
    tr.submit(0, std::move(x));
    tr.flush();  // CONNECT on a new connection, SEND on a reused connection.

    if (!connect_op && !reuse) {
      auto const t1 = tr.slot_tags_for_testing(0);
      tr.dispatch_cqe_for_testing(t1.primary, /*res=*/0, /*flags=*/0);
      tr.flush();  // promotes SEND primary to in_kernel
    }

    // Abort while primary is in_kernel -> stages cancel SQE immediately; flush() promotes to
    // in_kernel.
    tr.abort(0);
    ASSERT_EQ(tr.cancel_sqe_state(0), net::sqe_state::staged);
    ASSERT_TRUE(tr.poll().empty());
    tr.flush();
    ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);
    ASSERT_EQ(tr.cancel_sqe_state(0), net::sqe_state::in_kernel);

    auto const tags = tr.slot_tags_for_testing(0);
    if (primary_first) {
      tr.dispatch_cqe_for_testing(tags.primary, primary_res, 0);
      EXPECT_TRUE(tr.busy(0));  // MUST remain busy until cancel CQE is reaped!
      EXPECT_TRUE(tr.poll().empty());
      tr.dispatch_cqe_for_testing(tags.cancel, cancel_res, 0);
    } else {
      tr.dispatch_cqe_for_testing(tags.cancel, cancel_res, 0);
      EXPECT_TRUE(tr.busy(0));  // MUST remain busy until primary CQE is reaped!
      EXPECT_TRUE(tr.poll().empty());
      tr.dispatch_cqe_for_testing(tags.primary, primary_res, 0);
    }

    EXPECT_FALSE(tr.busy(0));
    if (connect_op && primary_res == 0) {
      EXPECT_EQ(tr.counters().sends, 0u);  // No SEND staged after canceled CONNECT!
      EXPECT_EQ(tr.staged_count(), 0u);
    }
    auto& done = tr.poll();
    ASSERT_EQ(done.size(), 1u);
    EXPECT_EQ(done[0].slot, 0u);
    EXPECT_EQ(done[0].result.reused, reuse);
    EXPECT_EQ(done[0].result.ec, expected_ec);
    tr.shutdown();
  };

  auto const econnreset = std::error_code{ECONNRESET, std::system_category()};
  auto const ecanceled  = std::make_error_code(std::errc::operation_canceled);

  // Case A: Independent primary I/O error (-ECONNRESET) beats cancel (-ENOENT) in BOTH orders!
  run_dual_cqe_case(/*connect_op=*/true, /*primary_first=*/true, -ECONNRESET, -ENOENT, econnreset);
  run_dual_cqe_case(/*connect_op=*/true, /*primary_first=*/false, -ECONNRESET, -ENOENT, econnreset);
  run_dual_cqe_case(/*connect_op=*/false, /*primary_first=*/true, -ECONNRESET, -ENOENT, econnreset);
  run_dual_cqe_case(
    /*connect_op=*/false, /*primary_first=*/false, -ECONNRESET, -ENOENT, econnreset);

  for (bool primary_first : {true, false}) {
    run_dual_cqe_case(false, primary_first, -ECONNRESET, -ENOENT, econnreset, /*reuse=*/true);
  }

  // Case B: Primary CONNECT returns 0 while canceled -> stops immediately (no SEND) and completes
  // with operation_canceled in BOTH orders!
  run_dual_cqe_case(/*connect_op=*/true, /*primary_first=*/true, 0, -ENOENT, ecanceled);
  run_dual_cqe_case(/*connect_op=*/true, /*primary_first=*/false, 0, -ENOENT, ecanceled);
}

// =================================================================================================
// 9. watch_fd eventfd multishot & permanent negative CQE (no re-arm / no spin)
// =================================================================================================

TEST(HttpNetTransportTest, WatchFdEventfdMultishotAndPermanentErrorNoSpin)
{
  unique_fd efd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
  ASSERT_TRUE(efd.valid());
  unique_fd efd2{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
  ASSERT_TRUE(efd2.valid());

  auto svc      = make_plain_services();
  auto opts     = make_transport_opts(1);
  opts.watch_fd = efd.get();
  net::uring_transport tr{opts, services_of(svc)};

  EXPECT_FALSE(tr.take_watch_events());
  EXPECT_FALSE(tr.watch_failed());

  // Re-calling watch_fd() while an active watch is already in_kernel MUST fail with EBUSY
  // WITHOUT clobbering the active watch_fd or marking watch_failed!
  try {
    tr.watch_fd(efd2.get());
    FAIL() << "expected std::system_error(EBUSY)";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code().value(), EBUSY);
  }
  EXPECT_FALSE(tr.watch_failed());
  EXPECT_FALSE(tr.ring_faulted());

  // Signal original eventfd twice and confirm multishot watch still wakes both times!
  for (int i = 0; i < 2; ++i) {
    std::uint64_t val = 1;
    ASSERT_EQ(::write(efd.get(), &val, sizeof(val)), static_cast<ssize_t>(sizeof(val)));
    tr.wait(500'000us);
    (void)tr.poll();
    EXPECT_TRUE(tr.take_watch_events()) << "iteration " << i;
    EXPECT_FALSE(tr.take_watch_events());
    std::uint64_t drained = 0;
    ASSERT_EQ(::read(efd.get(), &drained, sizeof(drained)), static_cast<ssize_t>(sizeof(drained)));
  }

  // Permanent negative CQE (-EBADF) on watch_fd: marks watch_failed() & ring_faulted(),
  // disables re-arming (staged_count == 0), and poll() does not spin!
  tr.dispatch_cqe_for_testing(tr.watch_tag_for_testing(), -EBADF, 0);
  EXPECT_TRUE(tr.watch_failed());
  EXPECT_EQ(tr.watch_error().value(), EBADF);
  EXPECT_TRUE(tr.ring_faulted());
  EXPECT_EQ(tr.staged_count(), 0u);

  EXPECT_TRUE(tr.poll().empty());
  EXPECT_EQ(tr.staged_count(), 0u);

  tr.shutdown();
}

TEST(HttpNetTransportTest, CloseIdleAndCloseWithRstBehavior)
{
  auto svc = make_plain_services();

  // Discriminating test: a raw loopback peer observes recv() == -1 && errno == ECONNRESET when
  // close_with_rst == true, vs recv() == 0 (orderly FIN) when close_with_rst == false!
  for (bool rst : {true, false}) {
    unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
    ASSERT_TRUE(lfd.valid());
    int one = 1;
    (void)::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sin{};
    sin.sin_family      = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    sin.sin_port        = 0;
    ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
    ASSERT_EQ(::listen(lfd.get(), 4), 0);
    socklen_t slen = sizeof(sin);
    ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
    std::uint16_t const port = ntohs(sin.sin_port);

    std::atomic<ssize_t> peer_recv_rc{-99};
    std::atomic<int> peer_recv_errno{0};

    struct peer_guard {
      unique_fd& lfd;
      std::thread th;
      ~peer_guard()
      {
        if (lfd.valid()) { ::shutdown(lfd.get(), SHUT_RDWR); }
        lfd.reset();
        if (th.joinable()) { th.join(); }
      }
    } peer{lfd, {}};

    peer.th = std::thread([fd = lfd.get(), &peer_recv_rc, &peer_recv_errno] {
      // Connection 1: serve request #1, then block on recv() to observe client's FIN vs RST!
      {
        unique_fd cfd{::accept(fd, nullptr, nullptr)};
        if (!cfd.valid()) { return; }
        set_sock_timeouts(cfd.get());
        std::string req;
        char buf[512];
        while (req.find("\r\n\r\n") == std::string::npos) {
          ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
          if (n <= 0) { return; }
          req.append(buf, static_cast<std::size_t>(n));
        }
        std::string const ok =
          "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nOK";
        if (!send_all_raw(cfd.get(), ok)) { return; }
        errno           = 0;
        ssize_t const r = ::recv(cfd.get(), buf, sizeof(buf), 0);
        peer_recv_errno.store(errno, std::memory_order_release);
        peer_recv_rc.store(r, std::memory_order_release);
      }
      // Connection 2: verify fresh connection works cleanly after close_idle().
      {
        unique_fd cfd2{::accept(fd, nullptr, nullptr)};
        if (!cfd2.valid()) { return; }
        set_sock_timeouts(cfd2.get());
        std::string req;
        char buf[512];
        while (req.find("\r\n\r\n") == std::string::npos) {
          ssize_t const n = ::recv(cfd2.get(), buf, sizeof(buf), 0);
          if (n <= 0) { return; }
          req.append(buf, static_cast<std::size_t>(n));
        }
        std::string const ok =
          "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nOK";
        (void)send_all_raw(cfd2.get(), ok);
      }
    });

    auto opts           = make_transport_opts(2);
    opts.close_with_rst = rst;
    net::uring_transport tr{opts, services_of(svc)};
    std::string const url = "http://127.0.0.1:" + std::to_string(port) + "/b/rst";

    net::exchange x1{};
    x1.url    = url;
    x1.target = net::body_target::discard;
    auto r1   = run_single_exchange(tr, 0, std::move(x1));
    ASSERT_TRUE(r1.has_value());
    EXPECT_FALSE(r1->result.ec);
    EXPECT_TRUE(tr.established(0));

    // close_idle() tears down the idle socket (SO_LINGER {1,0} when rst == true).
    tr.close_idle(0);
    EXPECT_FALSE(tr.established(0));
    EXPECT_GE(tr.counters().closed, 1u);

    auto const dl = std::chrono::steady_clock::now() + 2000ms;
    while (peer_recv_rc.load(std::memory_order_acquire) == -99 &&
           std::chrono::steady_clock::now() < dl) {
      std::this_thread::sleep_for(2ms);
    }
    if (rst) {
      EXPECT_EQ(peer_recv_rc.load(std::memory_order_acquire), -1);
      EXPECT_EQ(peer_recv_errno.load(std::memory_order_acquire), ECONNRESET);
    } else {
      EXPECT_EQ(peer_recv_rc.load(std::memory_order_acquire), 0);
    }

    // Next exchange opens a fresh connection cleanly.
    net::exchange x2{};
    x2.url    = url;
    x2.target = net::body_target::discard;
    auto r2   = run_single_exchange(tr, 0, std::move(x2));
    ASSERT_TRUE(r2.has_value());
    EXPECT_FALSE(r2->result.ec);
    EXPECT_FALSE(r2->result.reused);

    tr.shutdown();
  }
}

// =================================================================================================
// 10. Direct unit tests: interpret_ktls_recv, tls_support::finish, tls_stream (short-send /
//     KeyUpdate flush / drain_idle_socket), effective_mtu & mtu_probe
// =================================================================================================

TEST(HttpNetTransportTest, InterpretKtlsRecvCmsgClassification)
{
  auto build_msg = [](net::ktls_cmsg_buffer& cbuf, std::uint8_t record_type) -> msghdr {
    msghdr msg{};
    msg.msg_control    = cbuf.bytes;
    msg.msg_controllen = sizeof(cbuf.bytes);
    cmsghdr* c         = CMSG_FIRSTHDR(&msg);
    c->cmsg_level      = SOL_TLS;
    c->cmsg_type       = TLS_GET_RECORD_TYPE;
    c->cmsg_len        = CMSG_LEN(sizeof(unsigned char));
    *CMSG_DATA(c)      = record_type;
    return msg;
  };

  // Application data (23) -> rx_kind::data.
  {
    net::ktls_cmsg_buffer cbuf{};
    msghdr msg     = build_msg(cbuf, tls::ktls::record_data);
    auto const out = net::interpret_ktls_recv(128, msg);
    EXPECT_EQ(out.kind, net::rx_kind::data);
    EXPECT_EQ(out.bytes, 128u);
    EXPECT_EQ(out.type, tls::ktls::record_data);
  }
  // Handshake (22) & Alert (21) -> rx_kind::control.
  for (std::uint8_t const ct : {std::uint8_t{22}, std::uint8_t{21}}) {
    net::ktls_cmsg_buffer cbuf{};
    msghdr msg     = build_msg(cbuf, ct);
    auto const out = net::interpret_ktls_recv(32, msg);
    EXPECT_EQ(out.kind, net::rx_kind::control);
    EXPECT_EQ(out.bytes, 32u);
    EXPECT_EQ(out.type, ct);
  }
  // MSG_CTRUNC -> rx_kind::error with EPROTO.
  {
    net::ktls_cmsg_buffer cbuf{};
    msghdr msg     = build_msg(cbuf, tls::ktls::record_data);
    msg.msg_flags  = MSG_CTRUNC;
    auto const out = net::interpret_ktls_recv(16, msg);
    EXPECT_EQ(out.kind, net::rx_kind::error);
    EXPECT_EQ(out.err, EPROTO);
  }
  // No cmsg -> data for res > 0, eof for res == 0.
  {
    msghdr msg{};
    auto const d = net::interpret_ktls_recv(64, msg);
    EXPECT_EQ(d.kind, net::rx_kind::data);
    EXPECT_EQ(d.type, 0u);
    auto const e = net::interpret_ktls_recv(0, msg);
    EXPECT_EQ(e.kind, net::rx_kind::eof);
    EXPECT_EQ(e.bytes, 0u);
  }
  // Negative CQE: -EAGAIN/-EINTR -> again; -ECONNRESET -> error(ECONNRESET).
  {
    msghdr msg{};
    EXPECT_EQ(net::interpret_ktls_recv(-EAGAIN, msg).kind, net::rx_kind::again);
    EXPECT_EQ(net::interpret_ktls_recv(-EINTR, msg).kind, net::rx_kind::again);
    auto const err = net::interpret_ktls_recv(-ECONNRESET, msg);
    EXPECT_EQ(err.kind, net::rx_kind::error);
    EXPECT_EQ(err.err, ECONNRESET);
  }
}

namespace fake_tls_unit {

struct fake_sealer : tls::record_sealer {
  int seal_calls{0};
  int ku_requests{0};
  std::size_t ciphertext_per_record{20};
  std::size_t ku_ciphertext_bytes{20};
  bool ku_pending{false};
  bool ku_would_block_once{false};

  tls::seal_result seal(std::span<iovec const> in,
                        std::size_t in_skip,
                        std::span<std::byte> out,
                        unsigned) noexcept override
  {
    ++seal_calls;
    tls::seal_result r{};
    if (ku_would_block_once) {
      ku_would_block_once = false;
      r.error             = std::make_error_code(std::errc::operation_would_block);
      return r;
    }
    if (ku_pending) {
      ku_pending = false;
      if (out.size() < ku_ciphertext_bytes) {
        r.output_full = true;
        return r;
      }
      std::memset(out.data(), 0xAA, ku_ciphertext_bytes);
      r.ciphertext = ku_ciphertext_bytes;
      return r;
    }
    std::size_t total = 0;
    for (auto const& iv : in) {
      total += iv.iov_len;
    }
    std::size_t const rem = total > in_skip ? total - in_skip : 0;
    if (rem == 0) { return r; }
    if (out.size() < ciphertext_per_record) {
      r.output_full = true;
      return r;
    }
    std::memset(out.data(), 0xBB, ciphertext_per_record);
    r.plaintext  = rem;
    r.ciphertext = ciphertext_per_record;
    return r;
  }

  std::size_t record_overhead() const noexcept override { return 32; }

  std::error_code request_key_update_reply() noexcept override
  {
    ++ku_requests;
    ku_pending = true;
    return {};
  }
};

struct fake_opener : tls::record_opener {
  bool emit_key_update_once{false};

  tls::open_result open(tls::ciphertext_view in,
                        std::span<iovec const>,
                        std::size_t,
                        bool) noexcept override
  {
    tls::open_result r{};
    if (emit_key_update_once) {
      emit_key_update_once = false;
      r.consumed           = in.size();
      r.stop               = tls::open_stop::key_update;
      return r;
    }
    r.stop = tls::open_stop::starved;
    return r;
  }

  bool progress_possible(tls::ciphertext_view) const noexcept override
  {
    return emit_key_update_once;
  }
  std::size_t pending() const noexcept override { return 0; }
  std::error_code error() const noexcept override { return {}; }
};

struct fake_session : tls::session {
  tls::session_info sess_info{};
  bool detached{false};
  int export_calls{0};
  fake_opener* op_ptr{nullptr};
  fake_sealer* sl_ptr{nullptr};

  tls::handshake_status handshake(std::error_code&) noexcept override
  {
    return tls::handshake_status::done;
  }
  tls::session_info info() const noexcept override { return sess_info; }
  std::error_code export_keys(tls::direction, tls::traffic_keys& out) noexcept override
  {
    ++export_calls;
    out.version      = sess_info.version;
    out.cipher       = sess_info.cipher;
    out.cipher_suite = sess_info.cipher_suite;
    out.key_len      = 16;
    out.iv_len       = 12;
    out.secret_len   = 32;
    return {};
  }
  std::error_code detach_from_socket() noexcept override
  {
    detached = true;
    return {};
  }
  tls::record_opener* opener() noexcept override { return op_ptr; }
  tls::record_sealer* sealer() noexcept override { return sl_ptr; }
  std::size_t describe_error(std::span<char>) const noexcept override { return 0; }
};

struct dummy_kdf : tls::kdf {
  std::error_code hkdf_expand_label(std::size_t,
                                    std::span<std::uint8_t const>,
                                    std::string_view,
                                    std::span<std::uint8_t const>,
                                    std::span<std::uint8_t>) const noexcept override
  {
    return {};
  }
  std::error_code tls12_prf(std::size_t,
                            std::span<std::uint8_t const>,
                            std::string_view,
                            std::span<std::uint8_t const>,
                            std::span<std::uint8_t const>,
                            std::span<std::uint8_t>) const noexcept override
  {
    return {};
  }
};

struct fake_provider : tls::provider {
  tls::config cfg{};
  dummy_kdf k{};

  std::unique_ptr<tls::session> new_session(int,
                                            tls::server_identity const&,
                                            std::error_code&) const noexcept override
  {
    return nullptr;
  }
  std::unique_ptr<tls::aead> new_aead(tls::aead_cipher) const noexcept override { return nullptr; }
  tls::kdf const& kdf() const noexcept override { return k; }
  tls::config const& policy() const noexcept override { return cfg; }
  tls::protocol_version max_version() const noexcept override
  {
    return tls::protocol_version::tls1_3;
  }
  std::string_view name() const noexcept override { return "fake"; }
  std::string_view trust_source() const noexcept override { return "none"; }
};

std::atomic<int> ktls_hook_calls{0};
tls::ktls::install_result ktls_hook_result{};
tls::ktls::install_result ktls_install_stub(int,
                                            tls::traffic_keys const&,
                                            tls::traffic_keys const&,
                                            bool) noexcept
{
  ktls_hook_calls.fetch_add(1, std::memory_order_relaxed);
  return ktls_hook_result;
}

}  // namespace fake_tls_unit

TEST(HttpNetTransportTest, TlsSupportFinishPolicyMatrix)
{
  struct hook_guard {
    ~hook_guard() { net::tls_support::set_ktls_install_for_testing(nullptr); }
  } guard;
  net::tls_support::set_ktls_install_for_testing(&fake_tls_unit::ktls_install_stub);

  auto init_base_session = [](fake_tls_unit::fake_session& s,
                              fake_tls_unit::fake_opener& op,
                              fake_tls_unit::fake_sealer& sl) {
    s.sess_info.version      = tls::protocol_version::tls1_3;
    s.sess_info.cipher       = tls::aead_cipher::aes_128_gcm;
    s.sess_info.cipher_suite = 0x1301;
    s.op_ptr                 = &op;
    s.sl_ptr                 = &sl;
  };

  net::stream_options const sopts{.waitall = false, .rx_record_layer = false};

  // 1) prefer + rx&&tx installed -> tls_path::ktls, stream == nullptr, !detached.
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    fake_tls_unit::fake_session s{};
    init_base_session(s, op, sl);
    fake_tls_unit::fake_provider p{};
    p.cfg.ktls                     = tls::ktls_mode::prefer;
    fake_tls_unit::ktls_hook_calls = 0;
    fake_tls_unit::ktls_hook_result =
      tls::ktls::install_result{.rx = true, .tx = true, .no_pad = false, .error = {}};

    auto res = net::tls_support::finish(0, s, p, sopts, "h", 443);
    EXPECT_EQ(res.path, net::tls_path::ktls);
    EXPECT_EQ(res.stream, nullptr);
    EXPECT_FALSE(s.detached);
    EXPECT_TRUE(res.ktls_rx);
    EXPECT_TRUE(res.ktls_tx);
    EXPECT_EQ(fake_tls_unit::ktls_hook_calls.load(), 1);
    net::tls_support::release_rekey(res.rekey);
  }

  // 2) prefer + refused -> user_space, fallback == true, stream != nullptr, detached == true.
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    fake_tls_unit::fake_session s{};
    init_base_session(s, op, sl);
    fake_tls_unit::fake_provider p{};
    p.cfg.ktls                      = tls::ktls_mode::prefer;
    fake_tls_unit::ktls_hook_calls  = 0;
    fake_tls_unit::ktls_hook_result = tls::ktls::install_result{
      .rx    = false,
      .tx    = false,
      .error = std::make_error_code(std::errc::protocol_not_supported),
    };

    auto res = net::tls_support::finish(0, s, p, sopts, "h", 443);
    EXPECT_EQ(res.path, net::tls_path::user_space);
    EXPECT_TRUE(res.fallback);
    EXPECT_NE(res.stream, nullptr);
    EXPECT_TRUE(s.detached);
    net::tls_stream::destroy(res.stream);
  }

  // 3) require + refused -> fail / ktls_unavailable.
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    fake_tls_unit::fake_session s{};
    init_base_session(s, op, sl);
    fake_tls_unit::fake_provider p{};
    p.cfg.ktls                      = tls::ktls_mode::require;
    fake_tls_unit::ktls_hook_result = tls::ktls::install_result{
      .rx    = false,
      .tx    = false,
      .error = std::make_error_code(std::errc::protocol_not_supported),
    };

    auto res = net::tls_support::finish(0, s, p, sopts, "h", 443);
    EXPECT_EQ(res.path, net::tls_path::fail);
    EXPECT_EQ(res.ec, http::make_error_code(http::errc::ktls_unavailable));
    EXPECT_EQ(res.stream, nullptr);
  }

  // 4) Asymmetric (tx only, rx false) -> fail / ktls_unavailable even under prefer!
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    fake_tls_unit::fake_session s{};
    init_base_session(s, op, sl);
    fake_tls_unit::fake_provider p{};
    p.cfg.ktls                      = tls::ktls_mode::prefer;
    fake_tls_unit::ktls_hook_result = tls::ktls::install_result{
      .rx    = false,
      .tx    = true,
      .error = std::make_error_code(std::errc::protocol_not_supported),
    };

    auto res = net::tls_support::finish(0, s, p, sopts, "h", 443);
    EXPECT_EQ(res.path, net::tls_path::fail);
    EXPECT_EQ(res.ec, http::make_error_code(http::errc::ktls_unavailable));
    EXPECT_EQ(res.stream, nullptr);
  }

  // 5) disable -> user_space, !fallback, 0 ktls install calls.
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    fake_tls_unit::fake_session s{};
    init_base_session(s, op, sl);
    fake_tls_unit::fake_provider p{};
    p.cfg.ktls                     = tls::ktls_mode::disable;
    fake_tls_unit::ktls_hook_calls = 0;

    auto res = net::tls_support::finish(0, s, p, sopts, "h", 443);
    EXPECT_EQ(res.path, net::tls_path::user_space);
    EXPECT_FALSE(res.fallback);
    EXPECT_EQ(fake_tls_unit::ktls_hook_calls.load(), 0);
    EXPECT_NE(res.stream, nullptr);
    net::tls_stream::destroy(res.stream);
  }

  // 6) buffered_bytes > 0 under prefer -> skips kTLS & export_keys completely (user_space, 0
  // calls).
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    fake_tls_unit::fake_session s{};
    init_base_session(s, op, sl);
    s.sess_info.buffered_bytes = 64;
    fake_tls_unit::fake_provider p{};
    p.cfg.ktls                     = tls::ktls_mode::prefer;
    fake_tls_unit::ktls_hook_calls = 0;

    auto res = net::tls_support::finish(0, s, p, sopts, "h", 443);
    EXPECT_EQ(res.path, net::tls_path::user_space);
    EXPECT_EQ(fake_tls_unit::ktls_hook_calls.load(), 0);
    EXPECT_EQ(s.export_calls, 0);
    EXPECT_NE(res.stream, nullptr);
    net::tls_stream::destroy(res.stream);
  }
}

TEST(HttpNetTransportTest, TlsStreamDrainIdleSocketHalfRecordAndEof)
{
  int sv[2]{-1, -1};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sv), 0);
  unique_fd client_fd{sv[0]};
  unique_fd peer_fd{sv[1]};

  fake_tls_unit::fake_opener op{};
  fake_tls_unit::fake_sealer sl{};
  fake_tls_unit::fake_session sess{};
  sess.op_ptr = &op;
  sess.sl_ptr = &sl;

  std::error_code ec;
  auto* stream =
    net::tls_stream::create(client_fd.get(), sess, nullptr, {.rx_record_layer = false}, ec);
  ASSERT_NE(stream, nullptr);
  ASSERT_FALSE(ec);
  struct stream_guard {
    net::tls_stream* s;
    ~stream_guard() { net::tls_stream::destroy(s); }
  } sg{stream};

  // Peer writes a half TLS record (10 bytes): drain_idle_socket() buffers it and returns true!
  std::array<char, 10> const half{'\x17', '\x03', '\x03', '\x00', '\x20', 'a', 'b', 'c', 'd', 'e'};
  ASSERT_EQ(::send(peer_fd.get(), half.data(), half.size(), MSG_NOSIGNAL), 10);
  EXPECT_TRUE(stream->drain_idle_socket());
  EXPECT_EQ(stream->buffered_ciphertext(), 10u);
  EXPECT_FALSE(stream->peer_closed());

  // Peer closes the connection: next drain_idle_socket() observes EOF and returns false!
  peer_fd.reset();
  EXPECT_FALSE(stream->drain_idle_socket());
  EXPECT_TRUE(stream->peer_closed());
}

TEST(HttpNetTransportTest, TlsStreamShortSendEagainAndKeyUpdateFlushRecovery)
{
  // Regression test:
  // (a) 1-byte plaintext sealed into 20 bytes ciphertext, sent 1 byte at a time across 20 short
  //     on_send(1) completions + on_send(-EAGAIN): MUST NOT re-seal, MUST NOT fail with -EPIPE,
  //     and MUST report 1 plaintext byte sent on the 20th completion!
  // (b) KeyUpdate reply flush (`rx_op::flush`): handles on_recv(-EAGAIN) and 1-byte short flush
  //     on_recv(1) cleanly without losing _flush_pending, reports clean_for_reuse() == false while
  //     ciphertext remains queued, and cleanly fails with EPIPE on on_recv(0)!
  int sv[2]{-1, -1};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sv), 0);
  unique_fd client_fd{sv[0]};
  unique_fd peer_fd{sv[1]};

  // Part (a): 1-byte plaintext -> 20-byte ciphertext, 20 x 1-byte short sends + EAGAIN.
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    sl.ciphertext_per_record = 20;
    fake_tls_unit::fake_session sess{};
    sess.op_ptr = &op;
    sess.sl_ptr = &sl;

    std::error_code ec;
    auto* stream =
      net::tls_stream::create(client_fd.get(), sess, nullptr, {.rx_record_layer = false}, ec);
    ASSERT_NE(stream, nullptr);
    struct stream_guard {
      net::tls_stream* s;
      ~stream_guard() { net::tls_stream::destroy(s); }
    } sg{stream};

    char one_byte = 'Z';
    iovec tx_iov{&one_byte, 1};
    io_uring_sqe sqe{};

    // First prep_send seals 1B plaintext -> 20B ciphertext.
    stream->prep_send(&sqe, {&tx_iov, 1});
    EXPECT_EQ(sl.seal_calls, 1);
    EXPECT_EQ(stream->queued_ciphertext(), 20u);

    // Transient -EAGAIN on send retries cleanly without advancing or breaking stream.
    EXPECT_EQ(stream->on_send(-EAGAIN), -EAGAIN);
    EXPECT_EQ(stream->queued_ciphertext(), 20u);

    // 19 x 1-byte short sends MUST each return -EAGAIN without re-sealing!
    for (int i = 0; i < 19; ++i) {
      stream->prep_send(&sqe, {&tx_iov, 1});
      EXPECT_EQ(sl.seal_calls, 1) << "unexpected re-seal at step " << i;
      EXPECT_EQ(stream->on_send(1), -EAGAIN) << "step " << i;
      EXPECT_EQ(stream->queued_ciphertext(), static_cast<std::size_t>(19 - i));
    }

    // 20th 1-byte send completes the sealed record and reports 1 plaintext byte sent!
    stream->prep_send(&sqe, {&tx_iov, 1});
    EXPECT_EQ(sl.seal_calls, 1);
    EXPECT_EQ(stream->on_send(1), 1);
    EXPECT_EQ(stream->queued_ciphertext(), 0u);
    EXPECT_EQ(stream->counters().plaintext_tx, 1u);
    EXPECT_EQ(stream->counters().short_sends, 19u);
    EXPECT_TRUE(stream->clean_for_reuse());
  }

  // Part (b): KeyUpdate flush handles -EAGAIN and 1-byte short SEND without dropping
  // _flush_pending,
  //           and returns EPIPE on 0-byte SEND!
  {
    fake_tls_unit::fake_opener op{};
    fake_tls_unit::fake_sealer sl{};
    sl.ku_ciphertext_bytes = 20;
    fake_tls_unit::fake_session sess{};
    sess.op_ptr = &op;
    sess.sl_ptr = &sl;

    std::error_code ec;
    auto* stream =
      net::tls_stream::create(client_fd.get(), sess, nullptr, {.rx_record_layer = false}, ec);
    ASSERT_NE(stream, nullptr);
    struct stream_guard {
      net::tls_stream* s;
      ~stream_guard() { net::tls_stream::destroy(s); }
    } sg{stream};

    // Trigger KeyUpdate via decrypt (NOP recv path).
    op.emit_key_update_once = true;
    char rx_buf[16]{};
    iovec rx_iov{rx_buf, sizeof(rx_buf)};
    io_uring_sqe sqe{};

    stream->prep_recv(&sqe, {&rx_iov, 1});
    auto r1 = stream->on_recv(0, 0, {&rx_iov, 1});
    EXPECT_EQ(r1.kind, net::rx_kind::again);
    EXPECT_EQ(sl.ku_requests, 1);
    EXPECT_FALSE(stream->clean_for_reuse());
    EXPECT_FALSE(stream->drain_for_reuse());

    // prep_recv seals 20B KeyUpdate reply and stages SEND -> on_recv(-EAGAIN) keeps flush pending!
    stream->prep_recv(&sqe, {&rx_iov, 1});
    EXPECT_EQ(sqe.opcode, IORING_OP_SEND);
    EXPECT_EQ(sqe.len, 20u);
    EXPECT_EQ(stream->queued_ciphertext(), 20u);
    auto r_again = stream->on_recv(-EAGAIN, 0, {&rx_iov, 1});
    EXPECT_EQ(r_again.kind, net::rx_kind::again);
    EXPECT_EQ(stream->queued_ciphertext(), 20u);
    EXPECT_FALSE(stream->clean_for_reuse());

    // Short 1-byte flush send -> still 19B queued, NOT clean for reuse!
    stream->prep_recv(&sqe, {&rx_iov, 1});
    EXPECT_EQ(sqe.opcode, IORING_OP_SEND);
    EXPECT_EQ(sqe.len, 20u);
    auto r_short = stream->on_recv(1, 0, {&rx_iov, 1});
    EXPECT_EQ(r_short.kind, net::rx_kind::again);
    EXPECT_EQ(stream->queued_ciphertext(), 19u);
    EXPECT_FALSE(stream->clean_for_reuse());
    EXPECT_FALSE(stream->drain_for_reuse());

    // Final 19-byte flush completes cleanly -> _tx empty, clean_for_reuse() == true!
    stream->prep_recv(&sqe, {&rx_iov, 1});
    EXPECT_EQ(sqe.opcode, IORING_OP_SEND);
    EXPECT_EQ(sqe.len, 19u);
    auto r_done = stream->on_recv(19, 0, {&rx_iov, 1});
    EXPECT_EQ(r_done.kind, net::rx_kind::again);
    EXPECT_EQ(stream->queued_ciphertext(), 0u);
    EXPECT_TRUE(stream->clean_for_reuse());

    // Verify seal_control() returning recoverable operation_would_block (fragmented post-handshake
    // RX) clears _flush_pending and stages a normal RECV without marking the stream broken.
    op.emit_key_update_once = true;
    sl.ku_would_block_once  = true;
    stream->prep_recv(&sqe, {&rx_iov, 1});
    EXPECT_EQ(stream->on_recv(0, 0, {&rx_iov, 1}).kind, net::rx_kind::again);
    stream->prep_recv(&sqe, {&rx_iov, 1});
    EXPECT_EQ(sqe.opcode, IORING_OP_RECV);
    EXPECT_EQ(stream->queued_ciphertext(), 0u);
    EXPECT_TRUE(stream->clean_for_reuse());
    EXPECT_EQ(stream->on_recv(-EAGAIN, 0, {&rx_iov, 1}).kind, net::rx_kind::again);

    // Now trigger another KeyUpdate and verify on_recv(0) during flush returns EPIPE!
    op.emit_key_update_once = true;
    stream->prep_recv(&sqe, {&rx_iov, 1});
    (void)stream->on_recv(0, 0, {&rx_iov, 1});
    stream->prep_recv(&sqe, {&rx_iov, 1});
    EXPECT_EQ(sqe.opcode, IORING_OP_SEND);
    auto r_zero = stream->on_recv(0, 0, {&rx_iov, 1});
    EXPECT_EQ(r_zero.kind, net::rx_kind::error);
    EXPECT_EQ(r_zero.err, EPIPE);
    EXPECT_FALSE(stream->clean_for_reuse());
  }
}

TEST(HttpNetTransportTest, EffectiveMtuArithmeticAndRealSocketProbe)
{
  // Arithmetic checks for effective_mtu().
  EXPECT_EQ(net::effective_mtu({.ok = false, .mss = 1460}), 0u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = 0}), 0u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = -1}), 0u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = 1460, .timestamps = false, .ipv6 = false}),
            1500u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = 1448, .timestamps = true, .ipv6 = false}),
            1500u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = 1440, .timestamps = false, .ipv6 = true}),
            1500u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = 1428, .timestamps = true, .ipv6 = true}), 1500u);
  EXPECT_EQ(net::effective_mtu({.ok = true, .mss = 8948, .timestamps = true, .ipv6 = false}),
            9000u);

  // Real socket probe: invalid fd fails cleanly; connected IPv4 loopback socket succeeds with
  // positive MSS and MTU >= 1500!
  EXPECT_FALSE(net::mtu_probe(-1).ok);

  auto const object = make_pattern(64);
  kt::loopback_range_server srv{object};
  unique_fd cfd{::socket(AF_INET, SOCK_STREAM, 0)};
  ASSERT_TRUE(cfd.valid());
  sockaddr_in sin{};
  sin.sin_family      = AF_INET;
  sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sin.sin_port        = htons(srv.port());
  ASSERT_EQ(::connect(cfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);

  auto const sample = net::mtu_probe(cfd.get());
  EXPECT_TRUE(sample.ok);
  EXPECT_GT(sample.mss, 0);
  EXPECT_FALSE(sample.ipv6);
  EXPECT_GE(net::effective_mtu(sample), 1500u);
}

TEST(HttpNetTransportTest, Round2GuardrailsMaxRecvIovecsConnectTimeoutZeroWatchFdEagain)
{
  auto svc = make_plain_services();

  // max_recv_iovecs == 0 must throw std::invalid_argument.
  {
    auto bad_opts            = make_transport_opts(1);
    bad_opts.max_recv_iovecs = 0;
    EXPECT_THROW((void)net::uring_transport(bad_opts, services_of(svc)), std::invalid_argument);
  }

  // connect_timeout == 0 disables the connect deadline (does not arm an already-expired
  // deadline), so a normal loopback GET completes cleanly.
  {
    auto const object = make_pattern(1024);
    kt::loopback_range_server srv{object};
    auto opts            = make_transport_opts(1);
    opts.connect_timeout = 0ms;
    net::uring_transport tr{opts, services_of(svc)};

    net::exchange x{};
    x.url          = "http://127.0.0.1:" + std::to_string(srv.port()) + "/b/no-conn-timeout";
    x.target       = net::body_target::buffer;
    x.buffer_limit = 4096;
    auto res       = run_single_exchange(tr, 0, std::move(x));
    ASSERT_TRUE(res.has_value());
    EXPECT_FALSE(res->result.ec) << res->result.ec.message();
    EXPECT_EQ(res->result.meta.status, 200u);
    EXPECT_EQ(res->result.body.size(), object.size());
    tr.shutdown();
  }

  // Transient -EAGAIN during watch_fd() throws EAGAIN and revokes the staged watch
  // SQE (never silently succeeds), and wait() with staged SQEs left after -EAGAIN returns without
  // silently submitting them!
  {
    unique_fd efd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
    ASSERT_TRUE(efd.valid());
    auto opts = make_transport_opts(1);
    net::uring_transport tr{opts, services_of(svc)};

    auto always_eagain = [](io_uring*, std::size_t, bool) noexcept -> int { return -EAGAIN; };
    tr.set_submit_hook_for_testing(always_eagain);
    try {
      tr.watch_fd(efd.get());
      FAIL() << "expected std::system_error(EAGAIN)";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code().value(), EAGAIN);
    }
    EXPECT_EQ(tr.staged_count(), 0u);
    EXPECT_FALSE(tr.ring_faulted());

    // Now verify wait() returns promptly when flush() leaves a staged SQE after -EAGAIN.
    auto const object = make_pattern(64);
    kt::loopback_range_server srv{object};
    net::exchange x{};
    x.url    = "http://127.0.0.1:" + std::to_string(srv.port()) + "/b/wait-eagain";
    x.target = net::body_target::discard;
    tr.submit(0, std::move(x));
    ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::staged);
    auto const t0 = std::chrono::steady_clock::now();
    tr.wait(200'000us);
    auto const dt = std::chrono::steady_clock::now() - t0;
    EXPECT_LT(dt, 100ms);
    EXPECT_EQ(tr.primary_sqe_state(0), net::sqe_state::staged);

    // Clear hook and abort/shutdown cleanly.
    tr.set_submit_hook_for_testing(nullptr);
    tr.abort(0);
    EXPECT_EQ(tr.primary_sqe_state(0), net::sqe_state::none);
    auto& done = tr.poll();
    ASSERT_EQ(done.size(), 1u);
    EXPECT_EQ(done[0].result.ec, std::make_error_code(std::errc::operation_canceled));
    tr.shutdown();
  }
}

TEST(HttpNetTransportTest, DuplicateEtagStaleCauseAndEarlyHeadReject)
{
  auto svc = make_plain_services();

  // 1. capture_full_etag: identical >1024B duplicate ETag succeeds; conflicting >1024B fails with
  //    http_bad_message and leaves full_etag empty.
  {
    std::string const huge_a = "\"" + std::string(1300, 'a') + "\"";
    std::string const huge_b = "\"" + std::string(1300, 'b') + "\"";
    for (bool const identical : {true, false}) {
      unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
      ASSERT_TRUE(lfd.valid());
      int one = 1;
      ASSERT_EQ(::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)), 0);
      sockaddr_in sin{};
      sin.sin_family      = AF_INET;
      sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
      ASSERT_EQ(::listen(lfd.get(), 4), 0);
      socklen_t slen = sizeof(sin);
      ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
      std::uint16_t const port = ntohs(sin.sin_port);

      set_sock_timeouts(lfd.get());
      std::thread srv([fd = lfd.get(), identical, huge_a, huge_b] {
        unique_fd cfd{::accept(fd, nullptr, nullptr)};
        if (!cfd.valid()) { return; }
        set_sock_timeouts(cfd.get());
        std::string req;
        char buf[512];
        while (req.find("\r\n\r\n") == std::string::npos) {
          ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
          if (n <= 0) { return; }
          req.append(buf, static_cast<std::size_t>(n));
        }
        std::string const resp = "HTTP/1.1 200 OK\r\nETag: " + huge_a +
                                 "\r\nETag: " + (identical ? huge_a : huge_b) +
                                 "\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
        (void)send_all_raw(cfd.get(), resp);
      });

      net::uring_transport tr{make_transport_opts(1), services_of(svc)};
      net::exchange x{};
      x.method            = http::method::head;
      x.url               = "http://127.0.0.1:" + std::to_string(port) + "/dup-etag";
      x.target            = net::body_target::discard;
      x.capture_full_etag = true;
      auto res            = run_single_exchange(tr, 0, std::move(x));
      tr.shutdown();
      srv.join();
      ASSERT_TRUE(res.has_value());
      if (identical) {
        EXPECT_FALSE(res->result.ec) << res->result.ec.message();
        EXPECT_EQ(res->result.full_etag, huge_a);
      } else {
        EXPECT_EQ(res->result.ec, http::make_error_code(http::errc::http_bad_message));
        EXPECT_TRUE(res->result.full_etag.empty());
      }
    }
  }

  // 2. stale_cause preserves raw ECONNRESET vs errc::io_error on reused pre-first-byte failure.
  {
    auto const object = make_pattern(128);
    kt::loopback_range_server srv{object};
    net::uring_transport tr{make_transport_opts(1), services_of(svc)};
    std::string const url = "http://127.0.0.1:" + std::to_string(srv.port()) + "/stale-cause";

    for (int const synthetic_res : {-ECONNRESET, 0}) {
      net::exchange warm{};
      warm.url    = url;
      warm.target = net::body_target::discard;
      auto rw     = run_single_exchange(tr, 0, std::move(warm));
      ASSERT_TRUE(rw.has_value());
      ASSERT_FALSE(rw->result.ec);
      ASSERT_TRUE(tr.established(0));

      tr.set_submit_hook_for_testing([](io_uring* ring, std::size_t, bool) noexcept -> int {
        unsigned const n  = ring->sq.sqe_tail - ring->sq.sqe_head;
        ring->sq.sqe_tail = ring->sq.sqe_head;
        return static_cast<int>(n);
      });
      net::exchange x{};
      x.url    = url;
      x.target = net::body_target::discard;
      tr.submit(0, std::move(x));
      tr.flush();
      ASSERT_EQ(tr.primary_sqe_state(0), net::sqe_state::in_kernel);
      auto const tags = tr.slot_tags_for_testing(0);
      tr.dispatch_cqe_for_testing(tags.primary, synthetic_res, 0);
      tr.set_submit_hook_for_testing(nullptr);

      auto& done = tr.poll();
      ASSERT_EQ(done.size(), 1u);
      EXPECT_EQ(done[0].result.ec, http::make_error_code(http::errc::stale_connection));
      if (synthetic_res == -ECONNRESET) {
        EXPECT_EQ(done[0].result.stale_cause, std::error_code(ECONNRESET, std::system_category()));
      } else {
        EXPECT_EQ(done[0].result.stale_cause, http::make_error_code(http::errc::io_error));
      }
      tr.poll();
    }
    tr.shutdown();
  }

  // 3. head_rejects_body(): 206 with mismatched ETag and stalled body fails immediately with
  //    zero bytes written into caller sink and closes the connection.
  for (bool const empty_body : {false, true}) {
    unique_fd lfd{::socket(AF_INET, SOCK_STREAM, 0)};
    ASSERT_TRUE(lfd.valid());
    int one = 1;
    ASSERT_EQ(::setsockopt(lfd.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)), 0);
    sockaddr_in sin{};
    sin.sin_family      = AF_INET;
    sin.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::bind(lfd.get(), reinterpret_cast<sockaddr*>(&sin), sizeof(sin)), 0);
    ASSERT_EQ(::listen(lfd.get(), 4), 0);
    socklen_t slen = sizeof(sin);
    ASSERT_EQ(::getsockname(lfd.get(), reinterpret_cast<sockaddr*>(&sin), &slen), 0);
    std::uint16_t const port = ntohs(sin.sin_port);

    std::atomic<bool> release_srv{false};
    set_sock_timeouts(lfd.get());
    std::thread srv([fd = lfd.get(), &release_srv, empty_body] {
      unique_fd cfd{::accept(fd, nullptr, nullptr)};
      if (!cfd.valid()) { return; }
      set_sock_timeouts(cfd.get());
      std::string req;
      char buf[512];
      while (req.find("\r\n\r\n") == std::string::npos) {
        ssize_t const n = ::recv(cfd.get(), buf, sizeof(buf), 0);
        if (n <= 0) { return; }
        req.append(buf, static_cast<std::size_t>(n));
      }
      std::string const resp =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes 0-7/16\r\n"
        "Content-Length: " +
        std::string{empty_body ? "0" : "8"} + "\r\nETag: \"v2\"\r\nConnection: keep-alive\r\n\r\n" +
        (empty_body ? "" : "ZZ");
      (void)send_all_raw(cfd.get(), resp);
      auto const dl = std::chrono::steady_clock::now() + 3000ms;
      while (!release_srv.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < dl) {
        std::this_thread::sleep_for(5ms);
      }
    });

    net::uring_transport tr{make_transport_opts(1), services_of(svc)};
    std::array<char, 8> sink_buf{};
    sink_buf.fill('\xA5');
    iovec sink_iov{sink_buf.data(), sink_buf.size()};
    net::exchange x{};
    x.url                 = "http://127.0.0.1:" + std::to_string(port) + "/early-reject";
    x.range               = std::pair<std::uint64_t, std::uint64_t>{0U, 7U};
    x.expected_total_size = 16U;
    x.expected_etag       = "\"v1\"";
    x.require_length      = true;
    x.target              = net::body_target::sink;
    x.sink                = std::span<iovec const>{&sink_iov, 1U};
    x.accept_status       = 206U;

    auto res = run_single_exchange(tr, 0, std::move(x), 1500ms);
    EXPECT_FALSE(tr.established(0));
    release_srv.store(true, std::memory_order_release);
    tr.shutdown();
    srv.join();

    ASSERT_TRUE(res.has_value())
      << "expected immediate head-phase completion without waiting on body";
    EXPECT_FALSE(res->result.ec);
    EXPECT_EQ(res->result.meta.status, 206u);
    EXPECT_EQ(res->result.meta.etag_match, http::etag_match_state::mismatched);
    EXPECT_FALSE(res->result.body_complete);
    EXPECT_EQ(res->result.body_bytes, 0u);
    for (char const ch : sink_buf) {
      EXPECT_EQ(ch, '\xA5') << "caller sink buffer must remain untouched on head-phase rejection";
    }
  }
}

}  // namespace
