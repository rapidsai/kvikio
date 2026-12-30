/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_http_host_read.cpp
 * @brief Loopback integration and unit tests for Task 6a: remote HTTP/HTTPS/S3 host reads,
 * dual-channel `IoContext`, canonical object identity, scatter-gather cross-segment
 * `on_chunk_ready` callback aggregation, fan-out (> 2 reactors), retries, ETag/412/Content-Range
 * validation, cancellation, and clean shutdown drain.
 */

#include <liburing.h>
#include <poll.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <stdexec/execution.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>

#include "../utils/io_test_utils.hpp"
#include "experimental/http/errc.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/http_reactor.hpp"
#include "experimental/http/http_transport.hpp"
#include "experimental/http/net/uring_transport.hpp"
#include "experimental/io_context_impl.hpp"
#include "loopback_range_server.hpp"
#include "tls_test_pki.hpp"

namespace {

namespace kx   = kvikio::experimental;
namespace kd   = kvikio::experimental::detail;
namespace http = kvikio::experimental::detail::http;
namespace kt   = kvikio::test;
using namespace std::chrono_literals;

[[nodiscard]] std::vector<std::uint8_t> make_pattern(std::size_t size, std::uint8_t seed = 0x37U)
{
  std::vector<std::uint8_t> data(size);
  for (std::size_t i = 0; i < size; ++i) {
    data[i] = static_cast<std::uint8_t>((i * 131U + (i >> 8U) * 17U + seed) & 0xFFU);
  }
  return data;
}

[[nodiscard]] kx::HttpOptions make_loopback_http_options(
  std::size_t num_reactors                = 1,
  kx::HttpWaitMode wait_mode              = kx::HttpWaitMode::EPOLL,
  std::size_t max_segment_bytes           = std::size_t{1} << 20,
  std::size_t fan_out                     = 1,
  std::optional<std::string> ca_file_path = std::nullopt)
{
  kx::HttpOptions opts;
  opts.num_reactors            = num_reactors;
  opts.max_connections         = 8;
  opts.min_segment_bytes       = max_segment_bytes;
  opts.max_segment_bytes       = max_segment_bytes;
  opts.fan_out                 = fan_out;
  opts.wait_mode               = wait_mode;
  opts.max_retry_attempts      = 4;
  opts.max_auth_retry_attempts = 3;
  opts.retry_backoff_base      = 5ms;
  opts.retry_jitter            = 5ms;
  opts.connect_timeout         = 5s;
  opts.request_timeout_s       = 10;
  opts.pin_to_irq_cpus         = false;
  if (ca_file_path.has_value()) {
    opts.tls.ca_file = *ca_file_path;
    opts.tls.verify  = true;
  }
  return opts;
}

[[nodiscard]] kx::IoContextOptions make_remote_only_options(kx::HttpOptions http_opts)
{
  kx::IoContextOptions opts;
  opts.enable_local = false;
  opts.http         = std::move(http_opts);
  return opts;
}

template <typename T>
[[nodiscard]] bool is_error(kt::Outcome<T> const& outcome) noexcept
{
  return outcome.how == kt::Outcome<T>::Kind::ERROR;
}

[[nodiscard]] std::optional<std::error_code> error_code_of(std::exception_ptr const& ep) noexcept
{
  if (ep == nullptr) { return std::nullopt; }
  try {
    std::rethrow_exception(ep);
  } catch (std::system_error const& e) {
    return e.code();
  } catch (...) {
    return std::nullopt;
  }
}

template <typename T>
void expect_http_errc(kt::Outcome<T> const& outcome, http::errc expected)
{
  ASSERT_TRUE(is_error(outcome)) << outcome.what();
  auto const ec = error_code_of(outcome.error);
  ASSERT_TRUE(ec.has_value()) << "expected std::system_error, got: " << outcome.what();
  EXPECT_EQ(*ec, http::make_error_code(expected)) << outcome.what();
}

template <typename T>
void expect_http_status(kt::Outcome<T> const& outcome, unsigned status)
{
  ASSERT_TRUE(is_error(outcome)) << outcome.what();
  auto const ec = error_code_of(outcome.error);
  ASSERT_TRUE(ec.has_value()) << "expected std::system_error, got: " << outcome.what();
  EXPECT_EQ(*ec, http::make_http_error(status)) << outcome.what();
}

[[nodiscard]] kx::HttpTransportStats get_http_stats(kx::IoContext& ctx)
{
  auto* const remote =
    dynamic_cast<kd::HttpTransport*>(kd::IoContextAccess::impl(ctx).get_remote_transport());
  if (remote == nullptr) { return {}; }
  return remote->stats();
}

struct EvpFailGuard {
  explicit EvpFailGuard(bool enabled) noexcept { http::set_identity_evp_fail_for_testing(enabled); }
  ~EvpFailGuard() noexcept { http::set_identity_evp_fail_for_testing(false); }
  EvpFailGuard(EvpFailGuard const&)            = delete;
  EvpFailGuard& operator=(EvpFailGuard const&) = delete;
};

/// Extract all values of a header name (case-insensitive) from a raw HTTP/1.1 request head.
[[nodiscard]] std::vector<std::string> extract_raw_header_values(std::string_view raw_req,
                                                                 std::string_view target_name)
{
  auto to_lower = [](std::string_view s) {
    std::string out(s.size(), '\0');
    std::transform(s.begin(), s.end(), out.begin(), [](unsigned char c) {
      return static_cast<char>(std::tolower(c));
    });
    return out;
  };
  auto const needle = to_lower(target_name);
  std::vector<std::string> vals;
  auto pos = raw_req.find("\r\n");
  if (pos == std::string_view::npos) { return vals; }
  pos += 2;
  while (pos < raw_req.size()) {
    auto const eol = raw_req.find("\r\n", pos);
    if (eol == std::string_view::npos || eol == pos) { break; }
    auto const line  = raw_req.substr(pos, eol - pos);
    auto const colon = line.find(':');
    if (colon != std::string_view::npos && to_lower(line.substr(0, colon)) == needle) {
      auto val = line.substr(colon + 1);
      while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) {
        val.remove_prefix(1);
      }
      while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) {
        val.remove_suffix(1);
      }
      vals.emplace_back(val);
    }
    pos = eol + 2;
  }
  return vals;
}

/// RAII raw-socket HTTP/1.1 server for wire-level fault injection and header capture.
class RawTcpServer {
 public:
  /// Handler returns `true` to keep the TCP connection alive for another request, `false` to close.
  using Handler = std::function<bool(int cfd,
                                     std::string const& raw_request,
                                     std::size_t conn_idx,
                                     std::size_t req_on_conn,
                                     std::atomic<bool> const& stop_flag)>;

  explicit RawTcpServer(Handler handler) : _handler(std::move(handler))
  {
    _listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (_listen_fd < 0) { throw std::runtime_error("socket() failed"); }
    int one = 1;
    (void)::setsockopt(_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    if (::bind(_listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(_listen_fd, 16) != 0) {
      ::close(_listen_fd);
      _listen_fd = -1;
      throw std::runtime_error("bind/listen failed");
    }
    socklen_t len = sizeof(addr);
    if (::getsockname(_listen_fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
      ::close(_listen_fd);
      _listen_fd = -1;
      throw std::runtime_error("getsockname failed");
    }
    _port   = ntohs(addr.sin_port);
    _accept = std::thread([this] { accept_loop(); });
  }

  ~RawTcpServer() noexcept
  {
    _stop.store(true, std::memory_order_release);
    if (_listen_fd >= 0) { ::shutdown(_listen_fd, SHUT_RDWR); }
    if (_accept.joinable()) { _accept.join(); }
    {
      std::scoped_lock lock{_mu};
      for (int fd : _client_fds) {
        ::shutdown(fd, SHUT_RDWR);
      }
    }
    for (auto& w : _workers) {
      if (w.joinable()) { w.join(); }
    }
    if (_listen_fd >= 0) {
      ::close(_listen_fd);
      _listen_fd = -1;
    }
  }

  RawTcpServer(RawTcpServer const&)            = delete;
  RawTcpServer& operator=(RawTcpServer const&) = delete;

  [[nodiscard]] std::string endpoint() const { return "http://127.0.0.1:" + std::to_string(_port); }
  [[nodiscard]] std::size_t requests_seen() const noexcept
  {
    return _requests_seen.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t accepted_connections() const noexcept
  {
    return _accepted.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::vector<std::string> captured_requests() const
  {
    std::scoped_lock lock{_mu};
    return _captured;
  }

  static void send_all(int fd, std::string_view data) noexcept
  {
    std::size_t sent = 0;
    while (sent < data.size()) {
      ssize_t const n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
      if (n < 0 && errno == EINTR) { continue; }
      if (n <= 0) { break; }
      sent += static_cast<std::size_t>(n);
    }
  }

 private:
  void accept_loop()
  {
    while (!_stop.load(std::memory_order_acquire)) {
      pollfd pfd{};
      pfd.fd     = _listen_fd;
      pfd.events = POLLIN;
      if (::poll(&pfd, 1, 25) <= 0) { continue; }
      if ((pfd.revents & POLLIN) == 0) { continue; }
      int const cfd = ::accept(_listen_fd, nullptr, nullptr);
      if (cfd < 0) { continue; }
      auto const conn_idx = _accepted.fetch_add(1U, std::memory_order_acq_rel);
      {
        std::scoped_lock lock{_mu};
        _client_fds.push_back(cfd);
      }
      _workers.emplace_back([this, cfd, conn_idx] { serve_conn(cfd, conn_idx); });
    }
  }

  void serve_conn(int cfd, std::size_t conn_idx)
  {
    struct FdClose {
      RawTcpServer* self;
      int fd;
      ~FdClose() noexcept
      {
        {
          std::scoped_lock lock{self->_mu};
          auto& fds = self->_client_fds;
          fds.erase(std::remove(fds.begin(), fds.end(), fd), fds.end());
        }
        ::close(fd);
      }
    } const closer{this, cfd};

    std::string pending;
    std::size_t req_on_conn = 0;
    while (!_stop.load(std::memory_order_acquire)) {
      std::string req;
      bool got_req = false;
      while (!_stop.load(std::memory_order_acquire)) {
        if (auto const end = pending.find("\r\n\r\n"); end != std::string::npos) {
          req = pending.substr(0, end + 4);
          pending.erase(0, end + 4);
          got_req = true;
          break;
        }
        pollfd pfd{};
        pfd.fd        = cfd;
        pfd.events    = POLLIN;
        int const prc = ::poll(&pfd, 1, 25);
        if (prc == 0) { continue; }
        if (prc < 0) {
          if (errno == EINTR) { continue; }
          break;
        }
        char buf[4096];
        ssize_t const n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n < 0 && errno == EINTR) { continue; }
        if (n <= 0) { break; }
        pending.append(buf, static_cast<std::size_t>(n));
      }
      if (!got_req) { break; }
      _requests_seen.fetch_add(1U, std::memory_order_acq_rel);
      {
        std::scoped_lock lock{_mu};
        _captured.push_back(req);
      }
      if (!_handler(cfd, req, conn_idx, req_on_conn, _stop)) { break; }
      ++req_on_conn;
    }
  }

  Handler _handler;
  int _listen_fd{-1};
  std::uint16_t _port{0};
  std::atomic<bool> _stop{false};
  std::atomic<std::size_t> _requests_seen{0};
  std::atomic<std::size_t> _accepted{0};
  mutable std::mutex _mu;
  std::vector<int> _client_fds;
  std::vector<std::string> _captured;
  std::vector<std::thread> _workers;
  std::thread _accept;
};

[[nodiscard]] kt::scripted_response make_scripted(
  int status, std::optional<kt::response_body_policy> body = std::nullopt)
{
  kt::scripted_response r{};
  r.status = status;
  r.body   = std::move(body);
  return r;
}

struct ChunkEvent {
  std::uint64_t id{0};
  std::size_t offset{0};
  std::size_t size{0};
  kx::MemoryKind memory{kx::MemoryKind::HOST};
  bool bytes_match{false};
};

class ReadyChunkCollector {
 public:
  explicit ReadyChunkCollector(std::vector<std::uint8_t> const& truth) : _truth(truth) {}

  [[nodiscard]] kx::ReadyChunkCallback callback() noexcept
  {
    return kx::ReadyChunkCallback{&ReadyChunkCollector::on_ready, this};
  }

  [[nodiscard]] std::vector<ChunkEvent> events() const
  {
    std::scoped_lock lock{_mutex};
    return _events;
  }

  [[nodiscard]] std::size_t count() const
  {
    std::scoped_lock lock{_mutex};
    return _events.size();
  }

 private:
  static void on_ready(std::span<kx::ReadyChunk const> chunks, void* user_data) noexcept
  {
    auto* const self = static_cast<ReadyChunkCollector*>(user_data);
    std::scoped_lock lock{self->_mutex};
    for (auto const& c : chunks) {
      bool const match =
        (c.range.end() <= self->_truth.size()) &&
        (c.range.size == 0 ||
         (c.data != nullptr &&
          std::memcmp(c.data, self->_truth.data() + c.range.offset, c.range.size) == 0));
      self->_events.push_back(ChunkEvent{c.id, c.range.offset, c.range.size, c.memory_kind, match});
    }
  }

  std::vector<std::uint8_t> const& _truth;
  mutable std::mutex _mutex;
  std::vector<ChunkEvent> _events;
};

/// Test authorizer exercising `handles_url_auth()` and dynamic URL authorization retries.
class RefreshingUrlAuthorizer final : public kx::RequestAuthorizer {
 public:
  explicit RefreshingUrlAuthorizer(bool url_auth = true) : _url_auth(url_auth) {}

  [[nodiscard]] bool handles_url_auth() const noexcept override { return _url_auth; }

  [[nodiscard]] kx::AuthorizedRequest authorize_url(std::string_view url,
                                                    kx::HttpMethod,
                                                    std::chrono::seconds) override
  {
    auto const call = _authorize_calls.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    kx::AuthorizedRequest req;
    req.url = std::string{url};
    req.headers.push_back(kx::HttpHeader{"Authorization", "Bearer token-v" + std::to_string(call)});
    return req;
  }

  std::atomic<std::size_t> _authorize_calls{0};
  bool _url_auth{true};
};

// -------------------------------------------------------------------------------------------------
// 1. Capabilities (`supports(path)`), construction validation, and channel routing

class HttpHostReadTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

TEST_F(HttpHostReadTest, capabilities_and_channel_validation)
{
  // Neither local nor remote enabled -> invalid_argument.
  {
    kx::IoContextOptions opts;
    opts.enable_local = false;
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }

  // Invalid HttpOptions -> invalid_argument.
  {
    auto opts          = make_remote_only_options(make_loopback_http_options());
    opts.http->fan_out = 0;
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }
  {
    auto opts                  = make_remote_only_options(make_loopback_http_options());
    opts.http->max_connections = 0;
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }
  {
    auto opts                    = make_remote_only_options(make_loopback_http_options());
    opts.http->max_segment_bytes = 0;
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }

  // Remote-only context without authorizer: supports http(s), not local or s3.
  {
    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    EXPECT_FALSE(ctx.supports("/tmp/nonexistent.bin"));
    EXPECT_FALSE(ctx.supports("file:///tmp/nonexistent.bin"));
    EXPECT_TRUE(ctx.supports("http://127.0.0.1:8080/bucket/key"));
    EXPECT_TRUE(ctx.supports("https://127.0.0.1:8443/bucket/key"));
    EXPECT_FALSE(ctx.supports("s3://bucket/key"));
    EXPECT_FALSE(ctx.supports("gs://bucket/key"));

    EXPECT_TRUE(kt::throws_system_error([&] { (void)ctx.open("/tmp/nonexistent.bin"); },
                                        std::errc::not_supported));
    EXPECT_TRUE(kt::throws_system_error([&] { (void)ctx.open("file:///tmp/nonexistent.bin"); },
                                        std::errc::not_supported));
  }

  // Dual-channel context with authorizer: supports local, http(s), and s3.
  {
    kx::IoContextOptions opts;
    opts.enable_local          = true;
    opts.io_uring.num_reactors = 1;
    opts.http                  = make_loopback_http_options();
    opts.http->authorizer      = std::make_shared<RefreshingUrlAuthorizer>(false);
    kx::IoContext ctx{opts};
    EXPECT_TRUE(ctx.supports("/tmp/a.bin"));
    EXPECT_TRUE(ctx.supports("file:///tmp/a.bin"));
    EXPECT_TRUE(ctx.supports("http://127.0.0.1:8080/a.bin"));
    EXPECT_TRUE(ctx.supports("https://127.0.0.1:8443/a.bin"));
    EXPECT_TRUE(ctx.supports("s3://bucket/key"));
    EXPECT_FALSE(ctx.supports("rdma_s3://bucket/key"));
  }
}

TEST_F(HttpHostReadTest, dual_channel_construction_rollback_tears_down_local_workers_cleanly)
{
  auto const baseline = kt::baseline_thread_count();

  kx::IoContextOptions opts;
  opts.enable_local          = true;
  opts.io_uring.num_reactors = 2;
  opts.http                  = make_loopback_http_options(1);
  opts.http->tls.ca_file     = "/nonexistent/kvikio_dual_channel_rollback_ca.pem";

  EXPECT_THROW((void)kx::IoContext{opts}, std::exception);
  EXPECT_TRUE(kt::wait_for_thread_count(baseline))
    << "local io_uring worker threads leaked after HTTP transport construction failure";
}

TEST_F(HttpHostReadTest, open_options_and_read_policy_validation)
{
  auto const data = make_pattern(4096);
  kt::loopback_range_server server{data};
  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  auto const url = server.endpoint() + "/bucket/data.bin";

  // Write mode -> ENOTSUP.
  {
    kx::OpenOptions open_opts;
    open_opts.write_mode = kx::WriteMode::CREATE_OR_TRUNCATE;
    EXPECT_TRUE(
      kt::throws_system_error([&] { (void)ctx.open(url, open_opts); }, std::errc::not_supported));
  }
  // known_size + PARQUET_FOOTER_PROBE -> invalid_argument.
  {
    kx::OpenOptions open_opts;
    open_opts.known_size = 4096;
    open_opts.open_hint  = kx::OpenHint::PARQUET_FOOTER_PROBE;
    EXPECT_THROW((void)ctx.open(url, open_opts), std::invalid_argument);
  }
  // etag without known_size -> invalid_argument.
  {
    kx::OpenOptions open_opts;
    open_opts.etag = "\"abc\"";
    EXPECT_THROW((void)ctx.open(url, open_opts), std::invalid_argument);
  }
  // PARQUET_FOOTER_PROBE alone succeeds and retains tail stash bytes.
  {
    kx::OpenOptions open_opts;
    open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
    auto const probed   = ctx.open(url, open_opts);
    EXPECT_EQ(probed.size(), data.size());
    EXPECT_EQ(probed.retained_bytes(), data.size());
    EXPECT_TRUE(probed.host_read_is_local(0, data.size()));
    EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
  }
  // s3:// without authorizer -> CredentialError.
  {
    EXPECT_THROW((void)ctx.open("s3://bucket/key.bin"), kx::CredentialError);
  }

  auto const obj = ctx.open(url);
  std::vector<std::uint8_t> buf(512);

  // DirectIoPolicy::REQUIRE on remote object -> ENOTSUP.
  {
    kx::ReadOptions ro;
    ro.direct_io = kx::DirectIoPolicy::REQUIRE;
    EXPECT_TRUE(kt::throws_system_error(
      [&] { (void)ctx.read(obj, kx::ReadSlice{{0, buf.size()}, buf.data()}, ro); },
      std::errc::not_supported));
  }

  // Device buffer target on remote object (no staging) -> ENOTSUP.
  {
    kx::ReadSlice slice;
    slice.range         = {0, 512};
    slice.device_buffer = reinterpret_cast<void*>(std::uintptr_t{0x1000});
    EXPECT_TRUE(
      kt::throws_system_error([&] { (void)ctx.read(obj, slice); }, std::errc::not_supported));
  }

  // Out-of-bounds read -> std::invalid_argument synchronously.
  {
    EXPECT_THROW((void)ctx.read(obj, kx::ReadSlice{{4000, 512}, buf.data()}),
                 std::invalid_argument);
  }

  // Zero-byte slice completes immediately with 0 bytes and 0 additional GETs.
  {
    auto const gets_before = server.get_count();
    auto const res         = kt::wait_for(ctx.read(obj, kx::ReadSlice{{100, 0}, nullptr}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(*res.value, 0U);
    EXPECT_EQ(server.get_count(), gets_before);
  }
}

// -------------------------------------------------------------------------------------------------
// 2. Plain HTTP & HTTPS reads, 0-RTT open, dual-channel local + remote, EPOLL & URING modes

TEST_F(HttpHostReadTest, http_head_open_ranged_reads_both_wait_modes)
{
  auto const data = make_pattern(96 * 1024 + 13);
  kt::range_fault_policy fault;
  fault.successful_head_etag = "\"etag-plain-1\"";
  fault.successful_get_etag  = "\"etag-plain-1\"";
  kt::loopback_range_server server{data, fault};
  auto const url = server.endpoint() + "/bucket/object.bin";

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    kx::IoContext ctx{make_remote_only_options(
      make_loopback_http_options(/*num_reactors=*/1, mode, /*max_segment_bytes=*/32 * 1024))};
    auto const obj = ctx.open(url);
    EXPECT_EQ(obj.size(), data.size());
    EXPECT_EQ(obj.etag(), "\"etag-plain-1\"");
    EXPECT_EQ(obj.retained_bytes(), 0U);
    EXPECT_FALSE(obj.host_read_is_local(0, 1));

    // Full multi-segment read.
    std::vector<std::uint8_t> full(data.size(), 0U);
    auto const full_res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, full.size()}, full.data()}));
    ASSERT_TRUE(full_res.succeeded()) << full_res.what();
    EXPECT_EQ(*full_res.value, data.size());
    EXPECT_EQ(full, data);

    // Partial sub-range batch read.
    std::vector<std::uint8_t> p1(1000, 0U);
    std::vector<std::uint8_t> p2(45000, 0U);
    std::vector<std::uint8_t> p3(17, 0U);
    std::array<kx::ReadSlice, 3> slices{{
      {{7, p1.size()}, p1.data()},
      {{10000, p2.size()}, p2.data()},
      {{data.size() - 17U, p3.size()}, p3.data()},
    }};
    auto const batch_res = kt::wait_for(ctx.batch_read(obj, slices));
    ASSERT_TRUE(batch_res.succeeded()) << batch_res.what();
    EXPECT_EQ(*batch_res.value, p1.size() + p2.size() + p3.size());
    EXPECT_EQ(std::memcmp(p1.data(), data.data() + 7, p1.size()), 0);
    EXPECT_EQ(std::memcmp(p2.data(), data.data() + 10000, p2.size()), 0);
    EXPECT_EQ(std::memcmp(p3.data(), data.data() + (data.size() - 17U), p3.size()), 0);
  }
}

TEST_F(HttpHostReadTest, https_loopback_with_tls13_key_update)
{
  auto const data = make_pattern(128 * 1024 + 7, 0x5AU);
  kt::tls::ca_file ca;

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    kt::range_fault_policy fault;
    fault.successful_head_etag        = "\"etag-tls-1\"";
    fault.successful_get_etag         = "\"etag-tls-1\"";
    fault.body.chunk_bytes            = 8192;
    fault.body.key_update_after_bytes = 24 * 1024;
    kt::loopback_tls tls_cfg{.enabled = true, .ctx = nullptr};
    kt::loopback_range_server server{data, fault, {}, {}, tls_cfg};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options(
      /*num_reactors=*/1, mode, /*max_segment_bytes=*/64 * 1024, /*fan_out=*/1, ca.path()))};
    auto const url = server.endpoint() + "/secure/data.bin";
    auto const obj = ctx.open(url);
    EXPECT_EQ(obj.size(), data.size());
    EXPECT_EQ(obj.etag(), "\"etag-tls-1\"");

    std::vector<std::uint8_t> out(data.size(), 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(*res.value, data.size());
    EXPECT_EQ(out, data);
    EXPECT_GE(server.tls_handshake_count(), 1U);
    EXPECT_GE(server.key_updates_sent(), 1U);
  }
}

TEST_F(HttpHostReadTest, zero_rtt_open_skips_head_and_sends_if_match)
{
  auto const data = make_pattern(16384);
  kt::range_fault_policy fault;
  fault.successful_get_etag = "\"known-etag-42\"";
  kt::loopback_range_server server{data, fault};

  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  open_opts.etag       = "\"known-etag-42\"";
  auto const obj       = ctx.open(server.endpoint() + "/bucket/zero-rtt.bin", open_opts);
  EXPECT_EQ(server.head_count(), 0U);
  EXPECT_EQ(obj.size(), data.size());
  EXPECT_EQ(obj.etag(), "\"known-etag-42\"");

  std::vector<std::uint8_t> out(4096, 0U);
  auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{1024, out.size()}, out.data()}));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(std::memcmp(out.data(), data.data() + 1024, out.size()), 0);
  EXPECT_EQ(server.head_count(), 0U);

  auto const gets = server.get_requests();
  ASSERT_EQ(gets.size(), 1U);
  ASSERT_EQ(gets[0].if_match.size(), 1U);
  EXPECT_EQ(gets[0].if_match[0], "\"known-etag-42\"");
}

TEST_F(HttpHostReadTest, dual_channel_reads_local_and_remote_concurrently)
{
  auto const remote_data = make_pattern(64 * 1024, 0x11U);
  kt::loopback_range_server server{remote_data};

  kt::tls::temp_dir dir{"dual"};
  auto const local_path = (dir.path() / "local.bin").string();
  auto const local_data = make_pattern(64 * 1024, 0x99U);
  {
    std::ofstream out{local_path, std::ios::binary};
    out.write(reinterpret_cast<char const*>(local_data.data()),
              static_cast<std::streamsize>(local_data.size()));
    ASSERT_TRUE(static_cast<bool>(out));
  }

  kx::IoContextOptions opts;
  opts.enable_local          = true;
  opts.io_uring.num_reactors = 1;
  opts.http                  = make_loopback_http_options();
  kx::IoContext ctx{opts};

  auto const local_obj  = ctx.open(local_path);
  auto const remote_obj = ctx.open(server.endpoint() + "/dual/remote.bin");

  std::vector<std::uint8_t> local_buf(local_data.size(), 0U);
  std::vector<std::uint8_t> remote_buf(remote_data.size(), 0U);
  auto s_local =
    kt::start(ctx.read(local_obj, kx::ReadSlice{{0, local_buf.size()}, local_buf.data()}));
  auto s_remote =
    kt::start(ctx.read(remote_obj, kx::ReadSlice{{0, remote_buf.size()}, remote_buf.data()}));

  auto const local_res  = s_local.take(10s);
  auto const remote_res = s_remote.take(10s);
  ASSERT_TRUE(local_res.succeeded()) << local_res.what();
  ASSERT_TRUE(remote_res.succeeded()) << remote_res.what();
  EXPECT_EQ(*local_res.value, local_data.size());
  EXPECT_EQ(*remote_res.value, remote_data.size());
  EXPECT_EQ(local_buf, local_data);
  EXPECT_EQ(remote_buf, remote_data);
}

// -------------------------------------------------------------------------------------------------
// 3. Long ETag (> 1024 B), weak ETag, canonical SHA-256 identity(), and EVP failure hook

TEST_F(HttpHostReadTest, full_long_etag_weak_etag_canonical_identity_and_evp_failure)
{
  auto const data      = make_pattern(4096);
  std::string long_tag = "\"" + std::string(1500, 'a') + "\"";
  kt::range_fault_policy fault;
  fault.successful_head_etag = long_tag;
  fault.successful_get_etag  = long_tag;
  kt::loopback_range_server server{data, fault};

  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  auto const url = server.endpoint() + "/etag/long.bin";

  auto const obj1 = ctx.open(url);
  EXPECT_EQ(obj1.etag(), long_tag);
  EXPECT_FALSE(obj1.identity().empty());

  // Reading verifies in-place ETag comparison for > 1024 B ETags.
  std::vector<std::uint8_t> out(1024, 0U);
  auto const res = kt::wait_for(ctx.read(obj1, kx::ReadSlice{{0, out.size()}, out.data()}));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(std::memcmp(out.data(), data.data(), out.size()), 0);

  // The tag matches in place, but stale size metadata still requires the complete observed tag.
  kx::OpenOptions changed{};
  changed.known_size = data.size() + 1;
  changed.etag       = long_tag;
  auto const stale   = ctx.open(url, changed);
  out.assign(out.size(), 0xa5);
  auto const mismatch = kt::wait_for(ctx.read(stale, kx::ReadSlice{{0, out.size()}, out.data()}));
  ASSERT_TRUE(is_error(mismatch));
  try {
    std::rethrow_exception(mismatch.error);
  } catch (kx::ObjectChangedError const& e) {
    EXPECT_EQ(e.expected_tag(), long_tag);
    EXPECT_EQ(e.observed_tag(), long_tag);
  }
  EXPECT_TRUE(std::all_of(out.begin(), out.end(), [](auto byte) { return byte == 0xa5; }));
  EXPECT_EQ(server.get_count(), 2U);

  // Same path + same strong ETag + no static headers -> identical mode 0x00 identity.
  auto const obj2 = ctx.open(url);
  EXPECT_EQ(obj1.identity(), obj2.identity());

  // Different strong ETag -> distinct identity.
  kx::OpenOptions diff_etag_opts;
  diff_etag_opts.known_size = data.size();
  diff_etag_opts.etag       = "\"different-etag\"";
  auto const obj3           = ctx.open(url, diff_etag_opts);
  EXPECT_NE(obj1.identity(), obj3.identity());

  // Static headers switch identity to mode 0x01 (SHA-256 over canonical headers).
  kx::OpenOptions hdr_a;
  hdr_a.known_size = data.size();
  hdr_a.etag       = long_tag;
  hdr_a.headers    = {kx::HttpHeader{"X-Tenant", "alpha"}};
  auto const obj_a = ctx.open(url, hdr_a);

  kx::OpenOptions hdr_a_case;
  hdr_a_case.known_size = data.size();
  hdr_a_case.etag       = long_tag;
  hdr_a_case.headers    = {kx::HttpHeader{"x-tenant", "alpha"}};
  auto const obj_a_case = ctx.open(url, hdr_a_case);

  kx::OpenOptions hdr_b;
  hdr_b.known_size = data.size();
  hdr_b.etag       = long_tag;
  hdr_b.headers    = {kx::HttpHeader{"X-Tenant", "beta"}};
  auto const obj_b = ctx.open(url, hdr_b);

  EXPECT_EQ(obj_a.identity(), obj_a_case.identity());
  EXPECT_NE(obj_a.identity(), obj_b.identity());
  EXPECT_NE(obj_a.identity(), obj1.identity());

  // Weak ETag is NOT treated as strong validator; etag() and identity() are both empty.
  kx::OpenOptions weak_opts;
  weak_opts.known_size = data.size();
  weak_opts.etag       = "W/\"weak-tag\"";
  auto const weak_obj  = ctx.open(url, weak_opts);
  EXPECT_TRUE(weak_obj.etag().empty());
  EXPECT_TRUE(weak_obj.identity().empty());

  // EVP SHA-256 failure hook: open with static headers fails explicitly (never silently
  // downgrades).
  {
    EvpFailGuard const evp_fail{true};
    EXPECT_THROW((void)ctx.open(url, hdr_a), std::runtime_error);
    // Without static headers (mode 0x00), 0 SHA-256 calls are needed so open still succeeds.
    kx::OpenOptions no_hdr;
    no_hdr.known_size     = data.size();
    no_hdr.etag           = "\"no-sha256\"";
    auto const no_hdr_obj = ctx.open(url, no_hdr);
    EXPECT_FALSE(no_hdr_obj.identity().empty());
  }
}

// -------------------------------------------------------------------------------------------------
// 4. S3 URI with SigV4 authorizer (header + presigned) + Direct URL dynamic auth refresh

TEST_F(HttpHostReadTest, s3_uri_with_sigv4_header_and_presigned_authorizers)
{
  auto const data = make_pattern(32 * 1024 + 5, 0x73U);
  kt::range_fault_policy fault;
  fault.successful_head_etag = "\"s3-etag\"";
  fault.successful_get_etag  = "\"s3-etag\"";
  kt::loopback_range_server server{data, fault};

  kx::S3Credentials const creds{
    "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", ""};

  // Header-signing SigV4 authorizer.
  {
    auto http_opts = make_loopback_http_options();
    http_opts.authorizer =
      std::make_shared<kx::SigV4HeaderAuthorizer>(creds, "us-east-1", server.endpoint());
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    auto const obj = ctx.open("s3://test-bucket/dir/part-000.parquet");
    EXPECT_EQ(obj.size(), data.size());
    EXPECT_EQ(obj.etag(), "\"s3-etag\"");

    std::vector<std::uint8_t> out(8192, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{4096, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data() + 4096, out.size()), 0);

    auto const gets = server.get_requests();
    ASSERT_EQ(gets.size(), 1U);
    EXPECT_TRUE(gets[0].header_authorized);
  }

  // Presigned-URL SigV4 authorizer.
  {
    auto http_opts = make_loopback_http_options();
    http_opts.authorizer =
      std::make_shared<kx::SigV4PresignedAuthorizer>(creds, "us-east-1", server.endpoint());
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    auto const obj = ctx.open("s3://test-bucket/dir/part-001.parquet");
    std::vector<std::uint8_t> out(4096, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{1024, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data() + 1024, out.size()), 0);

    auto const gets = server.get_requests();
    ASSERT_EQ(gets.size(), 2U);
    EXPECT_TRUE(gets[1].presigned);
  }
}

TEST_F(HttpHostReadTest, direct_url_dynamic_auth_retries_on_403_and_respects_budget)
{
  auto const data = make_pattern(8192);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  scripts["auth-ok.bin"].gets   = {make_scripted(403), make_scripted(0)};
  scripts["auth-fail.bin"].gets = {
    make_scripted(403), make_scripted(403), make_scripted(403), make_scripted(403)};
  kt::range_fault_policy fault;
  fault.successful_get_etag = "\"auth-etag\"";
  kt::loopback_range_server server{data, fault, {}, std::move(scripts)};

  auto auth                         = std::make_shared<RefreshingUrlAuthorizer>(true);
  auto http_opts                    = make_loopback_http_options();
  http_opts.authorizer              = auth;
  http_opts.max_auth_retry_attempts = 3;
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

  kx::OpenOptions known;
  known.known_size = data.size();
  known.etag       = "\"auth-etag\"";

  // Dynamic URL auth suppresses cross-open identity() while preserving handle etag().
  {
    auto const obj = ctx.open(server.endpoint() + "/bucket/auth-ok.bin", known);
    EXPECT_EQ(obj.etag(), "\"auth-etag\"");
    EXPECT_TRUE(obj.identity().empty());

    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data(), out.size()), 0);
    EXPECT_EQ(auth->_authorize_calls.load(), 2U);
    EXPECT_EQ(server.get_count("auth-ok.bin"), 2U);
  }

  // Fails after `max_auth_retry_attempts == 3` total attempts with CredentialError.
  {
    auth->_authorize_calls.store(0U);
    auto const obj = ctx.open(server.endpoint() + "/bucket/auth-fail.bin", known);
    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(is_error(res));
    EXPECT_THROW(std::rethrow_exception(res.error), kx::CredentialError);
    EXPECT_EQ(server.get_count("auth-fail.bin"), 3U);
    EXPECT_EQ(auth->_authorize_calls.load(), 3U);
  }
}

// -------------------------------------------------------------------------------------------------
// 5. Scatter-gather cross-segment `on_chunk_ready` aggregation & > 2 reactor fan-out

TEST_F(HttpHostReadTest, scatter_gather_cross_segment_on_chunk_ready_aggregation)
{
  auto const data = make_pattern(128 * 1024, 0x42U);
  kt::loopback_range_server server{data};

  // Segment size = 32 KiB -> 128 KiB slice splits into 4 physical segments:
  // [0, 32K), [32K, 64K), [64K, 96K), [96K, 128K).
  // Chunks:
  //   chunk 0 (id=100): [0, 4K)        (sub-segment)
  //   chunk 1 (id=101): [4K, 12K)      (sub-segment)
  //   chunk 2 (id=102): [12K, 60K)     (SPANS segment 0 AND segment 1)
  //   chunk 3 (id=103): [60K, 112K)    (SPANS segment 1, segment 2, AND segment 3)
  //   chunk 4 (id=104): [112K, 128K)   (sub-segment)
  kx::IoContext ctx{
    make_remote_only_options(make_loopback_http_options(/*num_reactors=*/1,
                                                        kx::HttpWaitMode::EPOLL,
                                                        /*max_segment_bytes=*/32 * 1024))};
  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  auto const obj       = ctx.open(server.endpoint() + "/scatter/file.bin", open_opts);

  std::vector<std::uint8_t> c0(4 * 1024, 0U);
  std::vector<std::uint8_t> c1(8 * 1024, 0U);
  std::vector<std::uint8_t> c2(48 * 1024, 0U);
  std::vector<std::uint8_t> c3(52 * 1024, 0U);
  std::vector<std::uint8_t> c4(16 * 1024, 0U);

  std::array<kx::HostChunk, 5> chunks{{
    {{0, c0.size()}, c0.data(), 100U},
    {{4 * 1024, c1.size()}, c1.data(), 101U},
    {{12 * 1024, c2.size()}, c2.data(), 102U},
    {{60 * 1024, c3.size()}, c3.data(), 103U},
    {{112 * 1024, c4.size()}, c4.data(), 104U},
  }};
  kx::ReadSlice slice;
  slice.range       = {0, data.size()};
  slice.host_chunks = chunks;
  std::array<kx::ReadSlice, 1> slices{{slice}};

  ReadyChunkCollector collector{data};
  auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(*res.value, data.size());

  auto const events = collector.events();
  ASSERT_EQ(events.size(), 5U);
  std::array<int, 5> seen{};
  for (auto const& ev : events) {
    ASSERT_GE(ev.id, 100U);
    ASSERT_LT(ev.id, 105U);
    EXPECT_EQ(ev.memory, kx::MemoryKind::HOST);
    ++seen[ev.id - 100U];
    EXPECT_TRUE(ev.bytes_match) << "chunk id " << ev.id << " had incomplete/wrong bytes!";
  }
  for (std::size_t i = 0; i < seen.size(); ++i) {
    EXPECT_EQ(seen[i], 1) << "chunk " << i << " callback count";
  }
}

TEST_F(HttpHostReadTest, fan_out_across_four_reactors_uses_heap_nodes_cleanly)
{
  auto const data = make_pattern(64 * 1024, 0xC3U);
  kt::loopback_range_server server{data};

  // 4 reactors with fan_out = 4 -> exceeds 2 inline RequestNodes, exercising heap-owned nodes.
  kx::IoContext ctx{
    make_remote_only_options(make_loopback_http_options(/*num_reactors=*/4,
                                                        kx::HttpWaitMode::EPOLL,
                                                        /*max_segment_bytes=*/16 * 1024,
                                                        /*fan_out=*/4))};
  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  auto const obj       = ctx.open(server.endpoint() + "/fanout/data.bin", open_opts);

  constexpr std::size_t n_slices = 8;
  constexpr std::size_t slice_sz = 8 * 1024;
  std::vector<std::vector<std::uint8_t>> bufs(n_slices, std::vector<std::uint8_t>(slice_sz, 0U));
  std::vector<kx::ReadSlice> slices;
  slices.reserve(n_slices);
  for (std::size_t i = 0; i < n_slices; ++i) {
    kx::ReadSlice s;
    s.range       = {i * slice_sz, slice_sz};
    s.host_buffer = bufs[i].data();
    s.id          = 1000U + i;
    slices.push_back(s);
  }

  ReadyChunkCollector collector{data};
  auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(*res.value, data.size());
  EXPECT_EQ(collector.count(), n_slices);
  for (auto const& ev : collector.events()) {
    EXPECT_TRUE(ev.bytes_match);
  }
  for (std::size_t i = 0; i < n_slices; ++i) {
    EXPECT_EQ(std::memcmp(bufs[i].data(), data.data() + i * slice_sz, slice_sz), 0)
      << "slice " << i;
  }
}

// -------------------------------------------------------------------------------------------------
// 6. Strict validation: 412, mismatched ETag, Content-Range mismatch/malformed, 200 range ignored

TEST_F(HttpHostReadTest, precondition_failed_412_throws_object_changed_without_publishing)
{
  auto const data = make_pattern(16384);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  scripts["changed.bin"].gets = {make_scripted(412)};
  kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  open_opts.etag       = "\"v1\"";
  auto const obj       = ctx.open(server.endpoint() + "/bucket/changed.bin", open_opts);

  std::vector<std::uint8_t> out(4096, 0U);
  std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
  ReadyChunkCollector collector{data};

  auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
  ASSERT_TRUE(is_error(res));
  EXPECT_EQ(collector.count(), 0U);
  EXPECT_THROW(std::rethrow_exception(res.error), kx::ObjectChangedError);
}

TEST_F(HttpHostReadTest, mismatched_etag_on_206_throws_object_changed_without_publishing)
{
  auto const data = make_pattern(16384);
  kt::range_fault_policy fault;
  fault.successful_get_etag = "\"v2-changed\"";
  kt::loopback_range_server server{data, fault};

  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  open_opts.etag       = "\"v1-expected\"";
  auto const obj       = ctx.open(server.endpoint() + "/bucket/mismatch.bin", open_opts);

  std::vector<std::uint8_t> out(4096, 0U);
  std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
  ReadyChunkCollector collector{data};

  auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
  ASSERT_TRUE(is_error(res));
  EXPECT_EQ(collector.count(), 0U);
  EXPECT_THROW(std::rethrow_exception(res.error), kx::ObjectChangedError);
}

TEST_F(HttpHostReadTest, content_range_size_mismatch_and_200_range_ignored_fail_cleanly)
{
  auto const data = make_pattern(16384);

  // Content-Range complete length != known_size -> ObjectChangedError, zero callbacks.
  {
    kt::range_fault_policy fault;
    fault.content_range = "bytes 0-4095/32768";
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/bucket/cr-size.bin", open_opts);

    std::vector<std::uint8_t> out(4096, 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    ASSERT_TRUE(is_error(res));
    EXPECT_EQ(collector.count(), 0U);
    EXPECT_THROW(std::rethrow_exception(res.error), kx::ObjectChangedError);
  }

  // Malformed Content-Range -> fails immediately in 1 GET with content_range_mismatch, 0 callbacks.
  {
    kt::range_fault_policy fault;
    fault.malformed_content_range = true;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/bucket/cr-bad.bin", open_opts);

    std::vector<std::uint8_t> out(4096, 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    expect_http_errc(res, http::errc::content_range_mismatch);
    EXPECT_EQ(server.get_count(), 1U);
    EXPECT_EQ(collector.count(), 0U);
  }

  // Wrong Content-Range start/end, unknown complete length (`/*`), and missing Content-Range ->
  // all fail immediately in 1 GET with content_range_mismatch and 0 callbacks.
  for (std::optional<std::string> const& bad_cr : {
         std::optional<std::string>{"bytes 10-4105/16384"},
         std::optional<std::string>{"bytes 0-4095/*"},
         std::optional<std::string>{std::nullopt},
       }) {
    kt::range_fault_policy fault;
    if (bad_cr.has_value()) {
      fault.content_range = *bad_cr;
    } else {
      fault.omit_successful_content_range = true;
    }
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/bucket/cr-variant.bin", open_opts);

    std::vector<std::uint8_t> out(4096, 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    expect_http_errc(res, http::errc::content_range_mismatch);
    EXPECT_EQ(server.get_count(), 1U);
    EXPECT_EQ(collector.count(), 0U);
  }

  // 200 OK ignoring Range on partial read -> range_ignored; full-object read succeeds on 200 OK.
  {
    kt::range_fault_policy fault;
    fault.ignore_range_with_200 = true;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/bucket/no-range.bin", open_opts);

    std::vector<std::uint8_t> partial(4096, 0U);
    auto const partial_res =
      kt::wait_for(ctx.read(obj, kx::ReadSlice{{1024, partial.size()}, partial.data()}));
    expect_http_errc(partial_res, http::errc::range_ignored);
    EXPECT_EQ(server.get_count(), 1U);

    std::vector<std::uint8_t> full(data.size(), 0U);
    auto const full_res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, full.size()}, full.data()}));
    ASSERT_TRUE(full_res.succeeded()) << full_res.what();
    EXPECT_EQ(full, data);
  }

  // 200 OK full-object read whose Content-Length differs from known_size -> ObjectChangedError.
  {
    auto const smaller = make_pattern(8192);
    kt::range_fault_policy fault;
    fault.ignore_range_with_200 = true;
    kt::loopback_range_server server{smaller, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();  // 16384 != 8192
    auto const obj       = ctx.open(server.endpoint() + "/bucket/shrunk.bin", open_opts);

    std::vector<std::uint8_t> full(data.size(), 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, full.size()}, full.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    ASSERT_TRUE(is_error(res));
    EXPECT_THROW(std::rethrow_exception(res.error), kx::ObjectChangedError);
    EXPECT_EQ(server.get_count(), 1U);
    EXPECT_EQ(collector.count(), 0U);
  }
}

// -------------------------------------------------------------------------------------------------
// 7. Retries, connection drop mid-body, stop_token cancel, close() drain, worker open() guard

TEST_F(HttpHostReadTest, epoll_retry_survives_denied_timer_arm)
{
  // Limit the filter to this context's creator and its workers.
  kt::range_fault_policy fault;
  fault.fail_first_gets = 1;
  fault.fail_status     = 503;
  kt::loopback_range_server server{make_pattern(4096), fault};
  std::jthread run([&] {
    if (!kt::deny_syscall(__NR_timerfd_settime)) { GTEST_SKIP() << "seccomp unavailable"; }
    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    auto const obj = ctx.open(server.endpoint() + "/retry.bin");
    std::array<char, 128> buffer{};
    auto op = kt::start(ctx.read(obj, kx::ReadSlice{{0, buffer.size()}, buffer.data()}));
    EXPECT_TRUE(op.wait(3s).succeeded());
    EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
    EXPECT_EQ(server.get_count(), 2U);
  });
}

TEST_F(HttpHostReadTest, retries_on_503_and_mid_body_drop_and_bounds_exhaustion)
{
  auto const data = make_pattern(32 * 1024, 0x2DU);

  // Transient 503 on HEAD and GET -> succeeds after retries.
  {
    kt::range_fault_policy fault;
    fault.fail_first_heads = 1;
    fault.fail_first_gets  = 2;
    fault.fail_status      = 503;
    fault.head_fail_status = 503;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    auto const obj = ctx.open(server.endpoint() + "/retry/transient.bin");
    EXPECT_EQ(server.head_count(), 2U);

    std::vector<std::uint8_t> out(8192, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data(), out.size()), 0);
    EXPECT_EQ(server.get_count(), 3U);
  }

  // Mid-body TCP drop on first attempt, clean on second -> succeeds with uncorrupted data.
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    kt::response_body_policy drop_body;
    drop_body.chunk_bytes      = 2048;
    drop_body.drop_after_bytes = 4096;
    scripts["drop.bin"].gets   = {make_scripted(0, drop_body), make_scripted(0)};
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/retry/drop.bin", open_opts);

    std::vector<std::uint8_t> out(16384, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data(), out.size()), 0);
    EXPECT_EQ(server.get_count("drop.bin"), 2U);
    EXPECT_GE(server.body_drops(), 1U);
  }

  // Exhausted 503 retries on GET -> bounded by `max_retry_attempts`, surfaces `errc::throttled`.
  {
    kt::range_fault_policy fault;
    fault.fail_all_gets = true;
    fault.fail_status   = 503;
    kt::loopback_range_server server{data, fault};

    auto http_opts               = make_loopback_http_options();
    http_opts.max_retry_attempts = 3;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/retry/always503.bin", open_opts);

    std::vector<std::uint8_t> out(4096, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    expect_http_errc(res, http::errc::throttled);
    EXPECT_EQ(server.get_count(), 3U);
    auto const st = get_http_stats(ctx);
    EXPECT_EQ(st.retries, 2U);
    EXPECT_GE(st.failures, 1U);
  }

  // Exhausted 503 and 500 retries on control-plane HEAD -> `throttled` / `retries_exhausted` +
  // `stats.failures` incremented (P2-3).
  for (auto const& [status, expected_ec] : std::array<std::pair<int, http::errc>, 2>{
         {{503, http::errc::throttled}, {500, http::errc::retries_exhausted}}}) {
    kt::range_fault_policy fault;
    fault.fail_all_heads   = true;
    fault.head_fail_status = status;
    kt::loopback_range_server server{data, fault};

    auto http_opts               = make_loopback_http_options();
    http_opts.max_retry_attempts = 2;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    try {
      (void)ctx.open(server.endpoint() + "/retry/head-exhaust.bin");
      FAIL() << "expected HEAD retry exhaustion";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), http::make_error_code(expected_ec)) << e.what();
    }
    EXPECT_EQ(server.head_count(), 2U);
    auto const st = get_http_stats(ctx);
    EXPECT_EQ(st.retries, 1U);
    EXPECT_EQ(st.failures, 1U);
    EXPECT_EQ(st.heads, 0U);
  }
}

TEST_F(HttpHostReadTest, stop_token_cancels_inflight_held_get_promptly)
{
  auto const data = make_pattern(32 * 1024);

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard guard{control};

    kt::range_fault_policy fault;
    fault.body.chunk_bytes      = 2048;
    fault.body.hold_after_bytes = 2048;
    fault.body.control          = control;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options(1, mode))};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/cancel/held.bin", open_opts);

    std::vector<std::uint8_t> out(16384, 0U);
    stdexec::inplace_stop_source stop_src;
    std::atomic<bool> done{false};
    kt::Outcome<std::size_t> outcome;

    std::thread runner{[&] {
      outcome = kt::wait_for_with_stop(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}),
                                       stop_src.get_token());
      done.store(true, std::memory_order_release);
    }};
    struct JoinGuard {
      std::shared_ptr<kt::range_response_control>& ctl;
      stdexec::inplace_stop_source& src;
      std::thread& th;
      ~JoinGuard() noexcept
      {
        src.request_stop();
        if (ctl != nullptr) { ctl->release_all(); }
        if (th.joinable()) { th.join(); }
      }
    } const join_guard{control, stop_src, runner};

    ASSERT_TRUE(control->wait_for_holds(1U, 5000ms));
    auto const t0 = std::chrono::steady_clock::now();
    stop_src.request_stop();
    runner.join();
    auto const elapsed = std::chrono::steady_clock::now() - t0;

    EXPECT_TRUE(done.load());
    EXPECT_TRUE(outcome.stopped()) << outcome.what();
    EXPECT_LT(elapsed, 3000ms);
  }
}

TEST_F(HttpHostReadTest, context_close_drains_inflight_held_get_cleanly)
{
  auto const data = make_pattern(32 * 1024);

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard guard{control};

    kt::range_fault_policy fault;
    fault.body.chunk_bytes      = 2048;
    fault.body.hold_after_bytes = 2048;
    fault.body.control          = control;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options(1, mode))};
    kx::OpenOptions open_opts;
    open_opts.known_size = data.size();
    auto const obj       = ctx.open(server.endpoint() + "/drain/held.bin", open_opts);

    std::vector<std::uint8_t> out(16384, 0U);
    std::vector<std::uint8_t> post_close_buf(1024, 0U);
    auto precreated_sender =
      ctx.read(obj, kx::ReadSlice{{0, post_close_buf.size()}, post_close_buf.data()});

    kt::Outcome<std::size_t> outcome;
    std::thread runner{
      [&] { outcome = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()})); }};
    struct JoinGuard {
      std::shared_ptr<kt::range_response_control>& ctl;
      std::thread& th;
      ~JoinGuard() noexcept
      {
        if (ctl != nullptr) { ctl->release_all(); }
        if (th.joinable()) { th.join(); }
      }
    } const join_guard{control, runner};

    ASSERT_TRUE(control->wait_for_holds(1U, 5000ms));
    auto const close_res = kt::wait_for(ctx.close());
    EXPECT_TRUE(close_res.succeeded());
    runner.join();
    EXPECT_TRUE(outcome.stopped()) << outcome.what();

    // Post-close remote lifecycle checks: idempotent close(), open()/read()/batch_read() reject
    // synchronously with std::logic_error, and a pre-created sender stops with zero GETs.
    auto const second_close = kt::wait_for(ctx.close());
    EXPECT_TRUE(second_close.succeeded());

    auto const gets_after_close = server.get_count();
    auto const precreated_res   = kt::wait_for(std::move(precreated_sender));
    EXPECT_TRUE(precreated_res.stopped()) << precreated_res.what();
    EXPECT_EQ(server.get_count(), gets_after_close);

    EXPECT_THROW((void)ctx.open(server.endpoint() + "/drain/after-head.bin"), std::logic_error);
    EXPECT_THROW((void)ctx.open(server.endpoint() + "/drain/after-known.bin", open_opts),
                 std::logic_error);
    EXPECT_THROW(
      (void)ctx.read(obj, kx::ReadSlice{{0, post_close_buf.size()}, post_close_buf.data()}),
      std::logic_error);
    std::array<kx::ReadSlice, 1> single_slice{
      {{{0, post_close_buf.size()}, post_close_buf.data()}}};
    EXPECT_THROW((void)ctx.batch_read(obj, single_slice), std::logic_error);
  }
}

TEST_F(HttpHostReadTest, reactor_worker_callback_allows_zero_rtt_open_and_rejects_blocking_open)
{
  auto const data = make_pattern(8192);
  kt::loopback_range_server server{data};

  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  auto const url       = server.endpoint() + "/reentry/data.bin";
  auto const obj       = ctx.open(url, open_opts);

  struct ReentryProbe {
    kx::IoContext* ctx{nullptr};
    std::string url;
    std::size_t size{0};
    std::atomic<bool> zero_rtt_succeeded{false};
    std::atomic<bool> blocking_threw_logic_error{false};
    static void invoke(std::span<kx::ReadyChunk const>, void* ud) noexcept
    {
      auto* const self = static_cast<ReentryProbe*>(ud);
      // P1-5: 0-RTT open with `known_size` must SUCCEED from inside a reactor worker callback.
      try {
        kx::OpenOptions zero_rtt;
        zero_rtt.known_size = self->size;
        zero_rtt.etag       = "\"worker-zero-rtt\"";
        auto const nested   = self->ctx->open(self->url, zero_rtt);
        if (nested.size() == self->size && nested.etag() == "\"worker-zero-rtt\"") {
          self->zero_rtt_succeeded.store(true, std::memory_order_release);
        }
      } catch (...) {
      }
      // Blocking open without `known_size` must throw `std::logic_error`.
      try {
        (void)self->ctx->open(self->url);
      } catch (std::logic_error const&) {
        self->blocking_threw_logic_error.store(true, std::memory_order_release);
      } catch (...) {
      }
    }
  };
  ReentryProbe probe{&ctx, url, data.size(), false, false};

  std::vector<std::uint8_t> out(4096, 0U);
  std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
  kx::ReadyChunkCallback cb{&ReentryProbe::invoke, &probe};

  auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, cb));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_TRUE(probe.zero_rtt_succeeded.load(std::memory_order_acquire));
  EXPECT_TRUE(probe.blocking_threw_logic_error.load(std::memory_order_acquire));
  EXPECT_EQ(server.head_count(), 0U);
}

TEST_F(HttpHostReadTest, remote_object_footer_stash_accessors)
{
  auto const data = make_pattern(16384, 0x88U);
  auto stash      = std::make_shared<std::vector<std::uint8_t>>(data.end() - 4096, data.end());
  auto binding = http::make_direct_http_binding("http://127.0.0.1:8080/stash/file.parquet", {}, {});
  auto remote  = http::RemoteObjectImpl::make_direct("http://127.0.0.1:8080/stash/file.parquet",
                                                    std::move(binding),
                                                    data.size(),
                                                    "\"stash-etag\"",
                                                     {},
                                                     {},
                                                    /*dynamic_url_auth=*/false,
                                                    stash,
                                                    std::span<std::uint8_t const>{*stash},
                                                    data.size() - 4096U);
  ASSERT_NE(remote, nullptr);
  EXPECT_EQ(remote->retained_bytes(), 4096U);
  EXPECT_EQ(remote->stash_offset(), data.size() - 4096U);
  EXPECT_EQ(remote->stash_bytes().size(), 4096U);
  EXPECT_TRUE(remote->host_read_is_local(data.size() - 4096U, 4096U));
  EXPECT_TRUE(remote->host_read_is_local(data.size() - 1024U, 512U));
  EXPECT_FALSE(remote->host_read_is_local(data.size() - 4097U, 1024U));
  EXPECT_FALSE(remote->host_read_is_local(data.size() - 1024U, 2048U));
}

// -------------------------------------------------------------------------------------------------
// 8. C1/C3/C4, 3-level header merge, direct-URL binding, stalled 412, alternating 403/503,
//    duplicate chunk IDs, contiguous multi-segment callback, priority, and user-space TLS

TEST_F(HttpHostReadTest, remote_write_flush_enotsup_and_enable_local_false_option_guards)
{
  // C3: enable_local == false rejects top-level host_staging and non-empty reactor_groups.
  {
    auto opts                      = make_remote_only_options(make_loopback_http_options());
    opts.host_staging.budget_bytes = std::size_t{64} << 20;
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }
  {
    auto opts = make_remote_only_options(make_loopback_http_options());
    opts.reactor_groups.push_back(kx::ReactorGroup{0});
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }

  auto const data = make_pattern(4096);
  kt::loopback_range_server server{data};
  kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
  kx::OpenOptions known;
  known.known_size = data.size();
  auto const obj   = ctx.open(server.endpoint() + "/ro/file.bin", known);

  // C4: write() and flush() on REMOTE_OBJECT throw ENOTSUP synchronously.
  std::vector<std::uint8_t> buf(64, 0U);
  kx::WriteSlice ws{{0, buf.size()}, buf.data()};
  EXPECT_TRUE(kt::throws_system_error([&] { (void)ctx.write(obj, ws); }, std::errc::not_supported));
  EXPECT_TRUE(kt::throws_system_error([&] { (void)ctx.flush(obj); }, std::errc::not_supported));

  // C1: AUTO, BUFFERED, PREFER all succeed on remote objects; REQUIRE fails with ENOTSUP.
  for (auto const policy :
       {kx::DirectIoPolicy::AUTO, kx::DirectIoPolicy::BUFFERED, kx::DirectIoPolicy::PREFER}) {
    kx::ReadOptions ro;
    ro.direct_io   = policy;
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, buf.size()}, buf.data()}, ro));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(buf.data(), data.data(), buf.size()), 0);
  }
}

TEST_F(HttpHostReadTest, header_validation_and_direct_url_binding_reject_with_zero_wire_bytes)
{
  auto const data = make_pattern(16384);
  kt::loopback_range_server server{data};

  // Controlled header in static OpenOptions::headers -> rejected synchronously before any wire I/O.
  {
    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions bad_hdr;
    bad_hdr.known_size = data.size();
    bad_hdr.headers    = {kx::HttpHeader{"Range", "bytes=0-10"}};
    EXPECT_THROW((void)ctx.open(server.endpoint() + "/hdr/a.bin", bad_hdr), std::invalid_argument);
    EXPECT_EQ(server.get_count(), 0U);
    EXPECT_EQ(server.head_count(), 0U);
  }

  // S3 static header blacklist rejects Authorization in default_headers / OpenOptions::headers.
  {
    kx::S3Credentials const creds{"AKIAIOSFODNN7EXAMPLE", "secret", ""};
    auto http_opts = make_loopback_http_options();
    http_opts.authorizer =
      std::make_shared<kx::SigV4HeaderAuthorizer>(creds, "us-east-1", server.endpoint());
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    kx::OpenOptions bad_s3_hdr;
    bad_s3_hdr.known_size = data.size();
    bad_s3_hdr.headers    = {kx::HttpHeader{"Authorization", "Bearer bogus"}};
    EXPECT_THROW((void)ctx.open("s3://bucket/key.bin", bad_s3_hdr), std::invalid_argument);
  }

  // Runtime direct-URL binding: tampered origin, scheme, path, Host, or controlled dynamic header
  // throws CredentialError with ZERO wire bytes sent!
  struct TamperingAuthorizer final : public kx::RequestAuthorizer {
    std::string override_url;
    std::vector<kx::HttpHeader> override_headers;
    [[nodiscard]] bool handles_url_auth() const noexcept override { return true; }
    [[nodiscard]] kx::AuthorizedRequest authorize_url(std::string_view url,
                                                      kx::HttpMethod,
                                                      std::chrono::seconds) override
    {
      kx::AuthorizedRequest req;
      req.url     = override_url.empty() ? std::string{url} : override_url;
      req.headers = override_headers;
      return req;
    }
  };

  auto const good_url    = server.endpoint() + "/tenant/data.bin";
  auto const test_tamper = [&](std::string bad_url, std::vector<kx::HttpHeader> bad_headers) {
    auto const gets_before = server.get_count();
    auto auth              = std::make_shared<TamperingAuthorizer>();
    auth->override_url     = std::move(bad_url);
    auth->override_headers = std::move(bad_headers);
    auto http_opts         = make_loopback_http_options();
    http_opts.authorizer   = auth;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(good_url, known);
    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(is_error(res));
    EXPECT_THROW(std::rethrow_exception(res.error), kx::CredentialError);
    EXPECT_EQ(server.get_count(), gets_before);
  };

  // Cross-origin redirect.
  test_tamper("http://127.0.0.1:1/tenant/data.bin", {});
  // Path drift.
  test_tamper(server.endpoint() + "/other/data.bin", {});
  // Tampered Host header.
  test_tamper({}, {kx::HttpHeader{"Host", "evil.example.com"}});
  // Controlled dynamic Range header.
  test_tamper({}, {kx::HttpHeader{"Range", "bytes=0-1"}});

  // Multi-segment direct-URL dynamic `authorize_url()` rotation failing BEFORE segment 2:
  // segment 1 succeeds with valid token v1, segment 2's rotated authorization tampers with
  // origin / Host / controlled header (or throws) -> CredentialError with exact 1 GET on the wire,
  // untouched sentinel bytes in segment 2, and zero `on_chunk_ready` for chunk 2.
  struct RotatingSegment2TamperAuthorizer final : public kx::RequestAuthorizer {
    std::string seg2_url;
    std::vector<kx::HttpHeader> seg2_headers;
    bool seg2_throw{false};
    std::atomic<std::size_t> calls{0};

    [[nodiscard]] bool handles_url_auth() const noexcept override { return true; }
    [[nodiscard]] kx::AuthorizedRequest authorize_url(std::string_view url,
                                                      kx::HttpMethod,
                                                      std::chrono::seconds) override
    {
      auto const call = calls.fetch_add(1U, std::memory_order_acq_rel);
      kx::AuthorizedRequest req;
      if (call == 0U) {
        req.url = std::string{url} + "?token=v1";
        return req;
      }
      if (seg2_throw) { throw kx::CredentialError("kvikio-test: rotated token refresh failed"); }
      req.url     = seg2_url.empty() ? std::string{url} : seg2_url;
      req.headers = seg2_headers;
      return req;
    }
  };

  auto const run_seg2_tamper =
    [&](std::string bad_url, std::vector<kx::HttpHeader> bad_headers, bool should_throw) {
      auto const seg2_data = make_pattern(16 * 1024, 0x3DU);
      kt::loopback_range_server seg2_srv{seg2_data};
      auto auth          = std::make_shared<RotatingSegment2TamperAuthorizer>();
      auth->seg2_url     = std::move(bad_url);
      auth->seg2_headers = std::move(bad_headers);
      auth->seg2_throw   = should_throw;

      auto http_opts = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL, 8 * 1024, 1);
      http_opts.max_connections = 1;
      http_opts.authorizer      = auth;
      kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

      kx::OpenOptions known;
      known.known_size = seg2_data.size();
      auto const obj   = ctx.open(seg2_srv.endpoint() + "/tenant/seg2.bin", known);

      std::vector<std::uint8_t> chunk0(8 * 1024, 0U);
      std::vector<std::uint8_t> chunk1(8 * 1024, 0xA5U);
      std::array<kx::HostChunk, 2> chunks{{
        {{0, chunk0.size()}, chunk0.data(), 101U},
        {{8 * 1024, chunk1.size()}, chunk1.data(), 202U},
      }};
      kx::ReadSlice slice;
      slice.range       = {0, seg2_data.size()};
      slice.host_chunks = chunks;
      std::array<kx::ReadSlice, 1> slices{{slice}};
      ReadyChunkCollector collector{seg2_data};
      auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
      ASSERT_TRUE(is_error(res));
      EXPECT_THROW(std::rethrow_exception(res.error), kx::CredentialError);
      EXPECT_EQ(auth->calls.load(std::memory_order_acquire), 2U);
      EXPECT_EQ(seg2_srv.get_count(), 1U);
      EXPECT_TRUE(
        std::all_of(chunk1.begin(), chunk1.end(), [](std::uint8_t b) { return b == 0xA5U; }));
      for (auto const& ev : collector.events()) {
        EXPECT_NE(ev.id, 202U);
        EXPECT_TRUE(ev.bytes_match);
      }
    };

  run_seg2_tamper("http://127.0.0.1:1/tenant/seg2.bin", {}, false);
  run_seg2_tamper({}, {kx::HttpHeader{"Host", "evil.example.com"}}, false);
  run_seg2_tamper({}, {kx::HttpHeader{"Range", "bytes=0-1"}}, false);
  run_seg2_tamper({}, {}, true);

  // Presigned query string redacted in ObjectChangedError::what() while object_path() is exact.
  {
    kt::range_fault_policy fault;
    fault.successful_get_etag = "\"v2\"";
    kt::loopback_range_server err_srv{data, fault};
    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    auto const secret_url = err_srv.endpoint() + "/presigned/obj.bin?X-Amz-Signature=TOPSECRET123";
    kx::OpenOptions known;
    known.known_size = data.size();
    known.etag       = "\"v1\"";
    auto const obj   = ctx.open(secret_url, known);
    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(is_error(res));
    try {
      std::rethrow_exception(res.error);
      FAIL() << "expected ObjectChangedError";
    } catch (kx::ObjectChangedError const& e) {
      EXPECT_EQ(e.object_path(), secret_url);
      EXPECT_EQ(std::string_view{e.what()}.find("TOPSECRET123"), std::string_view::npos);
    }
  }
}

TEST_F(HttpHostReadTest, truncated_body_does_not_retry_a_changed_version)
{
  for (auto const* head : {"206 Partial Content\r\nContent-Range: bytes 0-7/16\r\nETag: \"v2\"",
                           "206 Partial Content\r\nContent-Range: bytes 0-7/32\r\nETag: \"v1\"",
                           "200 OK\r\nETag: \"v1\""}) {
    RawTcpServer server{
      [head](int fd, std::string const&, std::size_t, std::size_t, std::atomic<bool> const&) {
        RawTcpServer::send_all(
          fd,
          std::string{"HTTP/1.1 "} + head + "\r\nContent-Length: 8\r\nConnection: close\r\n\r\nab");
        return false;
      }};
    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions known;
    known.known_size = 16;
    known.etag       = "\"v1\"";
    auto const obj   = ctx.open(server.endpoint() + "/changed", known);
    std::array<char, 8> buffer{};
    std::array<kx::ReadSlice, 1> slices{{{{0, buffer.size()}, buffer.data()}}};
    auto const data = make_pattern(16);
    ReadyChunkCollector collector{data};
    auto const result = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    ASSERT_TRUE(is_error(result));
    if (std::string_view{head}.starts_with("206")) {
      EXPECT_THROW(std::rethrow_exception(result.error), kx::ObjectChangedError);
    } else {
      EXPECT_EQ(error_code_of(result.error), http::make_error_code(http::errc::range_ignored));
    }
    EXPECT_EQ(server.requests_seen(), 1U);
    EXPECT_EQ(collector.count(), 0U);
  }
}

TEST_F(HttpHostReadTest, close_preserves_terminal_404_with_pending_body)
{
  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    constexpr std::string_view head = "HTTP/1.1 404 Not Found\r\nContent-Length: 1\r\n\r\n";
    RawTcpServer server{
      [head](int fd, std::string const&, std::size_t, std::size_t, std::atomic<bool> const& stop) {
        RawTcpServer::send_all(fd, head);
        while (!stop.load()) {
          std::this_thread::sleep_for(1ms);
        }
        return false;
      }};
    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options(1, mode))};
    kx::OpenOptions known;
    known.known_size = 4096;
    auto const obj   = ctx.open(server.endpoint() + "/held", known);
    std::array<char, 128> buffer{};
    auto op = kt::start(ctx.read(obj, kx::ReadSlice{{0, buffer.size()}, buffer.data()}));
    auto const deadline = std::chrono::steady_clock::now() + 3s;
    while (ctx.http_stats().recv_scratch_bytes < head.size() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(1ms);
    }
    bool const received = ctx.http_stats().recv_scratch_bytes == head.size();
    EXPECT_FALSE(op.done());
    EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
    ASSERT_TRUE(received);
    auto const result = op.wait(2s);
    expect_http_status(result, 404U);
    EXPECT_EQ(server.requests_seen(), 1U);
  }
}

TEST_F(HttpHostReadTest, stalled_412_error_body_fails_immediately_in_one_get)
{
  // RAII raw TCP server that sends HTTP/1.1 412 with Content-Length: 1 and stalls (never sends
  // the 1-byte error body), verifying uring_transport + HttpReactor produce ObjectChangedError
  // after exactly 1 GET (never retried as a timeout).
  std::string const observed = "\"" + std::string(1500, 'z') + "\"";
  RawTcpServer server{
    [&observed](
      int cfd, std::string const&, std::size_t, std::size_t, std::atomic<bool> const& stop_flag) {
      std::string const resp =
        "HTTP/1.1 412 Precondition Failed\r\n"
        "Content-Length: 1\r\n"
        "ETag: " +
        observed +
        "\r\n"
        "\r\n";
      RawTcpServer::send_all(cfd, resp);
      while (!stop_flag.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(10ms);
      }
      return false;
    }};

  auto http_opts               = make_loopback_http_options();
  http_opts.request_timeout_s  = 1;
  http_opts.stall_time_s       = 0;
  http_opts.max_retry_attempts = 4;
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
  auto const url = server.endpoint() + "/stalled/412.bin";
  kx::OpenOptions known;
  known.known_size = 4096;
  known.etag       = "\"v1\"";
  auto const obj   = ctx.open(url, known);

  std::vector<std::uint8_t> out(1024, 0U);
  auto op        = kt::start(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
  auto const res = op.wait(2s);
  if (!op.done()) {
    (void)kt::wait_for(ctx.close());
    FAIL() << "412 blocked on the error body";
  }
  ASSERT_TRUE(is_error(res));
  try {
    std::rethrow_exception(res.error);
    FAIL() << "expected ObjectChangedError";
  } catch (kx::ObjectChangedError const& e) {
    EXPECT_EQ(e.object_path(), url);
    EXPECT_EQ(e.expected_tag(), "\"v1\"");
    EXPECT_EQ(e.observed_tag(), observed);
  }
  EXPECT_EQ(server.requests_seen(), 1U);
}

TEST_F(HttpHostReadTest, alternating_403_and_503_strictly_bounded_by_retry_caps)
{
  auto const data = make_pattern(8192);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  scripts["alt-total.bin"].gets = {
    make_scripted(403),
    make_scripted(503),
    make_scripted(403),
    make_scripted(503),
    make_scripted(403),
  };
  scripts["alt-auth.bin"].gets = {
    make_scripted(403),
    make_scripted(503),
    make_scripted(403),
    make_scripted(503),
  };
  kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

  // Case 1: unified total cap `max_retry_attempts == 4` fires on 4th attempt (503 -> throttled).
  {
    auto auth                         = std::make_shared<RefreshingUrlAuthorizer>(true);
    auto http_opts                    = make_loopback_http_options();
    http_opts.authorizer              = auth;
    http_opts.max_retry_attempts      = 4;
    http_opts.max_auth_retry_attempts = 3;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/bucket/alt-total.bin", known);

    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    expect_http_errc(res, http::errc::throttled);
    EXPECT_EQ(server.get_count("alt-total.bin"), 4U);
    EXPECT_EQ(auth->_authorize_calls.load(), 4U);
  }

  // Case 2: auth sub-cap `max_auth_retry_attempts == 2` fires before `max_retry_attempts == 5`
  // (403 -> 503 -> 403 => 3 GETs, CredentialError).
  {
    auto auth                         = std::make_shared<RefreshingUrlAuthorizer>(true);
    auto http_opts                    = make_loopback_http_options();
    http_opts.authorizer              = auth;
    http_opts.max_retry_attempts      = 5;
    http_opts.max_auth_retry_attempts = 2;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/bucket/alt-auth.bin", known);

    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(is_error(res));
    EXPECT_THROW(std::rethrow_exception(res.error), kx::CredentialError);
    EXPECT_EQ(server.get_count("alt-auth.bin"), 3U);
    EXPECT_EQ(auth->_authorize_calls.load(), 3U);
  }
}

TEST_F(HttpHostReadTest, duplicate_chunk_ids_contiguous_multi_segment_callback_and_userspace_tls)
{
  auto const data = make_pattern(96 * 1024, 0x6EU);
  kt::tls::ca_file ca;
  kt::loopback_tls tls_cfg{.enabled = true, .ctx = nullptr};
  kt::loopback_range_server server{data, {}, {}, {}, tls_cfg};

  // Explicitly force user-space TLS (`KtlsMode::DISABLE`) with 32 KiB max_segment_bytes.
  auto http_opts = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL, 32 * 1024, 1, ca.path());
  http_opts.tls.ktls = kx::KtlsMode::DISABLE;
  kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

  kx::OpenOptions open_opts;
  open_opts.known_size = data.size();
  auto const obj       = ctx.open(server.endpoint() + "/tls/multi.bin", open_opts);

  // Slice 0: contiguous 96 KiB buffer (> max_segment_bytes -> 3 physical segments), id = 77.
  // Slice 1: scatter with DUPLICATE caller chunk IDs (both id = 77!).
  std::vector<std::uint8_t> contig(data.size(), 0U);
  std::vector<std::uint8_t> sc0(24 * 1024, 0U);
  std::vector<std::uint8_t> sc1(24 * 1024, 0U);
  std::array<kx::HostChunk, 2> chunks{{
    {{0, sc0.size()}, sc0.data(), 77U},
    {{sc0.size(), sc1.size()}, sc1.data(), 77U},
  }};

  std::array<kx::ReadSlice, 2> slices{};
  slices[0].range       = {0, contig.size()};
  slices[0].host_buffer = contig.data();
  slices[0].id          = 77U;
  slices[1].range       = {0, sc0.size() + sc1.size()};
  slices[1].host_chunks = chunks;

  ReadyChunkCollector collector{data};
  kx::ReadOptions ro;
  ro.priority    = kx::IoPriority::HIGH;
  auto const res = kt::wait_for(ctx.batch_read(obj, slices, ro, collector.callback()));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(*res.value, contig.size() + sc0.size() + sc1.size());

  // Exactly 3 notifications: 1 for contiguous slice 0 (after all 3 segments!) + 2 for slice 1
  // chunks.
  auto const events = collector.events();
  ASSERT_EQ(events.size(), 3U);
  for (auto const& ev : events) {
    EXPECT_EQ(ev.id, 77U);
    EXPECT_TRUE(ev.bytes_match);
  }
  EXPECT_EQ(contig, data);

  auto const st = get_http_stats(ctx);
  EXPECT_GE(st.userspace_tls_sessions, 1U);
  EXPECT_EQ(st.ktls_sessions, 0U);
}

// -------------------------------------------------------------------------------------------------
// 9. Round 1 regressions: P1-1..P1-6, P2-1..P2-3, saturated wakeups, 3-level headers, retries

TEST_F(HttpHostReadTest, control_plane_head_401_and_403_fail_in_one_head_without_credential_error)
{
  auto const data = make_pattern(4096);
  kx::S3Credentials const creds{
    "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", ""};

  for (int const status : {401, 403}) {
    // Direct URL with `handles_url_auth() == true`: HEAD must NOT auth-retry or throw
    // CredentialError; it surfaces HTTP 401/403 immediately in 1 HEAD.
    {
      kt::range_fault_policy fault;
      fault.fail_all_heads   = true;
      fault.head_fail_status = status;
      kt::loopback_range_server server{data, fault};

      auto auth                         = std::make_shared<RefreshingUrlAuthorizer>(true);
      auto http_opts                    = make_loopback_http_options();
      http_opts.authorizer              = auth;
      http_opts.max_auth_retry_attempts = 3;
      http_opts.max_retry_attempts      = 4;
      kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

      try {
        (void)ctx.open(server.endpoint() + "/auth/direct.bin");
        FAIL() << "expected std::system_error for HEAD HTTP " << status;
      } catch (kx::CredentialError const& e) {
        FAIL() << "control-plane HEAD must not rewrite HTTP " << status
               << " into CredentialError: " << e.what();
      } catch (std::system_error const& e) {
        EXPECT_EQ(e.code(), http::make_http_error(static_cast<unsigned>(status))) << e.what();
      }
      EXPECT_EQ(server.head_count(), 1U);
      EXPECT_EQ(auth->_authorize_calls.load(), 1U);
      ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
      auto const st = get_http_stats(ctx);
      EXPECT_EQ(st.auth_retries, 0U);
      EXPECT_EQ(st.retries, 0U);
      EXPECT_EQ(st.failures, 1U);
    }

    // S3 URI with SigV4 authorizer: HEAD returning 401/403 also fails in 1 HEAD with HTTP error.
    {
      kt::range_fault_policy fault;
      fault.fail_all_heads   = true;
      fault.head_fail_status = status;
      kt::loopback_range_server server{data, fault};

      auto http_opts = make_loopback_http_options();
      http_opts.authorizer =
        std::make_shared<kx::SigV4HeaderAuthorizer>(creds, "us-east-1", server.endpoint());
      http_opts.max_auth_retry_attempts = 3;
      http_opts.max_retry_attempts      = 4;
      kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

      try {
        (void)ctx.open("s3://test-bucket/auth/s3.bin");
        FAIL() << "expected std::system_error for S3 HEAD HTTP " << status;
      } catch (kx::CredentialError const& e) {
        FAIL() << "S3 control-plane HEAD must not rewrite HTTP " << status
               << " into CredentialError: " << e.what();
      } catch (std::system_error const& e) {
        EXPECT_EQ(e.code(), http::make_http_error(static_cast<unsigned>(status))) << e.what();
      }
      EXPECT_EQ(server.head_count(), 1U);
      ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
      auto const st = get_http_stats(ctx);
      EXPECT_EQ(st.auth_retries, 0U);
      EXPECT_EQ(st.retries, 0U);
      EXPECT_EQ(st.failures, 1U);
    }
  }
}

TEST_F(HttpHostReadTest,
       data_plane_get_ignores_request_timeout_while_streaming_and_uses_stall_check)
{
  // P1-2: Data-plane GET uses ONLY stall detection, NOT fixed wall-clock `request_timeout_s`.
  {
    auto const data = make_pattern(64 * 1024, 0xA5U);
    kt::range_fault_policy fault;
    fault.body.chunk_bytes = 4096;
    fault.body.chunk_delay = 85ms;  // 16 chunks => ~1.3s steady stream (> request_timeout_s = 1)
    kt::loopback_range_server server{data, fault};

    auto http_opts                    = make_loopback_http_options();
    http_opts.request_timeout_s       = 1;
    http_opts.stall_time_s            = 5;
    http_opts.stall_speed_limit_bytes = 1024;
    http_opts.max_retry_attempts      = 1;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/stream/slow-healthy.bin", known);

    std::vector<std::uint8_t> out(data.size(), 0U);
    auto const t0  = std::chrono::steady_clock::now();
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    auto const dt  = std::chrono::steady_clock::now() - t0;
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(*res.value, data.size());
    EXPECT_EQ(out, data);
    EXPECT_EQ(server.get_count(), 1U);
    EXPECT_GE(dt, 1100ms);
  }

  // Stall detector DOES terminate a genuinely stalled data GET promptly.
  {
    auto const data = make_pattern(32 * 1024, 0x5AU);
    auto control    = std::make_shared<kt::range_response_control>();
    kt::response_release_guard guard{control};

    kt::range_fault_policy fault;
    fault.body.chunk_bytes      = 2048;
    fault.body.hold_after_bytes = 2048;
    fault.body.control          = control;
    kt::loopback_range_server server{data, fault};

    auto http_opts                    = make_loopback_http_options();
    http_opts.request_timeout_s       = 30;
    http_opts.stall_time_s            = 1;
    http_opts.stall_speed_limit_bytes = 64 * 1024;
    http_opts.max_retry_attempts      = 1;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/stream/stalled.bin", known);

    std::vector<std::uint8_t> out(16384, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    expect_http_errc(res, http::errc::retries_exhausted);
    EXPECT_EQ(server.get_count(), 1U);
    auto const st = get_http_stats(ctx);
    EXPECT_GE(st.stalls, 1U);
  }
}

TEST_F(HttpHostReadTest, http_host_staging_planner_and_cross_pool_overlap_validation)
{
  alignas(4096) std::array<std::uint8_t, 16384> ext_mem{};

  // 1. Budget-backed HTTP-only planner floors per-reactor budget to whole blocks (`0` CUDA calls).
  {
    kx::IoContextOptions opts;
    opts.enable_local                    = false;
    opts.http                            = make_loopback_http_options(/*num_reactors=*/2);
    opts.http->host_staging.block_bytes  = std::size_t{1} << 20;
    opts.http->host_staging.budget_bytes = (std::size_t{2} << 20) + 8192U;
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), std::size_t{4} << 20);
  }

  // 2. Hybrid local + HTTP planner sums both independent pools cleanly.
  {
    kx::IoContextOptions opts;
    opts.enable_local                    = true;
    opts.io_uring.num_reactors           = 2;
    opts.host_staging.block_bytes        = std::size_t{1} << 20;
    opts.host_staging.budget_bytes       = std::size_t{1} << 20;
    opts.http                            = make_loopback_http_options(/*num_reactors=*/3);
    opts.http->host_staging.block_bytes  = std::size_t{1} << 20;
    opts.http->host_staging.budget_bytes = std::size_t{2} << 20;
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), std::size_t{8} << 20);
  }

  // 3. `0 < budget_bytes < block_bytes` on `http->host_staging` throws `std::invalid_argument`.
  {
    kx::IoContextOptions opts;
    opts.enable_local                    = false;
    opts.http                            = make_loopback_http_options(/*num_reactors=*/1);
    opts.http->host_staging.block_bytes  = std::size_t{1} << 20;
    opts.http->host_staging.budget_bytes = 4096U;
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }

  // 4. Disjoint external blocks across local and HTTP pools validate cleanly in planner;
  //    overlapping intervals across local and HTTP pools throw `std::invalid_argument`.
  {
    kx::IoContextOptions opts;
    opts.enable_local                   = true;
    opts.io_uring.num_reactors          = 1;
    opts.host_staging.block_bytes       = 4096U;
    opts.host_staging.blocks            = {ext_mem.data()};
    opts.http                           = make_loopback_http_options(/*num_reactors=*/2);
    opts.http->host_staging.block_bytes = 4096U;
    opts.http->host_staging.blocks      = {ext_mem.data() + 4096U, ext_mem.data() + 8192U};
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 12288U);

    // Same block aliased across local and HTTP pools must be rejected.
    opts.http->host_staging.blocks = {ext_mem.data(), ext_mem.data() + 8192U};
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);

    // Partial byte-range overlap across different block sizes must also be rejected.
    opts.host_staging.block_bytes       = 8192U;
    opts.host_staging.blocks            = {ext_mem.data()};
    opts.http->host_staging.block_bytes = 4096U;
    opts.http->host_staging.blocks      = {ext_mem.data() + 4096U, ext_mem.data() + 8192U};
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
  }

  // 5. Hybrid `reactor_groups[i].host_staging` + `http->host_staging` planner sum and external
  //    block overlap rejection.
  {
    alignas(4096) std::array<std::uint8_t, 32768> grp_mem{};

    // (a) Disjoint external blocks across 2 local ReactorGroups and HTTP pool sum cleanly.
    kx::IoContextOptions opts;
    opts.enable_local = true;
    kx::ReactorGroup g0{0};
    g0.num_read_reactors         = 1;
    g0.host_staging              = kx::HostStagingOptions{};
    g0.host_staging->block_bytes = 4096U;
    g0.host_staging->blocks      = {grp_mem.data()};

    kx::ReactorGroup g1{1};
    g1.num_read_reactors         = 1;
    g1.host_staging              = kx::HostStagingOptions{};
    g1.host_staging->block_bytes = 8192U;
    g1.host_staging->blocks      = {grp_mem.data() + 4096U};

    opts.reactor_groups                 = {g0, g1};
    opts.http                           = make_loopback_http_options(/*num_reactors=*/2);
    opts.http->host_staging.block_bytes = 4096U;
    opts.http->host_staging.blocks      = {grp_mem.data() + 12288U, grp_mem.data() + 16384U};
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 20480U);

    // (b) Exact block aliasing between `reactor_groups[0].host_staging` and `http->host_staging`.
    opts.http->host_staging.blocks = {grp_mem.data(), grp_mem.data() + 16384U};
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);

    // (c) Partial byte-range overlap between `reactor_groups[1].host_staging` ([4096, 12288))
    //     and `http->host_staging` ([8192, 12288)).
    opts.http->host_staging.blocks = {grp_mem.data() + 8192U, grp_mem.data() + 16384U};
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);

    // (d) Budget-backed hybrid `reactor_groups` + `http->host_staging` planner sum.
    kx::IoContextOptions budget_opts;
    budget_opts.enable_local = true;
    kx::ReactorGroup bg0{0};
    bg0.num_read_reactors          = 2;
    bg0.host_staging               = kx::HostStagingOptions{};
    bg0.host_staging->block_bytes  = std::size_t{1} << 20;
    bg0.host_staging->budget_bytes = std::size_t{1} << 20;  // 2 * 1 MiB = 2 MiB
    kx::ReactorGroup bg1{1};
    bg1.num_read_reactors                       = 1;
    bg1.num_write_reactors                      = 1;
    bg1.host_staging                            = kx::HostStagingOptions{};
    bg1.host_staging->block_bytes               = std::size_t{1} << 20;
    bg1.host_staging->budget_bytes              = std::size_t{2} << 20;  // 2 * 2 MiB = 4 MiB
    budget_opts.reactor_groups                  = {bg0, bg1};
    budget_opts.http                            = make_loopback_http_options(/*num_reactors=*/3);
    budget_opts.http->host_staging.block_bytes  = std::size_t{1} << 20;
    budget_opts.http->host_staging.budget_bytes = (std::size_t{1} << 20) + 4096U;  // 3 * 1 MiB
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(budget_opts), std::size_t{9} << 20);
  }

  // 6. Empty HTTP host_staging succeeds for both `enable_local = false/true` with 0 CUDA calls.
  for (bool const enable_local : {false, true}) {
    kx::IoContextOptions opts;
    opts.enable_local          = enable_local;
    opts.io_uring.num_reactors = 1;
    opts.http                  = make_loopback_http_options();
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 0U);
    kx::IoContext ctx{opts};
    EXPECT_EQ(ctx.host_staging_bytes(), 0U);
  }
}

TEST_F(HttpHostReadTest, partial_content_206_mismatched_content_length_and_duplicate_content_range)
{
  auto const data = make_pattern(16384, 0x33U);

  // P1-6a/b: either direction of a Content-Length mismatch fails without retry or credit.
  for (std::size_t const length : {8192U, 2048U}) {
    SCOPED_TRACE(length);
    RawTcpServer server{
      [&](int cfd, std::string const&, std::size_t, std::size_t, std::atomic<bool> const&) {
        std::string const resp =
          "HTTP/1.1 206 Partial Content\r\n"
          "Content-Range: bytes 0-4095/16384\r\n"
          "Content-Length: " +
          std::to_string(length) +
          "\r\n"
          "Connection: close\r\n\r\n";
        RawTcpServer::send_all(cfd, resp);
        RawTcpServer::send_all(
          cfd, std::string_view{reinterpret_cast<char const*>(data.data()), length});
        return false;
      }};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/len/mismatch.bin", known);

    std::vector<std::uint8_t> out(4096, 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    expect_http_errc(res, http::errc::http_length_mismatch);
    EXPECT_EQ(server.requests_seen(), 1U);
    EXPECT_EQ(collector.count(), 0U);
    EXPECT_EQ(get_http_stats(ctx).retries, 0U);
  }

  // Test P2-4: 206 with conflicting duplicate Content-Range headers fails immediately in 1 GET
  // with `http_bad_message` and 0 callbacks.
  {
    RawTcpServer server{
      [&](int cfd, std::string const&, std::size_t, std::size_t, std::atomic<bool> const&) {
        std::string const resp =
          "HTTP/1.1 206 Partial Content\r\n"
          "Content-Range: bytes 0-4095/16384\r\n"
          "Content-Range: bytes 0-2047/16384\r\n"
          "Content-Length: 4096\r\n"
          "Connection: close\r\n\r\n";
        RawTcpServer::send_all(cfd, resp);
        RawTcpServer::send_all(cfd,
                               std::string_view{reinterpret_cast<char const*>(data.data()), 4096});
        return false;
      }};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/cr/dup-conflict.bin", known);

    std::vector<std::uint8_t> out(4096, 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    expect_http_errc(res, http::errc::http_bad_message);
    EXPECT_EQ(server.requests_seen(), 1U);
    EXPECT_EQ(collector.count(), 0U);
  }
}

TEST_F(HttpHostReadTest, synchronous_signer_failures_yield_to_reactor_polling)
{
  struct FailingSigner final : kx::RequestAuthorizer {
    std::function<void()> before_failure;
    kx::AuthorizedRequest authorize_url(std::string_view,
                                        kx::HttpMethod,
                                        std::chrono::seconds) override
    {
      before_failure();
      throw std::runtime_error("signer failed");
    }
  };
  for (auto mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto signer          = std::make_shared<FailingSigner>();
    auto opts            = make_loopback_http_options(1, mode);
    opts.max_connections = 2;
    opts.authorizer      = signer;
    kx::IoContext ctx{make_remote_only_options(std::move(opts))};
    kx::OpenOptions known;
    known.known_size = 1;
    auto const obj   = ctx.open("http://127.0.0.1:1/fail", known);
    std::array<std::uint8_t, 96> dst{};
    auto read = [&](std::size_t i) { return ctx.read(obj, kx::ReadSlice{{0, 1}, &dst[i]}); };
    std::vector<kt::Started<decltype(read(0))>> pending;
    std::size_t calls        = 0;
    std::uint64_t first_pass = 0;
    std::uint64_t last_pass  = 0;
    signer->before_failure   = [&] {
      // Enqueue from the worker so there can be no gap between synchronous rejections.
      if (++calls == 1) {
        first_pass = ctx.http_stats().passes;
        for (std::size_t i = 1; i < dst.size(); ++i) {
          pending.emplace_back(read(i));
        }
      }
      last_pass = ctx.http_stats().passes;
    };
    auto const first = kt::wait_for(read(0));
    ASSERT_TRUE(first.error);
    ASSERT_EQ(pending.size(), dst.size() - 1);
    for (auto& op : pending) {
      EXPECT_TRUE(op.take().error);
    }
    EXPECT_EQ(calls, dst.size());
    EXPECT_GT(last_pass, first_pass);
  }
}

TEST_F(HttpHostReadTest, saturated_reactor_stop_token_and_control_head_wakeup_both_wait_modes)
{
  auto const data = make_pattern(32 * 1024, 0x7EU);

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard guard{control};

    std::unordered_map<std::string, kt::key_response_script> scripts;
    kt::response_body_policy held_body;
    held_body.chunk_bytes      = 2048;
    held_body.hold_after_bytes = 2048;
    held_body.control          = control;
    scripts["held.bin"].gets   = {make_scripted(0, held_body)};
    kt::range_fault_policy fault;
    fault.successful_head_etag = "\"sat-head-etag\"";
    kt::loopback_range_server server{data, fault, {}, std::move(scripts)};

    auto http_opts            = make_loopback_http_options(1, mode, 32 * 1024, 1);
    http_opts.max_connections = 2;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size    = data.size();
    auto const held_obj = ctx.open(server.endpoint() + "/sat/held.bin", known);
    auto const free_obj = ctx.open(server.endpoint() + "/sat/free.bin", known);

    std::vector<std::uint8_t> b1(16384, 0U);
    std::vector<std::uint8_t> b2(16384, 0U);
    std::vector<std::uint8_t> b3(4096, 0U);
    stdexec::inplace_stop_source stop1;
    stdexec::inplace_stop_source stop2;
    stdexec::inplace_stop_source stop3;
    kt::Outcome<std::size_t> out1;
    kt::Outcome<std::size_t> out2;
    kt::Outcome<std::size_t> out3;

    // Fill ALL `max_connections == 2` slots with held GETs.
    std::thread t1{[&] {
      out1 = kt::wait_for_with_stop(ctx.read(held_obj, kx::ReadSlice{{0, b1.size()}, b1.data()}),
                                    stop1.get_token());
    }};
    std::thread t2{[&] {
      out2 = kt::wait_for_with_stop(ctx.read(held_obj, kx::ReadSlice{{0, b2.size()}, b2.data()}),
                                    stop2.get_token());
    }};
    struct JoinHeldGuard {
      std::shared_ptr<kt::range_response_control>& ctl;
      stdexec::inplace_stop_source& s1;
      stdexec::inplace_stop_source& s2;
      std::thread& th1;
      std::thread& th2;
      ~JoinHeldGuard() noexcept
      {
        s1.request_stop();
        s2.request_stop();
        if (ctl != nullptr) { ctl->release_all(); }
        if (th1.joinable()) { th1.join(); }
        if (th2.joinable()) { th2.join(); }
      }
    } const join_held{control, stop1, stop2, t1, t2};

    ASSERT_TRUE(control->wait_for_holds(2U, 5000ms));

    // Queue a 3rd data GET while the reactor is 100% saturated, then cancel it via stop_token on
    // the main thread (avoiding any scheduling race or unguarded worker thread).
    auto op3 = kt::start_with_stop(ctx.read(free_obj, kx::ReadSlice{{0, b3.size()}, b3.data()}),
                                   stop3.get_token());
    auto const t3_start = std::chrono::steady_clock::now();
    stop3.request_stop();
    out3 = op3.take(5000ms);
    EXPECT_TRUE(out3.stopped()) << out3.what();
    EXPECT_LT(std::chrono::steady_clock::now() - t3_start, 2000ms);

    // Queue a control-plane HEAD while BOTH slots are held, then cancel held GET #2 to free a
    // slot and verify control-plane HEAD wakes and completes promptly while GET #1 stays held!
    std::atomic<bool> head_ok{false};
    std::thread head_thread{[&] {
      try {
        auto const opened = ctx.open(server.endpoint() + "/sat/head-wakeup.bin");
        if (opened.size() == data.size() && opened.etag() == "\"sat-head-etag\"") {
          head_ok.store(true, std::memory_order_release);
        }
      } catch (...) {
      }
    }};
    struct HeadJoinGuard {
      std::shared_ptr<kt::range_response_control>& ctl;
      stdexec::inplace_stop_source& s1;
      stdexec::inplace_stop_source& s2;
      std::thread& th;
      ~HeadJoinGuard() noexcept
      {
        if (th.joinable()) {
          s1.request_stop();
          s2.request_stop();
          if (ctl != nullptr) { ctl->release_all(); }
          th.join();
        }
      }
    } const head_join_guard{control, stop1, stop2, head_thread};
    std::this_thread::sleep_for(25ms);

    auto const t2_start = std::chrono::steady_clock::now();
    stop2.request_stop();
    t2.join();
    head_thread.join();
    EXPECT_TRUE(out2.stopped()) << out2.what();
    EXPECT_TRUE(head_ok.load(std::memory_order_acquire));
    EXPECT_LT(std::chrono::steady_clock::now() - t2_start, 2000ms);

    // Release GET #1 so reactor goes completely idle.
    control->release_all();
    t1.join();
    ASSERT_TRUE(out1.succeeded()) << out1.what();
    EXPECT_EQ(std::memcmp(b1.data(), data.data(), b1.size()), 0);

    // P2-1: Consecutive control-plane HEAD wakeups from idle sleeping state in EPOLL and URING.
    for (int round = 0; round < 3; ++round) {
      std::this_thread::sleep_for(20ms);
      auto const t_head = std::chrono::steady_clock::now();
      auto const opened =
        ctx.open(server.endpoint() + "/sat/idle-head-" + std::to_string(round) + ".bin");
      EXPECT_EQ(opened.size(), data.size());
      EXPECT_EQ(opened.etag(), "\"sat-head-etag\"");
      EXPECT_LT(std::chrono::steady_clock::now() - t_head, 2000ms);
    }
  }
}

TEST_F(HttpHostReadTest, three_level_header_merge_identity_equivalence_and_weak_missing_etag)
{
  auto const data = make_pattern(8192, 0x19U);

  // 1. 3-level header merge on wire (default_headers -> OpenOptions::headers ->
  //    AuthorizedRequest::headers, case-insensitive last-writer-wins) for both HEAD and GET.
  {
    RawTcpServer server{
      [&](int cfd, std::string const& req, std::size_t, std::size_t, std::atomic<bool> const&) {
        if (req.rfind("HEAD ", 0) == 0) {
          std::string const resp =
            "HTTP/1.1 200 OK\r\n"
            "Content-Length: " +
            std::to_string(data.size()) +
            "\r\n"
            "ETag: \"merge-etag\"\r\n"
            "Connection: keep-alive\r\n\r\n";
          RawTcpServer::send_all(cfd, resp);
          return true;
        }
        std::string const resp =
          "HTTP/1.1 206 Partial Content\r\n"
          "Content-Range: bytes 0-1023/" +
          std::to_string(data.size()) +
          "\r\n"
          "Content-Length: 1024\r\n"
          "ETag: \"merge-etag\"\r\n"
          "Connection: keep-alive\r\n\r\n";
        RawTcpServer::send_all(cfd, resp);
        RawTcpServer::send_all(cfd,
                               std::string_view{reinterpret_cast<char const*>(data.data()), 1024});
        return true;
      }};

    struct ThreeLevelAuth final : public kx::RequestAuthorizer {
      [[nodiscard]] bool handles_url_auth() const noexcept override { return true; }
      [[nodiscard]] kx::AuthorizedRequest authorize_url(std::string_view url,
                                                        kx::HttpMethod,
                                                        std::chrono::seconds) override
      {
        kx::AuthorizedRequest req;
        req.url     = std::string{url};
        req.headers = {
          kx::HttpHeader{"X-OVERRIDE-AUTH", "from-auth"},
          kx::HttpHeader{"X-Only-Auth", "a1"},
        };
        return req;
      }
    };

    auto http_opts            = make_loopback_http_options();
    http_opts.authorizer      = std::make_shared<ThreeLevelAuth>();
    http_opts.default_headers = {
      kx::HttpHeader{"X-Only-Default", "d1"},
      kx::HttpHeader{"X-Override-Open", "from-default"},
      kx::HttpHeader{"X-Override-Auth", "from-default"},
    };
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions open_opts;
    open_opts.headers = {
      kx::HttpHeader{"x-override-open", "from-open"},
      kx::HttpHeader{"x-override-auth", "from-open"},
      kx::HttpHeader{"X-Only-Open", "o1"},
    };
    auto const obj = ctx.open(server.endpoint() + "/hdr/merge.bin", open_opts);
    EXPECT_EQ(obj.size(), data.size());

    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data(), out.size()), 0);

    auto const reqs = server.captured_requests();
    ASSERT_EQ(reqs.size(), 2U);  // 1 HEAD + 1 GET
    for (auto const& raw : reqs) {
      EXPECT_EQ(extract_raw_header_values(raw, "x-only-default"), std::vector<std::string>{"d1"});
      EXPECT_EQ(extract_raw_header_values(raw, "x-override-open"),
                std::vector<std::string>{"from-open"});
      EXPECT_EQ(extract_raw_header_values(raw, "x-override-auth"),
                std::vector<std::string>{"from-auth"});
      EXPECT_EQ(extract_raw_header_values(raw, "x-only-open"), std::vector<std::string>{"o1"});
      EXPECT_EQ(extract_raw_header_values(raw, "x-only-auth"), std::vector<std::string>{"a1"});
    }
  }

  // 2. identity() equivalence: default_headers vs OpenOptions::headers and {A,B} vs {B,A} order.
  {
    std::string const url = "https://127.0.0.1:8443/ident/equiv.parquet";
    kx::OpenOptions known;
    known.known_size = data.size();
    known.etag       = "\"strong-ident-1\"";

    auto opts_default            = make_loopback_http_options();
    opts_default.default_headers = {
      kx::HttpHeader{"X-Alpha", "1"},
      kx::HttpHeader{"X-Beta", "2"},
    };
    kx::IoContext ctx_default{make_remote_only_options(std::move(opts_default))};
    auto const obj_default = ctx_default.open(url, known);

    kx::IoContext ctx_open{make_remote_only_options(make_loopback_http_options())};
    auto known_ab    = known;
    known_ab.headers = {
      kx::HttpHeader{"x-alpha", "1"},
      kx::HttpHeader{"x-beta", "2"},
    };
    auto const obj_open_ab = ctx_open.open(url, known_ab);

    auto known_ba    = known;
    known_ba.headers = {
      kx::HttpHeader{"X-BETA", "2"},
      kx::HttpHeader{"X-ALPHA", "1"},
    };
    auto const obj_open_ba = ctx_open.open(url, known_ba);

    auto opts_split            = make_loopback_http_options();
    opts_split.default_headers = {kx::HttpHeader{"X-Beta", "2"}};
    kx::IoContext ctx_split{make_remote_only_options(std::move(opts_split))};
    auto known_split     = known;
    known_split.headers  = {kx::HttpHeader{"X-Alpha", "1"}};
    auto const obj_split = ctx_split.open(url, known_split);

    ASSERT_FALSE(obj_default.identity().empty());
    EXPECT_EQ(obj_default.identity(), obj_open_ab.identity());
    EXPECT_EQ(obj_default.identity(), obj_open_ba.identity());
    EXPECT_EQ(obj_default.identity(), obj_split.identity());
  }

  // 3. Server HEAD returning weak or missing ETag -> empty etag() and empty identity(); GET works.
  for (std::string const& head_etag : {std::string{"W/\"weak-head\""}, std::string{""}}) {
    kt::range_fault_policy fault;
    fault.successful_head_etag = head_etag;
    fault.successful_get_etag  = head_etag;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    auto const obj = ctx.open(server.endpoint() + "/etag/weak-or-missing-head.bin");
    EXPECT_TRUE(obj.etag().empty());
    EXPECT_TRUE(obj.identity().empty());

    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data(), out.size()), 0);
    auto const gets = server.get_requests();
    ASSERT_EQ(gets.size(), 1U);
    EXPECT_TRUE(gets[0].if_match.empty());
  }

  // 4. Server 206 returning weak, oversized mismatched or missing ETag when handle has strong ETag
  // -> ObjectChangedError
  //    in 1 GET with 0 on_chunk_ready callbacks!
  for (std::string const& get_etag :
       {std::string{"W/\"weak-206\""}, std::string{""}, "\"" + std::string(1500, 'z') + "\""}) {
    kt::range_fault_policy fault;
    fault.successful_get_etag = get_etag;
    kt::loopback_range_server server{data, fault};

    kx::IoContext ctx{make_remote_only_options(make_loopback_http_options())};
    kx::OpenOptions known;
    known.known_size = data.size();
    known.etag       = "\"strong-expected\"";
    auto const obj   = ctx.open(server.endpoint() + "/etag/weak-or-missing-206.bin", known);

    std::vector<std::uint8_t> out(2048, 0U);
    std::array<kx::ReadSlice, 1> slices{{{{0, out.size()}, out.data()}}};
    ReadyChunkCollector collector{data};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices, {}, collector.callback()));
    ASSERT_TRUE(is_error(res));
    EXPECT_EQ(collector.count(), 0U);
    EXPECT_EQ(server.get_count(), 1U);
    try {
      std::rethrow_exception(res.error);
      FAIL() << "expected ObjectChangedError";
    } catch (kx::ObjectChangedError const& e) {
      EXPECT_EQ(e.expected_tag(), "\"strong-expected\"");
      EXPECT_EQ(e.observed_tag(), get_etag);
    }
  }
}

TEST_F(HttpHostReadTest, retry_429_401_stale_keepalive_url_auth_false_priority_and_invalid_defaults)
{
  auto const data = make_pattern(32 * 1024, 0x4DU);

  // 1. HTTP 429: transient succeeds on retry; exhausted GET & HEAD fail with `errc::throttled`.
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    auto r429                    = make_scripted(429);
    r429.retry_after             = "0";
    scripts["ok429.bin"].gets    = {r429, make_scripted(0)};
    scripts["fail429.bin"].gets  = {r429, r429, r429};
    scripts["head429.bin"].heads = {r429, r429};
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    auto http_opts               = make_loopback_http_options();
    http_opts.max_retry_attempts = 2;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();

    auto const ok_obj = ctx.open(server.endpoint() + "/t/ok429.bin", known);
    std::vector<std::uint8_t> out(1024, 0U);
    auto const ok_res = kt::wait_for(ctx.read(ok_obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(ok_res.succeeded()) << ok_res.what();
    EXPECT_EQ(server.get_count("ok429.bin"), 2U);

    auto const fail_obj = ctx.open(server.endpoint() + "/t/fail429.bin", known);
    auto const fail_res =
      kt::wait_for(ctx.read(fail_obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    expect_http_errc(fail_res, http::errc::throttled);
    EXPECT_EQ(server.get_count("fail429.bin"), 2U);

    try {
      (void)ctx.open(server.endpoint() + "/t/head429.bin");
      FAIL() << "expected throttled error on HEAD 429 exhaustion";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), http::make_error_code(http::errc::throttled)) << e.what();
    }
    EXPECT_EQ(server.head_count("head429.bin"), 2U);
  }

  // 2. HTTP 401 data-plane auth retry: succeeds on refresh and exhausts with CredentialError.
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    scripts["ok401.bin"].gets   = {make_scripted(401), make_scripted(0)};
    scripts["fail401.bin"].gets = {make_scripted(401), make_scripted(401), make_scripted(401)};
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    auto auth                         = std::make_shared<RefreshingUrlAuthorizer>(true);
    auto http_opts                    = make_loopback_http_options();
    http_opts.authorizer              = auth;
    http_opts.max_auth_retry_attempts = 2;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    std::vector<std::uint8_t> out(1024, 0U);

    auto const ok_obj = ctx.open(server.endpoint() + "/a/ok401.bin", known);
    auto const ok_res = kt::wait_for(ctx.read(ok_obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(ok_res.succeeded()) << ok_res.what();
    EXPECT_EQ(server.get_count("ok401.bin"), 2U);
    EXPECT_EQ(auth->_authorize_calls.load(), 2U);
    EXPECT_EQ(get_http_stats(ctx).auth_retries, 1U);

    auth->_authorize_calls.store(0U);
    auto const fail_obj = ctx.open(server.endpoint() + "/a/fail401.bin", known);
    auto const fail_res =
      kt::wait_for(ctx.read(fail_obj, kx::ReadSlice{{0, out.size()}, out.data()}));
    ASSERT_TRUE(is_error(fail_res));
    EXPECT_THROW(std::rethrow_exception(fail_res.error), kx::CredentialError);
    EXPECT_EQ(server.get_count("fail401.bin"), 2U);
    EXPECT_EQ(auth->_authorize_calls.load(), 2U);
  }

  // 3. Stale/dead keep-alive 1x FREE retry without consuming `max_retry_attempts == 1`.
  {
    RawTcpServer server{[&](int cfd,
                            std::string const&,
                            std::size_t conn_idx,
                            std::size_t req_on_conn,
                            std::atomic<bool> const&) {
      // On the 2nd request over the reused keep-alive connection, close with 0 response bytes!
      if (conn_idx == 0 && req_on_conn == 1) { return false; }
      std::size_t const off  = (conn_idx == 0 && req_on_conn == 0) ? 0U : 1024U;
      std::size_t const size = 1024U;
      std::string const resp =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes " +
        std::to_string(off) + "-" + std::to_string(off + size - 1U) + "/" +
        std::to_string(data.size()) +
        "\r\n"
        "Content-Length: " +
        std::to_string(size) +
        "\r\n"
        "Connection: keep-alive\r\n\r\n";
      RawTcpServer::send_all(cfd, resp);
      RawTcpServer::send_all(
        cfd, std::string_view{reinterpret_cast<char const*>(data.data() + off), size});
      return true;
    }};

    auto http_opts               = make_loopback_http_options();
    http_opts.max_connections    = 1;
    http_opts.max_retry_attempts = 1;  // Zero charged retries allowed!
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/keepalive/stale.bin", known);

    std::vector<std::uint8_t> buf1(1024, 0U);
    auto const r1 = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, buf1.size()}, buf1.data()}));
    ASSERT_TRUE(r1.succeeded()) << r1.what();
    EXPECT_EQ(std::memcmp(buf1.data(), data.data(), buf1.size()), 0);

    std::vector<std::uint8_t> buf2(1024, 0U);
    auto const r2 = kt::wait_for(ctx.read(obj, kx::ReadSlice{{1024, buf2.size()}, buf2.data()}));
    ASSERT_TRUE(r2.succeeded()) << r2.what();
    EXPECT_EQ(std::memcmp(buf2.data(), data.data() + 1024, buf2.size()), 0);

    auto const st = get_http_stats(ctx);
    EXPECT_EQ(st.stale_retries, 1U);
    EXPECT_EQ(st.retries, 0U);
    EXPECT_EQ(server.accepted_connections(), 2U);
    EXPECT_EQ(server.requests_seen(), 3U);
  }

  // 4. Direct URL with `handles_url_auth() == false` on 403/401 fails immediately in 1 GET.
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    scripts["noauth403.bin"].gets = {make_scripted(403), make_scripted(0)};
    scripts["noauth401.bin"].gets = {make_scripted(401), make_scripted(0)};
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    auto auth                         = std::make_shared<RefreshingUrlAuthorizer>(false);
    auto http_opts                    = make_loopback_http_options();
    http_opts.authorizer              = auth;
    http_opts.max_auth_retry_attempts = 3;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size = data.size();
    std::vector<std::uint8_t> out(1024, 0U);

    auto const obj403 = ctx.open(server.endpoint() + "/n/noauth403.bin", known);
    auto const res403 = kt::wait_for(ctx.read(obj403, kx::ReadSlice{{0, out.size()}, out.data()}));
    expect_http_status(res403, 403U);
    EXPECT_EQ(server.get_count("noauth403.bin"), 1U);

    auto const obj401 = ctx.open(server.endpoint() + "/n/noauth401.bin", known);
    auto const res401 = kt::wait_for(ctx.read(obj401, kx::ReadSlice{{0, out.size()}, out.data()}));
    expect_http_status(res401, 401U);
    EXPECT_EQ(server.get_count("noauth401.bin"), 1U);

    EXPECT_EQ(auth->_authorize_calls.load(), 2U);  // 1 initial call per GET, zero auth retries
    auto const st = get_http_stats(ctx);
    EXPECT_EQ(st.auth_retries, 0U);
    EXPECT_EQ(st.retries, 0U);
  }

  // 5. IoPriority::HIGH vs IoPriority::LOW scheduling (HIGH preempts queued LOW on saturated
  //    1-connection reactor).
  {
    std::mutex order_mu;
    std::condition_variable order_cv;
    bool blocker_held{false};
    bool release_blocker{false};
    std::vector<std::string> arrival_order;

    RawTcpServer server{[&](int cfd,
                            std::string const& req,
                            std::size_t,
                            std::size_t,
                            std::atomic<bool> const& stop_flag) {
      auto const sp1    = req.find(' ');
      auto const sp2    = req.find(' ', sp1 + 1);
      auto const target = req.substr(sp1 + 1, sp2 - sp1 - 1);
      {
        std::unique_lock lock{order_mu};
        arrival_order.push_back(target);
        if (target == "/prio/blocker.bin") {
          blocker_held = true;
          order_cv.notify_all();
          order_cv.wait(
            lock, [&] { return release_blocker || stop_flag.load(std::memory_order_acquire); });
        }
      }
      std::string const resp =
        "HTTP/1.1 206 Partial Content\r\n"
        "Content-Range: bytes 0-1023/" +
        std::to_string(data.size()) +
        "\r\n"
        "Content-Length: 1024\r\n"
        "Connection: keep-alive\r\n\r\n";
      RawTcpServer::send_all(cfd, resp);
      RawTcpServer::send_all(cfd,
                             std::string_view{reinterpret_cast<char const*>(data.data()), 1024});
      return true;
    }};

    auto http_opts            = make_loopback_http_options();
    http_opts.max_connections = 1;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

    kx::OpenOptions known;
    known.known_size   = data.size();
    auto const obj_blk = ctx.open(server.endpoint() + "/prio/blocker.bin", known);
    auto const obj_lo1 = ctx.open(server.endpoint() + "/prio/low1.bin", known);
    auto const obj_lo2 = ctx.open(server.endpoint() + "/prio/low2.bin", known);
    auto const obj_hi  = ctx.open(server.endpoint() + "/prio/high.bin", known);

    struct SimpleRecv {
      using receiver_concept = stdexec::receiver_t;
      std::atomic<int>* done;
      void set_value(std::size_t) && noexcept { done->store(1, std::memory_order_release); }
      void set_error(std::exception_ptr) && noexcept { done->store(2, std::memory_order_release); }
      void set_stopped() && noexcept { done->store(3, std::memory_order_release); }
    };
    using Op = stdexec::connect_result_t<kx::BytesSender, SimpleRecv>;
    struct InPlace {
      kx::BytesSender s;
      SimpleRecv r;
      operator Op() && { return stdexec::connect(std::move(s), std::move(r)); }
    };

    std::vector<std::uint8_t> b_blk(1024, 0U);
    std::vector<std::uint8_t> b_lo1(1024, 0U);
    std::vector<std::uint8_t> b_lo2(1024, 0U);
    std::vector<std::uint8_t> b_hi(1024, 0U);
    std::atomic<int> d_blk{0};
    std::atomic<int> d_lo1{0};
    std::atomic<int> d_lo2{0};
    std::atomic<int> d_hi{0};

    kx::ReadOptions lo_opts;
    lo_opts.priority = kx::IoPriority::LOW;
    kx::ReadOptions hi_opts;
    hi_opts.priority = kx::IoPriority::HIGH;

    std::optional<Op> op_blk;
    std::optional<Op> op_lo1;
    std::optional<Op> op_lo2;
    std::optional<Op> op_hi;

    struct CleanupGuard {
      std::mutex& mu;
      std::condition_variable& cv;
      bool& rel;
      std::array<std::pair<std::optional<Op>*, std::atomic<int>*>, 4> ops;
      bool drained{false};
      void drain() noexcept
      {
        if (drained) { return; }
        drained = true;
        {
          std::scoped_lock lock{mu};
          rel = true;
        }
        cv.notify_all();
        for (auto const& [op_ptr, flag] : ops) {
          if (op_ptr == nullptr || !op_ptr->has_value() || flag == nullptr) { continue; }
          while (flag->load(std::memory_order_acquire) == 0) {
            std::this_thread::sleep_for(1ms);
          }
        }
      }
      ~CleanupGuard() noexcept { drain(); }
    };
    CleanupGuard cleanup{
      order_mu,
      order_cv,
      release_blocker,
      {{{&op_blk, &d_blk}, {&op_lo1, &d_lo1}, {&op_lo2, &d_lo2}, {&op_hi, &d_hi}}}};

    op_blk.emplace(
      InPlace{ctx.read(obj_blk, kx::ReadSlice{{0, b_blk.size()}, b_blk.data()}, hi_opts),
              SimpleRecv{&d_blk}});
    stdexec::start(*op_blk);

    {
      std::unique_lock lock{order_mu};
      ASSERT_TRUE(order_cv.wait_for(lock, 5000ms, [&] { return blocker_held; }));
    }

    // While slot 0 is held, enqueue LOW1, LOW2, then HIGH.
    op_lo1.emplace(
      InPlace{ctx.read(obj_lo1, kx::ReadSlice{{0, b_lo1.size()}, b_lo1.data()}, lo_opts),
              SimpleRecv{&d_lo1}});
    op_lo2.emplace(
      InPlace{ctx.read(obj_lo2, kx::ReadSlice{{0, b_lo2.size()}, b_lo2.data()}, lo_opts),
              SimpleRecv{&d_lo2}});
    op_hi.emplace(InPlace{ctx.read(obj_hi, kx::ReadSlice{{0, b_hi.size()}, b_hi.data()}, hi_opts),
                          SimpleRecv{&d_hi}});
    stdexec::start(*op_lo1);
    stdexec::start(*op_lo2);
    stdexec::start(*op_hi);

    cleanup.drain();

    EXPECT_EQ(d_blk.load(), 1);
    EXPECT_EQ(d_lo1.load(), 1);
    EXPECT_EQ(d_lo2.load(), 1);
    EXPECT_EQ(d_hi.load(), 1);

    std::scoped_lock lock{order_mu};
    ASSERT_EQ(arrival_order.size(), 4U);
    EXPECT_EQ(arrival_order[0], "/prio/blocker.bin");
    EXPECT_EQ(arrival_order[1], "/prio/high.bin");
  }

  // 6. Invalid `default_headers` rejected synchronously in `IoContext{opts}` (controlled headers,
  //    malformed `Host` authority, and CR/LF injection).
  for (kx::HttpHeader const& bad : {
         kx::HttpHeader{"Range", "bytes=0-10"},
         kx::HttpHeader{"Host", "bad host with spaces"},
         kx::HttpHeader{"If-Match", "\"abc\""},
         kx::HttpHeader{"Content-Length", "123"},
         kx::HttpHeader{"X-Inject", "ok\r\nEvil: 1"},
       }) {
    auto http_opts            = make_loopback_http_options();
    http_opts.default_headers = {bad};
    EXPECT_THROW(kx::IoContext{make_remote_only_options(std::move(http_opts))},
                 std::invalid_argument);
  }

  // 7. P2-2: Terminal non-retriable HTTP error (404) is preserved even when sibling slice is held
  //    or stops concurrently.
  {
    auto control = std::make_shared<kt::range_response_control>();
    kt::response_release_guard guard{control};
    std::unordered_map<std::string, kt::key_response_script> scripts;
    kt::response_body_policy held_body;
    held_body.chunk_bytes      = 1024;
    held_body.hold_after_bytes = 1024;
    held_body.control          = control;
    scripts["mix404.bin"].gets = {make_scripted(0, held_body), make_scripted(404)};
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    auto http_opts = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL, 8 * 1024, 1);
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/p22/mix404.bin", known);

    std::vector<std::uint8_t> b0(8 * 1024, 0U);
    std::vector<std::uint8_t> b1(8 * 1024, 0U);
    std::array<kx::ReadSlice, 2> slices{{
      {{0, b0.size()}, b0.data()},
      {{8 * 1024, b1.size()}, b1.data()},
    }};
    auto const res = kt::wait_for(ctx.batch_read(obj, slices));
    expect_http_status(res, 404U);
  }
}

namespace {

struct LateStopRaceState {
  std::atomic<bool> armed{false};
  std::atomic<bool> dispatched{false};
  std::atomic<bool> observed_reused{false};
  std::atomic<int> inject_result{-ECONNRESET};
  std::function<void()> on_dispatched;

  static LateStopRaceState* active;

  static int submit_hook(io_uring* ring, std::size_t, bool) noexcept
  {
    auto* const st = active;
    if (st == nullptr || !st->armed.load(std::memory_order_acquire)) {
      return ::io_uring_submit(ring);
    }
    unsigned const n  = ring->sq.sqe_tail - ring->sq.sqe_head;
    ring->sq.sqe_tail = ring->sq.sqe_head;
    return static_cast<int>(n);
  }

  static bool transport_hook(kd::net::uring_transport& tr, bool is_init) noexcept
  {
    auto* const st = active;
    if (st == nullptr) { return false; }
    if (is_init) {
      tr.set_submit_hook_for_testing(&submit_hook);
      return false;
    }
    if (!st->armed.load(std::memory_order_acquire) ||
        st->dispatched.load(std::memory_order_acquire)) {
      return false;
    }
    tr.flush();
    if (tr.primary_sqe_state(0) == kd::net::sqe_state::in_kernel &&
        tr.cancel_sqe_state(0) == kd::net::sqe_state::none) {
      if (tr.established(0)) { st->observed_reused.store(true, std::memory_order_release); }
      auto const tags = tr.slot_tags_for_testing(0);
      // Inject pre-first-byte socket failure BEFORE stop (so finish() sees !c.canceling and
      // classifies it as stale_connection while preserving stale_cause).
      tr.dispatch_cqe_for_testing(
        tags.primary, st->inject_result.load(std::memory_order_acquire), 0);
      st->dispatched.store(true, std::memory_order_release);
      st->armed.store(false, std::memory_order_release);
      // Trigger late stop/close AFTER transport queued the completion, BEFORE worker consumes it.
      if (st->on_dispatched) { st->on_dispatched(); }
      return true;
    }
    return false;
  }
};

LateStopRaceState* LateStopRaceState::active = nullptr;

struct DualCqeRaceState {
  std::atomic<bool> swallow_enabled{false};
  std::atomic<bool> primary_first{true};
  std::atomic<bool> dispatched{false};
  std::atomic<bool> observed_reused{false};
  std::mutex mu;
  std::condition_variable cv;
  bool primary_submitted{false};
  int primary_result{-ECONNRESET};
  int send_bytes{0};
  bool advanced{false};

  static DualCqeRaceState* active;

  void reset(bool is_primary_first, int result) noexcept
  {
    primary_result = result;
    advanced       = false;
    send_bytes     = 0;
    swallow_enabled.store(false, std::memory_order_release);
    primary_first.store(is_primary_first, std::memory_order_release);
    dispatched.store(false, std::memory_order_release);
    observed_reused.store(false, std::memory_order_release);
    std::lock_guard lock{mu};
    primary_submitted = false;
  }

  static int submit_hook(io_uring* ring, std::size_t, bool) noexcept
  {
    auto* const st = active;
    if (st == nullptr || !st->swallow_enabled.load(std::memory_order_acquire)) {
      return ::io_uring_submit(ring);
    }
    unsigned const n = ring->sq.sqe_tail - ring->sq.sqe_head;
    if (st->primary_result == 0 && !st->advanced && n == 1) {
      auto const& sqe = ring->sq.sqes[ring->sq.sqe_head & ring->sq.ring_mask];
      if (sqe.opcode == IORING_OP_SEND) { st->send_bytes = static_cast<int>(sqe.len); }
    }
    ring->sq.sqe_tail = ring->sq.sqe_head;
    return static_cast<int>(n);
  }

  static bool transport_hook(kd::net::uring_transport& tr, bool is_init) noexcept
  {
    auto* const st = active;
    if (st == nullptr) { return false; }
    if (is_init) {
      tr.set_submit_hook_for_testing(&submit_hook);
      return false;
    }
    if (!st->swallow_enabled.load(std::memory_order_acquire) ||
        st->dispatched.load(std::memory_order_acquire)) {
      return false;
    }
    // This hook stands in for the worker's before-sleep submission.
    tr.flush();
    if (st->send_bytes > 0 && !st->advanced &&
        tr.primary_sqe_state(0) == kd::net::sqe_state::in_kernel) {
      st->advanced = true;
      tr.dispatch_cqe_for_testing(tr.slot_tags_for_testing(0).primary, st->send_bytes, 0);
      tr.flush();
    }
    auto const pstate = tr.primary_sqe_state(0);
    auto const cstate = tr.cancel_sqe_state(0);
    if (pstate == kd::net::sqe_state::in_kernel && cstate == kd::net::sqe_state::in_kernel) {
      auto const tags = tr.slot_tags_for_testing(0);
      if (st->primary_first.load(std::memory_order_acquire)) {
        tr.dispatch_cqe_for_testing(tags.primary, st->primary_result, 0);
        tr.dispatch_cqe_for_testing(tags.cancel, -ENOENT, 0);
      } else {
        tr.dispatch_cqe_for_testing(tags.cancel, -ENOENT, 0);
        tr.dispatch_cqe_for_testing(tags.primary, st->primary_result, 0);
      }
      st->dispatched.store(true, std::memory_order_release);
      st->swallow_enabled.store(false, std::memory_order_release);
      return true;
    }
    if (pstate == kd::net::sqe_state::in_kernel) {
      if (tr.established(0)) { st->observed_reused.store(true, std::memory_order_release); }
      {
        std::lock_guard lock{st->mu};
        if (!st->primary_submitted) {
          st->primary_submitted = true;
          st->cv.notify_all();
        }
      }
    }
    return false;
  }
};

DualCqeRaceState* DualCqeRaceState::active{nullptr};

}  // namespace

TEST_F(HttpHostReadTest, fatal_ring_submission_keeps_errno_without_retry)
{
  static std::atomic<int> calls{0};
  struct ResetHook {
    ~ResetHook() { kd::http::set_transport_test_hook_for_testing(nullptr); }
  } const reset;
  kd::http::set_transport_test_hook_for_testing(
    [](kd::net::uring_transport& tr, bool init) noexcept {
      if (init) {
        tr.set_submit_hook_for_testing([](io_uring*, std::size_t, bool) noexcept {
          ++calls;
          return -EIO;
        });
      }
      return false;
    });
  auto const data = make_pattern(1024);
  kt::loopback_range_server server{data};
  for (auto cap : {1U, 4U}) {
    for (bool head : {false, true}) {
      calls.store(0);
      auto opts               = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL);
      opts.max_retry_attempts = cap;
      kx::IoContext ctx{make_remote_only_options(std::move(opts))};
      auto const url      = server.endpoint() + "/submit-failure";
      auto const expected = std::error_code(EIO, std::system_category());
      if (head) {
        try {
          (void)ctx.open(url);
          FAIL() << "HEAD unexpectedly succeeded";
        } catch (std::system_error const& e) {
          EXPECT_EQ(e.code(), expected);
        }
      } else {
        kx::OpenOptions known;
        known.known_size = data.size();
        auto const obj   = ctx.open(url, known);
        std::array<char, 16> dst{};
        auto const out = kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}));
        ASSERT_TRUE(is_error(out));
        EXPECT_EQ(error_code_of(out.error), expected);
      }
      EXPECT_EQ(calls.load(), 1);
      EXPECT_EQ(get_http_stats(ctx).retries, 0U);
    }
  }
  EXPECT_EQ(server.get_count() + server.head_count(), 0U);
}

TEST_F(HttpHostReadTest, stop_before_wait_revokes_staged_send)
{
  static std::atomic<stdexec::inplace_stop_source*> armed{nullptr};
  struct ResetHook {
    ~ResetHook()
    {
      kd::http::set_transport_test_hook_for_testing(nullptr);
      armed.store(nullptr);
    }
  } const reset;
  kd::http::set_transport_test_hook_for_testing(
    [](kd::net::uring_transport& tr, bool init) noexcept {
      if (!init && tr.established(0) && tr.primary_sqe_state(0) == kd::net::sqe_state::staged) {
        if (auto* src = armed.exchange(nullptr)) { src->request_stop(); }
      }
      return false;
    });
  for (auto mode : {kx::HttpWaitMode::URING, kx::HttpWaitMode::EPOLL}) {
    auto const data = make_pattern(1024);
    kt::loopback_range_server server{data};
    stdexec::inplace_stop_source stop;
    auto opts            = make_loopback_http_options(1, mode);
    opts.max_connections = 1;
    kx::IoContext ctx{make_remote_only_options(std::move(opts))};
    auto const obj = ctx.open(server.endpoint() + "/staged");
    std::array<char, 16> dst{};
    armed.store(&stop);
    auto const res = kt::wait_for_with_stop(
      ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}), stop.get_token());
    armed.store(nullptr);
    EXPECT_TRUE(res.stopped()) << res.what();
    EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
    EXPECT_EQ(server.get_count(), 0U);
  }
}

TEST_F(HttpHostReadTest,
       reused_connection_econnreset_cancel_race_preserves_error_in_both_cqe_orders)
{
  auto const data = make_pattern(8 * 1024);
  kt::loopback_range_server server{data};

  struct HookGuard {
    ~HookGuard() noexcept
    {
      kd::http::set_transport_test_hook_for_testing(nullptr);
      DualCqeRaceState::active = nullptr;
    }
  } const hook_guard;

  DualCqeRaceState state;
  DualCqeRaceState::active = &state;
  kd::http::set_transport_test_hook_for_testing(&DualCqeRaceState::transport_hook);

  // 1. Data-plane `read()` on a reused keep-alive connection: both CQE arrival orders preserve
  //    raw `ECONNRESET` via `set_error`, perform zero retries, and complete exactly once.
  for (bool const close_context : {false, true}) {
    for (bool const primary_first : {true, false}) {
      for (int const primary : {-ECONNRESET, -ETIMEDOUT, 0}) {
        bool const eof = primary == 0;
        state.reset(primary_first, primary);

        auto http_opts               = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL);
        http_opts.max_connections    = 1;
        http_opts.max_retry_attempts = 4;
        kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
        kx::OpenOptions known;
        known.known_size = data.size();
        auto const obj   = ctx.open(server.endpoint() + "/race/data.bin", known);

        // Warm up slot 0 so the raced request runs on a reused keep-alive connection.
        std::vector<std::uint8_t> warm_buf(1024, 0U);
        auto const warm_res =
          kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, warm_buf.size()}, warm_buf.data()}));
        ASSERT_TRUE(warm_res.succeeded()) << warm_res.what();
        auto const gets_before = server.get_count();

        // Arm deterministic dual-CQE race on the reused connection.
        state.swallow_enabled.store(true, std::memory_order_release);

        struct CountingRecv {
          using receiver_concept = stdexec::receiver_t;

          struct Shared {
            stdexec::inplace_stop_source stop_src;
            std::mutex mu;
            std::condition_variable cv;
            std::atomic<int> values{0};
            std::atomic<int> errors{0};
            std::atomic<int> stops{0};
            std::exception_ptr err;
            bool done{false};
          };

          struct Env {
            stdexec::inplace_stop_source* src;
            auto query(stdexec::get_stop_token_t) const noexcept { return src->get_token(); }
          };

          Shared* shared;

          [[nodiscard]] Env get_env() const noexcept { return Env{&shared->stop_src}; }

          void set_value(std::size_t) && noexcept
          {
            shared->values.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock{shared->mu};
            shared->done = true;
            shared->cv.notify_all();
          }

          void set_error(std::exception_ptr e) && noexcept
          {
            shared->errors.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock{shared->mu};
            shared->err  = std::move(e);
            shared->done = true;
            shared->cv.notify_all();
          }

          void set_stopped() && noexcept
          {
            shared->stops.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard lock{shared->mu};
            shared->done = true;
            shared->cv.notify_all();
          }
        };

        CountingRecv::Shared shared;
        std::vector<std::uint8_t> out(1024, 0U);
        auto op = stdexec::connect(ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}),
                                   CountingRecv{&shared});
        stdexec::start(op);

        {
          std::unique_lock lock{state.mu};
          EXPECT_TRUE(state.cv.wait_for(lock, 5000ms, [&] { return state.primary_submitted; }));
        }
        EXPECT_TRUE(state.observed_reused.load(std::memory_order_acquire));
        if (close_context) {
          EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
        } else {
          shared.stop_src.request_stop();
        }

        {
          std::unique_lock lock{shared.mu};
          if (!shared.cv.wait_for(lock, 5000ms, [&] { return shared.done; })) {
            // Drain any swallowed primary/cancel pair before destroying borrowed state.
            lock.unlock();
            (void)kt::wait_for(ctx.close());
            FAIL() << "timed out waiting for synthetic CQEs";
          }
        }

        EXPECT_TRUE(state.dispatched.load(std::memory_order_acquire));
        EXPECT_EQ(shared.values.load(), 0);
        EXPECT_EQ(shared.stops.load(), eof ? 1 : 0);
        EXPECT_EQ(shared.errors.load(), eof ? 0 : 1);
        if (eof) {
          EXPECT_TRUE(state.advanced);
        } else {
          ASSERT_NE(shared.err, nullptr);
          EXPECT_EQ(error_code_of(shared.err), std::error_code(-primary, std::system_category()));
        }
        EXPECT_EQ(server.get_count(), gets_before);
        auto const st = get_http_stats(ctx);
        EXPECT_EQ(st.retries, 0U);
        EXPECT_EQ(st.stale_retries, 0U);
      }
    }
  }

  // 2. Control-plane `resolve_footer_objects()` (HEAD via `footer_probe_bytes == 0`) on a reused
  //    connection: both CQE arrival orders preserve raw `ECONNRESET` over stop_token cancellation.
  for (bool const close_context : {false, true}) {
    for (bool const primary_first : {true, false}) {
      for (int const primary : {-ECONNRESET, -ETIMEDOUT, 0}) {
        bool const eof = primary == 0;
        state.reset(primary_first, primary);

        auto http_opts               = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL);
        http_opts.max_connections    = 1;
        http_opts.max_retry_attempts = 4;
        http_opts.footer_probe_bytes = 0;
        kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};

        // Establish keep-alive connection on slot 0 via a normal HEAD open.
        auto const warm_obj = ctx.open(server.endpoint() + "/race/ctl-warm.bin");
        ASSERT_EQ(warm_obj.size(), data.size());

        state.swallow_enabled.store(true, std::memory_order_release);
        std::stop_source stop_src;
        std::atomic<int> callbacks{0};
        std::exception_ptr ctl_err;
        std::array<std::string, 1> paths{server.endpoint() + "/race/ctl-race.bin"};

        std::jthread stopper{[&] {
          std::unique_lock lock{state.mu};
          EXPECT_TRUE(state.cv.wait_for(lock, 5000ms, [&] { return state.primary_submitted; }));
          lock.unlock();
          if (close_context) {
            EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
          } else {
            stop_src.request_stop();
          }
        }};

        ctx.resolve_footer_objects(
          paths,
          [&](kx::FooterResolveResult res) {
            callbacks.fetch_add(1, std::memory_order_relaxed);
            ctl_err = std::move(res.error);
          },
          stop_src.get_token());
        stopper.join();

        EXPECT_TRUE(state.observed_reused.load(std::memory_order_acquire));
        EXPECT_TRUE(state.dispatched.load(std::memory_order_acquire));
        EXPECT_EQ(callbacks.load(), 1);
        ASSERT_NE(ctl_err, nullptr);
        if (eof) {
          EXPECT_TRUE(state.advanced);
          EXPECT_EQ(error_code_of(ctl_err), std::make_error_code(std::errc::operation_canceled));
        } else {
          EXPECT_EQ(error_code_of(ctl_err), std::error_code(-primary, std::system_category()));
        }
        auto const st = get_http_stats(ctx);
        EXPECT_EQ(st.retries, 0U);
        EXPECT_EQ(st.stale_retries, 0U);
      }
    }
  }
}

TEST_F(HttpHostReadTest, reused_connection_late_stop_preserves_econnreset_and_cancels_pure_stale)
{
  auto const data = make_pattern(8 * 1024);
  kt::loopback_range_server server{data};

  struct HookGuard {
    ~HookGuard() noexcept
    {
      kd::http::set_transport_test_hook_for_testing(nullptr);
      LateStopRaceState::active = nullptr;
    }
  } const hook_guard;

  LateStopRaceState state;
  LateStopRaceState::active = &state;
  kd::http::set_transport_test_hook_for_testing(&LateStopRaceState::transport_hook);

  // 1. Data-plane read():
  //    (a) -ECONNRESET + late stop_token -> raw ECONNRESET, 0 retries, 0 stale_retries
  //    (b) -ECONNRESET + late ctx.close() -> raw ECONNRESET, 0 retries, 0 stale_retries
  //    (c) 0 (pure EOF stale) + late stop_token -> STOPPED
  //    (d) -ECANCELED + late stop_token -> STOPPED
  //    (e) -ECONNRESET without stop -> 1x free stale retry and succeeds!
  //    (f) -ENOMEM without stop -> original error without retry
  //    (g) -ETIMEDOUT from the socket, not the local watchdog, survives late stop.
  struct DataCase {
    int cqe_res;
    bool stop_token;
    bool close_ctx;
    bool expect_os_error;
    bool expect_stopped;
    bool expect_success;
  };
  for (auto const tc : std::array<DataCase, 7>{{
         {-ECONNRESET, true, false, true, false, false},
         {-ECONNRESET, false, true, true, false, false},
         {0, true, false, false, true, false},
         {-ECANCELED, true, false, false, true, false},
         {-ECONNRESET, false, false, false, false, true},
         {-ENOMEM, false, false, true, false, false},
         {-ETIMEDOUT, true, false, true, false, false},
       }}) {
    state.armed.store(false, std::memory_order_release);
    state.dispatched.store(false, std::memory_order_release);
    state.observed_reused.store(false, std::memory_order_release);
    state.inject_result.store(tc.cqe_res, std::memory_order_release);
    state.on_dispatched = nullptr;

    auto http_opts               = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL);
    http_opts.max_connections    = 1;
    http_opts.max_retry_attempts = 4;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open(server.endpoint() + "/late-stop/data.bin", known);

    std::vector<std::uint8_t> warm_buf(1024, 0U);
    ASSERT_TRUE(kt::wait_for(ctx.read(obj, kx::ReadSlice{{0, warm_buf.size()}, warm_buf.data()}))
                  .succeeded());

    stdexec::inplace_stop_source stop_src;
    std::optional<kt::Started<decltype(ctx.close())>> closer;
    if (tc.close_ctx) {
      // Initiate asynchronously inside the hook. Only the test thread may wait.
      state.on_dispatched = [&] { closer.emplace(ctx.close()); };
    } else if (tc.stop_token) {
      state.on_dispatched = [&] { stop_src.request_stop(); };
    }

    state.armed.store(true, std::memory_order_release);
    std::vector<std::uint8_t> out(1024, 0U);
    auto const res = kt::wait_for_with_stop(
      ctx.read(obj, kx::ReadSlice{{0, out.size()}, out.data()}), stop_src.get_token(), 5s);
    if (tc.close_ctx) {
      ASSERT_TRUE(closer.has_value());
      EXPECT_TRUE(closer->wait(5s).succeeded());
    }

    EXPECT_TRUE(state.observed_reused.load(std::memory_order_acquire));
    EXPECT_TRUE(state.dispatched.load(std::memory_order_acquire));
    auto const st = get_http_stats(ctx);
    if (tc.expect_os_error) {
      ASSERT_TRUE(is_error(res)) << res.what();
      EXPECT_EQ(error_code_of(res.error), std::error_code(-tc.cqe_res, std::system_category()));
      EXPECT_EQ(st.retries, 0U);
      EXPECT_EQ(st.stale_retries, 0U);
    } else if (tc.expect_stopped) {
      EXPECT_TRUE(res.stopped()) << res.what();
      EXPECT_EQ(st.retries, 0U);
      EXPECT_EQ(st.stale_retries, 0U);
    } else if (tc.expect_success) {
      ASSERT_TRUE(res.succeeded()) << res.what();
      EXPECT_EQ(st.stale_retries, 1U);
    }
  }

  // 2. Control-plane resolve_footer_objects() (HEAD):
  //    -ECONNRESET + late stop_token -> raw ECONNRESET; 0 (EOF stale) + late stop_token ->
  //    canceled.
  for (int const cqe_res : {-ECONNRESET, 0, -ECANCELED, -ENOMEM, -ETIMEDOUT}) {
    state.armed.store(false, std::memory_order_release);
    state.dispatched.store(false, std::memory_order_release);
    state.observed_reused.store(false, std::memory_order_release);
    state.inject_result.store(cqe_res, std::memory_order_release);

    auto http_opts               = make_loopback_http_options(1, kx::HttpWaitMode::EPOLL);
    http_opts.max_connections    = 1;
    http_opts.max_retry_attempts = 4;
    http_opts.footer_probe_bytes = 0;
    kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
    auto const warm = ctx.open(server.endpoint() + "/late-stop/ctl-warm.bin");
    ASSERT_EQ(warm.size(), data.size());

    std::stop_source stop_src;
    state.on_dispatched = nullptr;
    if (cqe_res != -ENOMEM) {
      state.on_dispatched = [&] { stop_src.request_stop(); };
    }
    state.armed.store(true, std::memory_order_release);

    std::array<std::string, 1> paths{server.endpoint() + "/late-stop/ctl-race.bin"};
    std::size_t callbacks = 0;
    std::exception_ptr ctl_err;
    ctx.resolve_footer_objects(
      paths,
      [&](kx::FooterResolveResult res) {
        ++callbacks;
        ctl_err = std::move(res.error);
      },
      stop_src.get_token());

    EXPECT_TRUE(state.observed_reused.load(std::memory_order_acquire));
    EXPECT_TRUE(state.dispatched.load(std::memory_order_acquire));
    EXPECT_EQ(callbacks, 1U);
    ASSERT_NE(ctl_err, nullptr);
    if (cqe_res == -ECONNRESET || cqe_res == -ENOMEM || cqe_res == -ETIMEDOUT) {
      EXPECT_EQ(error_code_of(ctl_err), std::error_code(-cqe_res, std::system_category()));
    } else {
      EXPECT_EQ(error_code_of(ctl_err), std::make_error_code(std::errc::operation_canceled));
    }
    auto const st = get_http_stats(ctx);
    EXPECT_EQ(st.retries, 0U);
    EXPECT_EQ(st.stale_retries, 0U);
  }
}

TEST_F(HttpHostReadTest,
       early_head_rejection_fails_fast_without_reading_stalled_body_or_dirtying_buffer)
{
  struct RejectCase {
    char const* name;
    char const* raw_resp;
    bool expect_object_changed;
    http::errc expected_errc;
    std::size_t known_size{16U};
  };
  constexpr std::array<RejectCase, 4> k_cases{{
    {
      "mismatched_etag_206_stalled_body",
      "HTTP/1.1 206 Partial Content\r\n"
      "Content-Range: bytes 0-7/16\r\n"
      "Content-Length: 8\r\n"
      "ETag: \"v2\"\r\n"
      "Connection: keep-alive\r\n\r\n"
      "ZZ",
      true,
      http::errc{},
    },
    {
      "changed_total_size_206_stalled_body",
      "HTTP/1.1 206 Partial Content\r\n"
      "Content-Range: bytes 0-7/32\r\n"
      "Content-Length: 8\r\n"
      "ETag: \"v1\"\r\n"
      "Connection: keep-alive\r\n\r\n"
      "ZZ",
      true,
      http::errc{},
    },
    {
      "unknown_total_with_max_known_size",
      "HTTP/1.1 206 Partial Content\r\n"
      "Content-Range: bytes 0-7/*\r\n"
      "Content-Length: 8\r\n"
      "ETag: \"v1\"\r\n"
      "Connection: keep-alive\r\n\r\nZZ",
      false,
      http::errc::content_range_mismatch,
      SIZE_MAX,
    },
    {
      "ignored_range_200_stalled_body",
      "HTTP/1.1 200 OK\r\n"
      "Content-Length: 8\r\n"
      "ETag: \"v1\"\r\n"
      "Connection: keep-alive\r\n\r\n"
      "ZZ",
      false,
      http::errc::range_ignored,
    },
  }};

  for (auto const mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    for (auto const& tc : k_cases) {
      RawTcpServer server{
        [resp = std::string_view{tc.raw_resp}](
          int fd, std::string const&, std::size_t, std::size_t, std::atomic<bool> const& stop) {
          RawTcpServer::send_all(fd, resp);
          while (!stop.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(5ms);
          }
          return false;
        }};

      auto http_opts               = make_loopback_http_options(1, mode);
      http_opts.stall_time_s       = 0;  // Disable stall detection: MUST fail immediately on head!
      http_opts.max_retry_attempts = 4;
      kx::IoContext ctx{make_remote_only_options(std::move(http_opts))};
      kx::OpenOptions known;
      known.known_size = tc.known_size;
      known.etag       = "\"v1\"";
      auto const obj   = ctx.open(server.endpoint() + "/early/" + tc.name, known);

      std::array<std::uint8_t, 8> dst{};
      dst.fill(0xA5U);
      std::array<kx::ReadSlice, 1> slices{{{{0U, dst.size()}, dst.data()}}};
      std::vector<std::uint8_t> truth(dst.size(), 0U);
      ReadyChunkCollector collector{truth};

      // Must complete immediately without EOF, stall timeout, or ctx.close()!
      auto op        = kt::start(ctx.batch_read(obj, slices, {}, collector.callback()));
      auto const res = op.wait(2s);
      if (!op.done()) {
        (void)kt::wait_for(ctx.close());
        FAIL() << tc.name << " blocked on the rejected body";
      }
      ASSERT_TRUE(is_error(res)) << tc.name << ": " << res.what();
      if (tc.expect_object_changed) {
        EXPECT_THROW(std::rethrow_exception(res.error), kx::ObjectChangedError) << tc.name;
      } else {
        EXPECT_EQ(error_code_of(res.error), http::make_error_code(tc.expected_errc)) << tc.name;
      }
      EXPECT_EQ(server.requests_seen(), 1U) << tc.name;
      EXPECT_EQ(collector.count(), 0U) << tc.name;
      auto const st = get_http_stats(ctx);
      EXPECT_EQ(st.retries, 0U) << tc.name;
      EXPECT_EQ(st.stale_retries, 0U) << tc.name;
      for (auto const b : dst) {
        EXPECT_EQ(b, 0xA5U) << tc.name << ": destination buffer was dirtied on head rejection";
      }
    }
  }
}

}  // namespace
