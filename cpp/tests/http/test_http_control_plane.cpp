/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_http_control_plane.cpp
 * @brief Loopback integration tests for Task 6b HTTP control-plane APIs:
 * `OpenHint::PARQUET_FOOTER_PROBE` (single and batched `resolve_footer_objects()`),
 * worker-served zero-network footer stash, retry-first settlement, conflicting `Content-Range`
 * fallback, mixed-batch isolation & S3 static-header policy, FIFO serialization, `batch_stop`
 * close/cancel unblocking, callback exception propagation, same/cross-context & worker-thread
 * re-entry rejection, S3 `ListObjectsV2` pagination/fail-closed guards, `warmup()`, `upkeep_http1`,
 * and aggregated `http_stats()`.
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stop_token>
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
#include <kvikio/logger.hpp>

#include "../utils/io_test_utils.hpp"
#include "../utils/utils.hpp"
#include "experimental/http/errc.hpp"
#include "experimental/http/http_transport.hpp"
#include "experimental/io_context_impl.hpp"
#include "loopback_range_server.hpp"
#include "tls_test_pki.hpp"

namespace {

namespace kx   = kvikio::experimental;
namespace http = kvikio::experimental::detail::http;
namespace kt   = kvikio::test;
using namespace std::chrono_literals;

[[nodiscard]] std::vector<std::uint8_t> make_pattern(std::size_t size, std::uint8_t seed = 0x5AU)
{
  std::vector<std::uint8_t> data(size);
  for (std::size_t i = 0; i < size; ++i) {
    data[i] = static_cast<std::uint8_t>((i * 131U + (i >> 8U) * 19U + seed) & 0xFFU);
  }
  return data;
}

[[nodiscard]] kx::HttpOptions make_http_opts(std::size_t num_reactors   = 1,
                                             kx::HttpWaitMode wait_mode = kx::HttpWaitMode::EPOLL,
                                             std::optional<std::string> ca_file_path = std::nullopt)
{
  kx::HttpOptions opts;
  opts.num_reactors       = num_reactors;
  opts.max_connections    = 4;
  opts.fan_out            = 1;
  opts.wait_mode          = wait_mode;
  opts.max_retry_attempts = 4;
  opts.retry_backoff_base = 5ms;
  opts.retry_jitter       = 5ms;
  opts.connect_timeout    = 5s;
  opts.request_timeout_s  = 10;
  opts.pin_to_irq_cpus    = false;
  if (ca_file_path.has_value()) {
    opts.tls.ca_file = *ca_file_path;
    opts.tls.verify  = true;
  }
  return opts;
}

[[nodiscard]] kx::IoContextOptions make_remote_only(kx::HttpOptions http_opts)
{
  kx::IoContextOptions opts;
  opts.enable_local = false;
  opts.http         = std::move(http_opts);
  return opts;
}

/// Simple S3 path-style loopback authorizer targeting `loopback_range_server`.
class LoopbackS3Authorizer final : public kx::RequestAuthorizer {
 public:
  explicit LoopbackS3Authorizer(std::string endpoint,
                                std::vector<kx::HttpHeader> extra_headers = {},
                                bool throw_on_list                        = false)
    : _endpoint{std::move(endpoint)},
      _extra_headers{std::move(extra_headers)},
      _throw_on_list{throw_on_list}
  {
  }

  [[nodiscard]] kx::AuthorizedRequest authorize(kx::ObjectRef const& object,
                                                kx::HttpMethod method,
                                                std::chrono::seconds /*ttl*/) override
  {
    _authorize_calls.fetch_add(1U, std::memory_order_relaxed);
    if (on_authorize) { on_authorize(method); }
    kx::AuthorizedRequest out;
    out.url     = _endpoint + "/" + object.bucket + "/" + object.key;
    out.headers = _extra_headers;
    return out;
  }

  [[nodiscard]] kx::AuthorizedRequest authorize_list(std::string_view bucket,
                                                     std::string_view query,
                                                     std::chrono::seconds /*ttl*/) override
  {
    auto const index = _list_calls.fetch_add(1U, std::memory_order_relaxed);
    if (on_list) { on_list(index, bucket); }
    if (_throw_on_list.load(std::memory_order_acquire)) {
      throw kx::CredentialError("test authorizer list failure");
    }
    std::lock_guard lock{_hdr_mutex};
    kx::AuthorizedRequest out;
    out.url     = _endpoint + "/" + std::string{bucket} + "/?" + std::string{query};
    out.headers = _list_headers.empty() ? _extra_headers : _list_headers;
    return out;
  }

  std::function<void(kx::HttpMethod)> on_authorize{};
  std::function<void(std::size_t, std::string_view)> on_list{};

  void set_list_headers(std::vector<kx::HttpHeader> hdrs)
  {
    std::lock_guard lock{_hdr_mutex};
    _list_headers = std::move(hdrs);
  }

  void set_throw_on_list(bool v) noexcept { _throw_on_list.store(v, std::memory_order_release); }

  [[nodiscard]] std::size_t authorize_calls() const noexcept
  {
    return _authorize_calls.load(std::memory_order_relaxed);
  }

  [[nodiscard]] std::size_t list_calls() const noexcept
  {
    return _list_calls.load(std::memory_order_relaxed);
  }

 private:
  std::string _endpoint;
  std::vector<kx::HttpHeader> _extra_headers;
  mutable std::mutex _hdr_mutex;
  std::vector<kx::HttpHeader> _list_headers;
  std::atomic<bool> _throw_on_list{false};
  std::atomic<std::size_t> _authorize_calls{0};
  std::atomic<std::size_t> _list_calls{0};
};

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

template <typename Pred>
[[nodiscard]] bool wait_until(Pred&& pred, std::chrono::milliseconds timeout = 5s)
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) { return true; }
    std::this_thread::sleep_for(5ms);
  }
  return pred();
}

/// RAII thread wrapper that joins on scope exit so ASSERT_* / exceptions never `std::terminate`.
/// Declare BEFORE any unblock/release guard so reverse destruction unblocks before joining.
struct ScopedThread {
  std::thread thread;

  ScopedThread() = default;
  ~ScopedThread() noexcept
  {
    if (thread.joinable()) {
      try {
        thread.join();
      } catch (...) {
      }
    }
  }

  template <typename Fn>
  void start(Fn&& fn)
  {
    ASSERT_FALSE(thread.joinable());
    thread = std::thread{std::forward<Fn>(fn)};
  }

  void join()
  {
    if (thread.joinable()) { thread.join(); }
  }

  ScopedThread(ScopedThread const&)            = delete;
  ScopedThread& operator=(ScopedThread const&) = delete;
};

}  // namespace

class HttpControlPlaneTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

// -------------------------------------------------------------------------------------------------
// 1. Single open(PARQUET_FOOTER_PROBE) + worker zero-network stash

TEST_F(HttpControlPlaneTest, single_probe_s3_and_direct_usable_suffix_206_and_worker_stash)
{
  auto const data = make_pattern(16384);
  kt::range_fault_policy fault;
  fault.successful_get_etag  = "\"etag-probe-v1\"";
  fault.successful_head_etag = "\"etag-probe-v1\"";
  kt::loopback_range_server server{data, fault};

  auto auth                    = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts               = make_http_opts();
  http_opts.authorizer         = auth;
  http_opts.footer_probe_bytes = 2048U;

  kx::IoContext ctx{make_remote_only(http_opts)};

  // 1a. S3 large object (`size > footer_probe_bytes`): 1 suffix GET, 0 HEAD, stash = 2048 B.
  kx::OpenOptions probe_opts;
  probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
  auto const s3_obj    = ctx.open("s3://bkt/table/part-0.parquet", probe_opts);
  EXPECT_EQ(s3_obj.size(), data.size());
  EXPECT_EQ(s3_obj.etag(), "\"etag-probe-v1\"");
  EXPECT_FALSE(s3_obj.identity().empty());
  EXPECT_EQ(s3_obj.retained_bytes(), 2048U);
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);  // single open stash not in batch budget
  EXPECT_EQ(server.head_count(), 0U);
  EXPECT_EQ(server.get_count(), 1U);

  std::size_t const window_lo = data.size() - 2048U;
  EXPECT_FALSE(s3_obj.host_read_is_local(0, 16));
  EXPECT_FALSE(s3_obj.host_read_is_local(window_lo - 1, 16));
  EXPECT_TRUE(s3_obj.host_read_is_local(window_lo, 2048U));
  EXPECT_TRUE(s3_obj.host_read_is_local(window_lo + 128U, 512U));

  // 1b. Zero-network worker-served read (contiguous + scatter host_chunks + on_chunk_ready).
  auto const caller_tid = std::this_thread::get_id();
  std::vector<std::uint8_t> buf(2048U, 0);
  auto const r1 = kt::wait_for(ctx.read(s3_obj, kx::ReadSlice{{window_lo, 2048U}, buf.data()}));
  ASSERT_TRUE(r1.succeeded()) << r1.what();
  EXPECT_EQ(*r1.value, 2048U);
  EXPECT_EQ(std::memcmp(buf.data(), data.data() + window_lo, 2048U), 0);
  EXPECT_EQ(server.get_count(), 1U);  // ZERO additional network GETs!

  std::vector<std::uint8_t> c0(256U, 0);
  std::vector<std::uint8_t> c1(512U, 0);
  std::array<kx::HostChunk, 2> const chunks{
    kx::HostChunk{{window_lo + 64U, 256U}, c0.data(), 10U, 256U},
    kx::HostChunk{{window_lo + 320U, 512U}, c1.data(), 20U, 512U},
  };
  std::array<kx::ReadSlice, 1> const scatter{
    kx::ReadSlice{{window_lo + 64U, 768U}, nullptr, chunks},
  };
  struct ChunkCapture {
    explicit ChunkCapture(std::thread::id tid) noexcept : caller_tid{tid} {}
    std::thread::id caller_tid;
    std::mutex mtx;
    std::array<kx::ReadyChunk, 4> chunks{};
    std::atomic<std::size_t> count{0};
    std::atomic<bool> all_off_caller{true};
  } cap{caller_tid};
  kx::ReadyChunkCallback const cb{[](std::span<kx::ReadyChunk const> ready, void* user) noexcept {
                                    auto& c = *static_cast<ChunkCapture*>(user);
                                    if (std::this_thread::get_id() == c.caller_tid) {
                                      c.all_off_caller.store(false, std::memory_order_relaxed);
                                    }
                                    std::lock_guard lk{c.mtx};
                                    for (auto const& item : ready) {
                                      auto const idx =
                                        c.count.fetch_add(1U, std::memory_order_relaxed);
                                      if (idx < c.chunks.size()) { c.chunks[idx] = item; }
                                    }
                                  },
                                  &cap};

  auto const r2 = kt::wait_for(ctx.batch_read(s3_obj, scatter, {}, cb));
  ASSERT_TRUE(r2.succeeded()) << r2.what();
  EXPECT_EQ(*r2.value, 768U);
  EXPECT_EQ(std::memcmp(c0.data(), data.data() + window_lo + 64U, 256U), 0);
  EXPECT_EQ(std::memcmp(c1.data(), data.data() + window_lo + 320U, 512U), 0);
  ASSERT_EQ(cap.count.load(), 2U);
  EXPECT_TRUE(cap.all_off_caller.load());  // executed on HTTP reactor worker thread
  {
    std::lock_guard lk{cap.mtx};
    std::array<kx::ReadyChunk, 2> got{cap.chunks[0], cap.chunks[1]};
    if (got[0].id > got[1].id) { std::swap(got[0], got[1]); }
    EXPECT_EQ(got[0].slice_index, 0U);
    EXPECT_EQ(got[0].id, 10U);
    EXPECT_EQ(got[0].range.offset, window_lo + 64U);
    EXPECT_EQ(got[0].range.size, 256U);
    EXPECT_EQ(got[0].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(got[0].data, c0.data());
    EXPECT_EQ(got[1].slice_index, 0U);
    EXPECT_EQ(got[1].id, 20U);
    EXPECT_EQ(got[1].range.offset, window_lo + 320U);
    EXPECT_EQ(got[1].range.size, 512U);
    EXPECT_EQ(got[1].memory_kind, kx::MemoryKind::HOST);
    EXPECT_EQ(got[1].data, c1.data());
  }
  EXPECT_EQ(server.get_count(), 1U);  // still ZERO additional network GETs!

  // 1c. Read outside stash hits the network.
  std::vector<std::uint8_t> head_buf(512U, 0);
  auto const r3 = kt::wait_for(ctx.read(s3_obj, kx::ReadSlice{{0, 512U}, head_buf.data()}));
  ASSERT_TRUE(r3.succeeded()) << r3.what();
  EXPECT_EQ(std::memcmp(head_buf.data(), data.data(), 512U), 0);
  EXPECT_EQ(server.get_count(), 2U);

  // 1d. Direct `http://` probe + small object (`size < footer_probe_bytes`).
  auto const small_data = make_pattern(300U, 0xA5U);
  kt::loopback_range_server small_server{small_data, fault};
  auto const direct_obj = ctx.open(small_server.endpoint() + "/dir/small.parquet", probe_opts);
  EXPECT_EQ(direct_obj.size(), small_data.size());
  EXPECT_EQ(direct_obj.retained_bytes(), small_data.size());
  EXPECT_TRUE(direct_obj.host_read_is_local(0, small_data.size()));
  EXPECT_EQ(small_server.head_count(), 0U);
  EXPECT_EQ(small_server.get_count(), 1U);

  std::vector<std::uint8_t> small_out(small_data.size(), 0);
  auto const r4 =
    kt::wait_for(ctx.read(direct_obj, kx::ReadSlice{{0, small_data.size()}, small_out.data()}));
  ASSERT_TRUE(r4.succeeded()) << r4.what();
  EXPECT_EQ(small_out, small_data);
  EXPECT_EQ(small_server.get_count(), 1U);

  ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
}

TEST_F(HttpControlPlaneTest, single_probe_zero_probe_bytes_skips_suffix_get_and_uses_head)
{
  auto const data = make_pattern(4096);
  kt::range_fault_policy fault;
  fault.successful_head_etag = "\"head-only-etag\"";
  kt::loopback_range_server server{data, fault};

  auto http_opts               = make_http_opts();
  http_opts.footer_probe_bytes = 0U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  kx::OpenOptions open_opts;
  open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
  auto const obj      = ctx.open(server.endpoint() + "/bkt/a.parquet", open_opts);
  EXPECT_EQ(obj.size(), data.size());
  EXPECT_EQ(obj.etag(), "\"head-only-etag\"");
  EXPECT_EQ(obj.retained_bytes(), 0U);
  EXPECT_FALSE(obj.host_read_is_local(0, 1));
  EXPECT_EQ(server.get_count(), 0U);
  EXPECT_EQ(server.head_count(), 1U);
  EXPECT_EQ(ctx.http_stats().heads, 1U);
}

TEST_F(HttpControlPlaneTest,
       single_probe_retry_first_settlement_budget_3_recovers_and_budget_2_fails)
{
  auto const data = make_pattern(4096);

  // Budget 3: 503 -> 503 -> 206 succeeds with stash and ZERO HEADs.
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    kt::key_response_script sc;
    sc.gets.push_back(kt::scripted_response{.status = 503});
    sc.gets.push_back(kt::scripted_response{.status = 503});
    sc.gets.push_back(kt::scripted_response{.status = 0, .etag = "\"recovered\""});
    scripts["retry3.parquet"] = std::move(sc);
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    auto http_opts               = make_http_opts();
    http_opts.max_retry_attempts = 3U;
    http_opts.footer_probe_bytes = 1024U;
    kx::IoContext ctx{make_remote_only(http_opts)};

    kx::OpenOptions open_opts;
    open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
    auto const obj      = ctx.open(server.endpoint() + "/bkt/retry3.parquet", open_opts);
    EXPECT_EQ(obj.size(), data.size());
    EXPECT_EQ(obj.retained_bytes(), 1024U);
    EXPECT_EQ(obj.etag(), "\"recovered\"");
    EXPECT_EQ(server.get_count(), 3U);
    EXPECT_EQ(server.head_count(), 0U);
    EXPECT_GE(ctx.http_stats().retries, 2U);
  }

  // Budget 2: 503 -> 503 exhausts retries and fails directly with `throttled` and ZERO HEADs.
  {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    kt::key_response_script sc;
    sc.gets.push_back(kt::scripted_response{.status = 503});
    sc.gets.push_back(kt::scripted_response{.status = 503});
    scripts["retry2.parquet"] = std::move(sc);
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

    auto http_opts               = make_http_opts();
    http_opts.max_retry_attempts = 2U;
    http_opts.footer_probe_bytes = 1024U;
    kx::IoContext ctx{make_remote_only(http_opts)};

    kx::OpenOptions open_opts;
    open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
    try {
      (void)ctx.open(server.endpoint() + "/bkt/retry2.parquet", open_opts);
      FAIL() << "expected throttled error";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), http::make_error_code(http::errc::throttled)) << e.what();
    }
    EXPECT_EQ(server.get_count(), 2U);
    EXPECT_EQ(server.head_count(), 0U);
  }
}

TEST_F(HttpControlPlaneTest, single_probe_direct_errors_never_fallback_to_head)
{
  auto const data = make_pattern(4096);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  scripts["e404.parquet"].gets.push_back(kt::scripted_response{.status = 404});
  scripts["e403.parquet"].gets.push_back(kt::scripted_response{.status = 403});
  scripts["e302.parquet"].gets.push_back(kt::scripted_response{.status = 302});
  scripts["chunked206.parquet"].gets.push_back(
    kt::scripted_response{.chunked_transfer_encoding = true});
  scripts["chunked-conflict.parquet"].gets.push_back(kt::scripted_response{
    .second_content_range = "bytes 3584-4095/8192", .chunked_transfer_encoding = true});

  kt::loopback_range_server server{data, {}, {}, std::move(scripts)};
  auto auth                    = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts               = make_http_opts();
  http_opts.authorizer         = auth;
  http_opts.footer_probe_bytes = 512U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  kx::OpenOptions open_opts;
  open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;

  // 404 -> HTTP 404, 0 HEAD.
  try {
    (void)ctx.open("s3://bkt/e404.parquet", open_opts);
    FAIL() << "expected 404";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), http::make_http_error(404U));
  }
  // 403 on control plane -> HTTP 403 immediately (NO 3x auth retry, 0 HEAD!).
  std::size_t const gets_before_403 = server.get_count();
  try {
    (void)ctx.open("s3://bkt/e403.parquet", open_opts);
    FAIL() << "expected 403";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), http::make_http_error(403U));
  }
  EXPECT_EQ(server.get_count() - gets_before_403, 1U);
  // 302 -> HTTP 302, 0 HEAD.
  try {
    (void)ctx.open("s3://bkt/e302.parquet", open_opts);
    FAIL() << "expected 302";
  } catch (std::system_error const& e) {
    EXPECT_EQ(e.code(), http::make_http_error(302U));
  }
  // Chunked 206 is terminal, including when conflicting ranges would otherwise allow HEAD.
  for (auto url : {"s3://bkt/chunked206.parquet", "s3://bkt/chunked-conflict.parquet"}) {
    try {
      (void)ctx.open(url, open_opts);
      FAIL() << "expected http_unsupported_framing";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), http::make_error_code(http::errc::http_unsupported_framing));
    }
  }
  EXPECT_EQ(server.head_count(), 0U);
}

TEST_F(HttpControlPlaneTest,
       single_probe_fallbacks_to_single_head_including_conflicting_content_range)
{
  auto const data = make_pattern(4096);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  // 200 OK (ignored Range)
  scripts["ok200.parquet"].gets.push_back(kt::scripted_response{.ignore_range = true});
  // Malformed Content-Range on 206
  scripts["badcr.parquet"].gets.push_back(kt::scripted_response{.malformed_content_range = true});
  // Unknown total (`/*`) on 206
  scripts["star.parquet"].gets.push_back(
    kt::scripted_response{.content_range = "bytes 3584-4095/*"});
  // Wrong range offset (prefix instead of suffix) on 206
  scripts["wrongoff.parquet"].gets.push_back(
    kt::scripted_response{.content_range = "bytes 0-511/4096"});
  // Conflicting duplicate Content-Range headers on 206
  scripts["dupcr.parquet"].gets.push_back(kt::scripted_response{
    .content_range = "bytes 3584-4095/4096", .second_content_range = "bytes 3584-4095/8192"});

  kt::range_fault_policy fault;
  fault.successful_head_etag = "\"fallback-head-etag\"";
  kt::loopback_range_server server{data, fault, {}, std::move(scripts)};

  auto http_opts               = make_http_opts();
  http_opts.footer_probe_bytes = 512U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  kx::OpenOptions open_opts;
  open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;

  for (std::string const key :
       {"ok200.parquet", "badcr.parquet", "star.parquet", "wrongoff.parquet", "dupcr.parquet"}) {
    std::size_t const heads_before = server.head_count();
    auto const obj                 = ctx.open(server.endpoint() + "/bkt/" + key, open_opts);
    EXPECT_EQ(obj.size(), data.size()) << key;
    EXPECT_EQ(obj.etag(), "\"fallback-head-etag\"") << key;
    EXPECT_EQ(obj.retained_bytes(), 0U) << key;
    EXPECT_FALSE(obj.host_read_is_local(0, 1)) << key;
    EXPECT_EQ(server.head_count() - heads_before, 1U) << key;
  }

  // Also verify 416 Range Not Satisfiable falls back to 1 HEAD.
  kt::range_fault_policy fault416;
  fault416.fail_range_with_416  = true;
  fault416.successful_head_etag = "\"empty-416-etag\"";
  kt::loopback_range_server server416{data, fault416};
  auto const obj416 = ctx.open(server416.endpoint() + "/bkt/empty.parquet", open_opts);
  EXPECT_EQ(obj416.size(), data.size());
  EXPECT_EQ(obj416.retained_bytes(), 0U);
  EXPECT_EQ(obj416.etag(), "\"empty-416-etag\"");
  EXPECT_EQ(server416.get_count(), 1U);
  EXPECT_EQ(server416.head_count(), 1U);
}

TEST_F(HttpControlPlaneTest, weak_etag_degrades_to_empty_and_warns_cleanly_across_opens)
{
  auto const data = make_pattern(1024);
  kt::range_fault_policy fault;
  fault.successful_get_etag  = "W/\"weak-etag\"";
  fault.successful_head_etag = "W/\"weak-etag\"";
  kt::loopback_range_server server{data, fault};

  kx::IoContext ctx{make_remote_only(make_http_opts())};
  kx::OpenOptions open_opts;
  open_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;

  for (int i = 0; i < 3; ++i) {
    auto const obj =
      ctx.open(server.endpoint() + "/bkt/weak.parquet?sig=secret" + std::to_string(i), open_opts);
    EXPECT_EQ(obj.size(), data.size());
    EXPECT_TRUE(obj.etag().empty());
    EXPECT_TRUE(obj.identity().empty());
    EXPECT_EQ(obj.retained_bytes(), data.size());
  }
}

// -------------------------------------------------------------------------------------------------
// 2. Batched resolve_footer_objects()

TEST_F(HttpControlPlaneTest, batch_resolve_validation_and_disabled_budget)
{
  std::vector<std::string> const one{"http://127.0.0.1:1/bkt/a.parquet"};
  std::vector<std::string> const empty;

  // Empty paths / empty callback -> invalid_argument.
  {
    kx::IoContext ctx{make_remote_only(make_http_opts())};
    EXPECT_THROW(ctx.resolve_footer_objects(empty, [](kx::FooterResolveResult) {}),
                 std::invalid_argument);
    std::function<void(kx::FooterResolveResult)> const null_cb;
    EXPECT_THROW(ctx.resolve_footer_objects(one, null_cb), std::invalid_argument);
  }

  // footer_resolve_max_inflight == 0 -> disabled -> invalid_argument.
  {
    auto http_opts                        = make_http_opts();
    http_opts.footer_resolve_max_inflight = 0U;
    kx::IoContext ctx{make_remote_only(http_opts)};
    EXPECT_THROW(ctx.resolve_footer_objects(one, [](kx::FooterResolveResult) {}),
                 std::invalid_argument);
  }

  // footer_resolve_stash_budget < footer_probe_bytes -> invalid_argument.
  {
    auto http_opts                        = make_http_opts();
    http_opts.footer_probe_bytes          = 1024U;
    http_opts.footer_resolve_stash_budget = 512U;
    kx::IoContext ctx{make_remote_only(http_opts)};
    EXPECT_THROW(ctx.resolve_footer_objects(one, [](kx::FooterResolveResult) {}),
                 std::invalid_argument);
  }
}

TEST_F(HttpControlPlaneTest, batch_resolve_s3_and_direct_leases_budget_shrink_and_stashless_objects)
{
  auto const data = make_pattern(8192);
  kt::range_fault_policy fault;
  fault.successful_get_etag = "\"batch-etag\"";
  kt::loopback_range_server server{data, fault};

  auto const small_data = make_pattern(250U, 0x11U);
  kt::loopback_range_server small_server{small_data, fault};

  auto auth                             = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts                        = make_http_opts();
  http_opts.authorizer                  = auth;
  http_opts.footer_probe_bytes          = 1024U;
  http_opts.footer_resolve_max_inflight = 2U;
  http_opts.footer_resolve_stash_budget = 2048U;

  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    "s3://bkt/f0.parquet",
    server.endpoint() + "/bkt/f1.parquet",
    small_server.endpoint() + "/bkt/small.parquet",
    "s3://bkt/f3.parquet",
  };

  std::vector<std::size_t> seen_counts(paths.size(), 0U);
  std::size_t small_reserved_observed = 999999U;

  ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    ASSERT_LT(r.index, paths.size());
    ++seen_counts[r.index];
    EXPECT_EQ(r.path, paths[r.index]);
    ASSERT_EQ(r.error, nullptr);
    EXPECT_EQ(r.object.retained_bytes(), 0U);  // always stashless!
    EXPECT_FALSE(r.object.host_read_is_local(0, 1));
    EXPECT_EQ(r.object.etag(), "\"batch-etag\"");
    ASSERT_NE(r.owner, nullptr);
    if (r.index == 2U) {
      EXPECT_EQ(r.object.size(), small_data.size());
      EXPECT_EQ(r.window_lo, 0U);
      EXPECT_EQ(r.footer.size(), small_data.size());
      EXPECT_EQ(std::memcmp(r.footer.data(), small_data.data(), small_data.size()), 0);
      small_reserved_observed = ctx.footer_stash_reserved_bytes();
    } else {
      EXPECT_EQ(r.object.size(), data.size());
      EXPECT_EQ(r.window_lo, data.size() - 1024U);
      EXPECT_EQ(r.footer.size(), 1024U);
      EXPECT_EQ(std::memcmp(r.footer.data(), data.data() + r.window_lo, 1024U), 0);
    }
    EXPECT_LE(ctx.footer_stash_reserved_bytes(), http_opts.footer_resolve_stash_budget);
    // Dropping `r` at end of callback releases the lease immediately.
  });

  for (std::size_t i = 0; i < paths.size(); ++i) {
    EXPECT_EQ(seen_counts[i], 1U) << "index " << i;
  }
  EXPECT_LE(small_reserved_observed, 250U + 1024U);  // shrunk from 1024 to 250
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
  EXPECT_GT(ctx.footer_stash_reserved_peak_bytes(), 0U);
  EXPECT_LE(ctx.footer_stash_reserved_peak_bytes(), http_opts.footer_resolve_stash_budget);
  EXPECT_EQ(server.head_count(), 0U);
  EXPECT_EQ(small_server.head_count(), 0U);
}

TEST_F(HttpControlPlaneTest, batch_resolve_zero_probe_bytes_uses_head_only)
{
  auto const data = make_pattern(2048);
  kt::loopback_range_server server{data};

  auto http_opts                        = make_http_opts();
  http_opts.footer_probe_bytes          = 0U;
  http_opts.footer_resolve_stash_budget = 0U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    server.endpoint() + "/bkt/a.parquet",
    server.endpoint() + "/bkt/b.parquet",
  };
  std::size_t delivered = 0;
  ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    ++delivered;
    ASSERT_EQ(r.error, nullptr);
    EXPECT_EQ(r.object.size(), data.size());
    EXPECT_EQ(r.object.retained_bytes(), 0U);
    EXPECT_EQ(r.owner, nullptr);
    EXPECT_TRUE(r.footer.empty());
    EXPECT_EQ(r.window_lo, 0U);
  });
  EXPECT_EQ(delivered, 2U);
  EXPECT_EQ(server.get_count(), 0U);
  EXPECT_EQ(server.head_count(), 2U);
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest, batch_resolve_retry_503_conflicting_cr_fallbacks_and_direct_errors)
{
  auto const data = make_pattern(4096);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  // 0: 503 -> 206 retry-first recovery (0 HEAD)
  scripts["retry.parquet"].gets.push_back(kt::scripted_response{.status = 503});
  scripts["retry.parquet"].gets.push_back(kt::scripted_response{.status = 0, .etag = "\"ok\""});
  // 1: conflicting duplicate Content-Range on 206 -> HEAD fallback (0 stash, 0 leaked budget)
  scripts["dupcr.parquet"].gets.push_back(kt::scripted_response{
    .content_range = "bytes 3584-4095/4096", .second_content_range = "bytes 3584-4095/9999"});
  // 2: 200 ignore-range -> HEAD fallback
  scripts["ok200.parquet"].gets.push_back(kt::scripted_response{.ignore_range = true});
  // 3: 404 -> direct error (0 HEAD)
  scripts["e404.parquet"].gets.push_back(kt::scripted_response{.status = 404});
  // 4: chunked 206 -> direct error http_unsupported_framing (0 HEAD)
  scripts["chunked.parquet"].gets.push_back(kt::scripted_response{
    .second_content_range = "bytes 3584-4095/8192", .chunked_transfer_encoding = true});

  kt::loopback_range_server server{data, {}, {}, std::move(scripts)};
  auto http_opts                        = make_http_opts();
  http_opts.max_retry_attempts          = 3U;
  http_opts.footer_probe_bytes          = 512U;
  http_opts.footer_resolve_max_inflight = 2U;
  http_opts.footer_resolve_stash_budget = 1024U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    server.endpoint() + "/bkt/retry.parquet",
    server.endpoint() + "/bkt/dupcr.parquet",
    server.endpoint() + "/bkt/ok200.parquet",
    server.endpoint() + "/bkt/e404.parquet",
    server.endpoint() + "/bkt/chunked.parquet",
  };
  std::vector<kx::FooterResolveResult> results(paths.size());
  std::vector<std::size_t> counts(paths.size(), 0U);

  ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    ASSERT_LT(r.index, paths.size());
    ++counts[r.index];
    results[r.index] = std::move(r);
  });

  for (std::size_t i = 0; i < paths.size(); ++i) {
    EXPECT_EQ(counts[i], 1U);
  }
  // 0: recovered 206
  ASSERT_EQ(results[0].error, nullptr);
  EXPECT_EQ(results[0].object.size(), data.size());
  EXPECT_NE(results[0].owner, nullptr);
  EXPECT_EQ(results[0].footer.size(), 512U);
  // 1 & 2: HEAD fallback
  for (std::size_t idx : {1U, 2U}) {
    ASSERT_EQ(results[idx].error, nullptr) << idx;
    EXPECT_EQ(results[idx].object.size(), data.size()) << idx;
    EXPECT_EQ(results[idx].owner, nullptr) << idx;
    EXPECT_TRUE(results[idx].footer.empty()) << idx;
  }
  // 3: 404 direct error
  ASSERT_NE(results[3].error, nullptr);
  EXPECT_EQ(error_code_of(results[3].error), http::make_http_error(404U));
  // 4: chunked 206 direct error
  ASSERT_NE(results[4].error, nullptr);
  EXPECT_EQ(error_code_of(results[4].error),
            http::make_error_code(http::errc::http_unsupported_framing));

  // Only `dupcr.parquet` and `ok200.parquet` issued HEADs (2 total).
  EXPECT_EQ(server.head_count(), 2U);

  // Release stored result owners and confirm 0 reserved bytes.
  results.clear();
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest, batch_resolve_mixed_isolation_and_s3_static_header_blacklist)
{
  auto const data = make_pattern(2048);
  kt::loopback_range_server server{data};
  auto auth                    = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts               = make_http_opts();
  http_opts.authorizer         = auth;
  http_opts.footer_probe_bytes = 512U;
  // Authorization is valid for direct http(s)://, but forbidden by S3 static-header blacklist!
  http_opts.default_headers = {{"Authorization", "Bearer direct-token"}};

  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    "s3://bkt/blocked-0.parquet",  // 0: S3 blacklist violation -> invalid_argument (0 S3 IO)
    server.endpoint() + "/bkt/ok-1.parquet",  // 1: valid direct HTTP -> succeeds!
    "/tmp/local-file.parquet",                // 2: local scheme -> invalid_argument
    "gs://other/bucket.parquet",              // 3: unsupported scheme -> invalid_argument
    "s3://bkt/blocked-4.parquet",  // 4: S3 blacklist violation -> invalid_argument (0 S3 IO)
    server.endpoint() + "/bkt/ok-5.parquet",  // 5: valid direct HTTP -> succeeds!
  };

  std::vector<std::size_t> counts(paths.size(), 0U);
  std::vector<std::exception_ptr> errors(paths.size());
  std::vector<std::size_t> sizes(paths.size(), 0U);

  ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    ASSERT_LT(r.index, paths.size());
    ++counts[r.index];
    EXPECT_EQ(r.path, paths[r.index]);
    errors[r.index] = r.error;
    sizes[r.index]  = r.object.size();
  });

  for (std::size_t i = 0; i < paths.size(); ++i) {
    EXPECT_EQ(counts[i], 1U) << "index " << i;
  }
  EXPECT_EQ(auth->authorize_calls(), 0U);  // ZERO S3 outbound traffic!
  EXPECT_EQ(server.get_count(), 2U);       // ONLY the 2 valid direct HTTP paths!

  for (std::size_t idx : {0U, 2U, 3U, 4U}) {
    ASSERT_NE(errors[idx], nullptr) << idx;
    EXPECT_THROW(std::rethrow_exception(errors[idx]), std::invalid_argument) << idx;
  }
  for (std::size_t idx : {1U, 5U}) {
    EXPECT_EQ(errors[idx], nullptr) << idx;
    EXPECT_EQ(sizes[idx], data.size()) << idx;
  }
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest, batch_resolve_owner_outlives_close_and_context_destruction)
{
  auto const data = make_pattern(4096, 0x73U);
  kt::loopback_range_server server{data};

  std::shared_ptr<std::byte const> retained_owner;
  std::span<std::byte const> retained_footer;
  std::size_t retained_lo = 0;

  {
    auto http_opts               = make_http_opts();
    http_opts.footer_probe_bytes = 1024U;
    kx::IoContext ctx{make_remote_only(http_opts)};

    std::vector<std::string> const paths{server.endpoint() + "/bkt/a.parquet"};
    ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
      ASSERT_EQ(r.error, nullptr);
      retained_owner  = std::move(r.owner);
      retained_footer = r.footer;
      retained_lo     = r.window_lo;
    });
    EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 1024U);
    ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
  }
  // IoContext is now destroyed; `retained_owner` must keep `retained_footer` valid and readable!
  ASSERT_NE(retained_owner, nullptr);
  ASSERT_EQ(retained_footer.size(), 1024U);
  EXPECT_EQ(retained_lo, data.size() - 1024U);
  EXPECT_EQ(std::memcmp(retained_footer.data(), data.data() + retained_lo, 1024U), 0);
  retained_owner.reset();
}

TEST_F(HttpControlPlaneTest, batch_resolve_external_held_owner_unblocked_by_close)
{
  auto const data = make_pattern(4096, 0x42U);
  kt::loopback_range_server server{data};

  auto http_opts                        = make_http_opts();
  http_opts.footer_probe_bytes          = 1024U;
  http_opts.footer_resolve_max_inflight = 1U;
  http_opts.footer_resolve_stash_budget = 1024U;  // holds exactly 1 probe window!

  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    server.endpoint() + "/bkt/p0.parquet",
    server.endpoint() + "/bkt/p1.parquet",
    server.endpoint() + "/bkt/p2.parquet",
  };

  std::atomic<bool> first_delivered{false};
  std::atomic<bool> abort_closer{false};
  std::shared_ptr<std::byte const> held_owner;
  std::span<std::byte const> held_footer;
  std::vector<std::size_t> counts(paths.size(), 0U);
  std::vector<std::exception_ptr> errors(paths.size());

  ScopedThread closer;
  struct CloserUnblockGuard {
    std::atomic<bool>* delivered;
    std::atomic<bool>* abort_flag;
    ~CloserUnblockGuard() noexcept
    {
      abort_flag->store(true, std::memory_order_release);
      delivered->store(true, std::memory_order_release);
    }
  } closer_unblock{&first_delivered, &abort_closer};

  closer.start([&] {
    ASSERT_TRUE(wait_until([&] {
      return first_delivered.load(std::memory_order_acquire) ||
             abort_closer.load(std::memory_order_acquire);
    }));
    if (abort_closer.load(std::memory_order_acquire)) { return; }
    // Give the batch thread a moment to block inside `FooterBudget::acquire()` for entry 1.
    std::this_thread::sleep_for(30ms);
    ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
  });

  ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    ASSERT_LT(r.index, paths.size());
    ++counts[r.index];
    errors[r.index] = r.error;
    if (r.index == 0U && r.error == nullptr) {
      held_owner  = std::move(r.owner);
      held_footer = r.footer;
      first_delivered.store(true, std::memory_order_release);
    }
  });

  closer.join();

  for (std::size_t i = 0; i < paths.size(); ++i) {
    EXPECT_EQ(counts[i], 1U) << "index " << i;
  }
  EXPECT_EQ(errors[0], nullptr);
  ASSERT_NE(held_owner, nullptr);
  EXPECT_EQ(std::memcmp(held_footer.data(), data.data() + (data.size() - 1024U), 1024U), 0);
  for (std::size_t idx : {1U, 2U}) {
    ASSERT_NE(errors[idx], nullptr) << idx;
    EXPECT_EQ(error_code_of(errors[idx]), std::make_error_code(std::errc::operation_canceled))
      << idx;
  }
  held_owner.reset();
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest, stop_discards_undelivered_footer_success)
{
  kt::loopback_range_server server{make_pattern(4096)};
  for (bool const close_context : {false, true}) {
    auto opts                        = make_http_opts();
    opts.footer_probe_bytes          = 512;
    opts.footer_resolve_max_inflight = 2;
    kx::IoContext ctx{make_remote_only(opts)};
    std::array<std::string, 2> paths{server.endpoint() + "/a", server.endpoint() + "/b"};
    std::stop_source stop;
    std::optional<decltype(kt::start(ctx.close()))> closing;
    std::size_t calls = 0;
    ctx.resolve_footer_objects(
      paths,
      [&](kx::FooterResolveResult result) {
        if (++calls == 1) {
          ASSERT_TRUE(result.owner);
          ASSERT_TRUE(wait_until([&] { return ctx.http_stats().control_requests == 2; }, 5s));
          if (close_context) {
            closing.emplace(kt::start(ctx.close()));
          } else {
            stop.request_stop();
          }
          EXPECT_EQ(result.footer.size(), 512U);
        } else {
          EXPECT_EQ(error_code_of(result.error),
                    std::make_error_code(std::errc::operation_canceled));
          EXPECT_FALSE(result.object);
          EXPECT_FALSE(result.owner);
          EXPECT_TRUE(result.footer.empty());
        }
      },
      stop.get_token());
    EXPECT_EQ(calls, 2U);
    EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
    if (closing) { EXPECT_TRUE(closing->wait(5s).succeeded()); }
  }
}

TEST_F(HttpControlPlaneTest, batch_resolve_stop_token_pre_canceled_mid_batch_and_fifo_queued)
{
  auto const data = make_pattern(4096);
  auto control    = std::make_shared<kt::range_response_control>();
  kt::response_release_guard release_guard{control};
  kt::range_fault_policy fault;
  fault.body.hold_after_bytes = 0U;
  fault.body.control          = control;
  kt::loopback_range_server server{data, fault};

  auto http_opts                        = make_http_opts();
  http_opts.footer_probe_bytes          = 512U;
  http_opts.footer_resolve_max_inflight = 2U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    server.endpoint() + "/bkt/a.parquet",
    server.endpoint() + "/bkt/b.parquet",
    server.endpoint() + "/bkt/c.parquet",
  };

  // 1. Pre-canceled token delivers `operation_canceled` for all entries with 0 requests.
  {
    std::stop_source ss;
    ss.request_stop();
    std::size_t canceled_count = 0;
    ctx.resolve_footer_objects(
      paths,
      [&](kx::FooterResolveResult r) {
        ASSERT_NE(r.error, nullptr);
        EXPECT_EQ(error_code_of(r.error), std::make_error_code(std::errc::operation_canceled));
        ++canceled_count;
      },
      ss.get_token());
    EXPECT_EQ(canceled_count, paths.size());
    EXPECT_EQ(server.get_count(), 0U);
  }

  // 2. Batch 1 holds in-flight; Batch 2 queues behind it in FIFO and gets canceled while queued;
  //    then Batch 1 gets canceled mid-flight.
  std::stop_source ss1;
  std::stop_source ss2;
  std::atomic<std::size_t> b1_count{0};
  std::atomic<std::size_t> b2_count{0};
  std::atomic<std::size_t> b2_canceled{0};

  ScopedThread t1;
  ScopedThread t2;
  struct StopBatchUnblockGuard {
    std::stop_source* s1;
    std::stop_source* s2;
    kt::range_response_control* ctrl;
    ~StopBatchUnblockGuard() noexcept
    {
      s2->request_stop();
      s1->request_stop();
      ctrl->release_all();
    }
  } stop_unblock{&ss1, &ss2, control.get()};

  t1.start([&] {
    ctx.resolve_footer_objects(
      paths,
      [&](kx::FooterResolveResult) { b1_count.fetch_add(1U, std::memory_order_relaxed); },
      ss1.get_token());
  });
  ASSERT_TRUE(control->wait_for_holds(2U, 5s));

  t2.start([&] {
    ctx.resolve_footer_objects(
      paths,
      [&](kx::FooterResolveResult r) {
        b2_count.fetch_add(1U, std::memory_order_relaxed);
        if (error_code_of(r.error) == std::make_error_code(std::errc::operation_canceled)) {
          b2_canceled.fetch_add(1U, std::memory_order_relaxed);
        }
      },
      ss2.get_token());
  });
  std::this_thread::sleep_for(30ms);

  // Cancel queued Batch 2 while Batch 1 is still active.
  ss2.request_stop();
  t2.join();
  EXPECT_EQ(b2_count.load(), paths.size());
  EXPECT_EQ(b2_canceled.load(), paths.size());

  // Cancel active Batch 1 mid-flight and release server hold.
  ss1.request_stop();
  control->release_all();
  t1.join();
  EXPECT_EQ(b1_count.load(), paths.size());
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest, batch_resolve_fifo_serialization_preserves_order_without_interleaving)
{
  auto const data = make_pattern(2048);
  auto control    = std::make_shared<kt::range_response_control>();
  kt::response_release_guard release_guard{control};
  kt::range_fault_policy fault;
  fault.body.hold_after_bytes = 0U;
  fault.body.control          = control;
  kt::loopback_range_server server{data, fault};

  auto http_opts                        = make_http_opts();
  http_opts.footer_probe_bytes          = 512U;
  http_opts.footer_resolve_max_inflight = 1U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const batch_paths{
    server.endpoint() + "/bkt/p0.parquet",
    server.endpoint() + "/bkt/p1.parquet",
  };

  std::mutex log_mtx;
  std::vector<int> completion_log;
  auto& remote = dynamic_cast<kx::detail::HttpTransport&>(
    *kx::detail::IoContextAccess::impl(ctx).get_remote_transport());

  ScopedThread t1;
  ScopedThread t2;
  ScopedThread t3;
  struct FifoUnblockGuard {
    kt::range_response_control* ctrl;
    ~FifoUnblockGuard() noexcept { ctrl->release_all(); }
  } fifo_unblock{control.get()};

  t1.start([&] {
    ctx.resolve_footer_objects(batch_paths, [&](kx::FooterResolveResult r) {
      ASSERT_EQ(r.error, nullptr);
      std::lock_guard lk{log_mtx};
      completion_log.push_back(1);
    });
  });
  ASSERT_TRUE(control->wait_for_holds(1U, 5s));

  t2.start([&] {
    ctx.resolve_footer_objects(batch_paths, [&](kx::FooterResolveResult r) {
      ASSERT_EQ(r.error, nullptr);
      std::lock_guard lk{log_mtx};
      completion_log.push_back(2);
    });
  });
  ASSERT_TRUE(wait_until([&] { return remote.queued_batches_for_testing() == 1U; }));

  t3.start([&] {
    ctx.resolve_footer_objects(batch_paths, [&](kx::FooterResolveResult r) {
      ASSERT_EQ(r.error, nullptr);
      std::lock_guard lk{log_mtx};
      completion_log.push_back(3);
    });
  });
  ASSERT_TRUE(wait_until([&] { return remote.queued_batches_for_testing() == 2U; }));

  control->release_all();
  t1.join();
  t2.join();
  t3.join();

  EXPECT_EQ(completion_log, (std::vector<int>{1, 1, 2, 2, 3, 3}));
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest,
       batch_resolve_callback_exception_drains_suppresses_secondary_and_rethrows)
{
  auto const data = make_pattern(2048);
  kt::loopback_range_server server{data};

  auto http_opts                        = make_http_opts();
  http_opts.footer_probe_bytes          = 512U;
  http_opts.footer_resolve_max_inflight = 2U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  std::vector<std::string> const paths{
    server.endpoint() + "/bkt/a.parquet",
    server.endpoint() + "/bkt/b.parquet",
    server.endpoint() + "/bkt/c.parquet",
    server.endpoint() + "/bkt/d.parquet",
  };

  std::vector<std::size_t> seen(paths.size(), 0U);
  std::vector<std::exception_ptr> post_throw_errors;
  post_throw_errors.reserve(paths.size());
  std::size_t call_num = 0U;

  try {
    ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
      ASSERT_LT(r.index, paths.size());
      ++seen[r.index];
      ++call_num;
      if (call_num == 1U) { throw std::runtime_error("first-callback-boom"); }
      post_throw_errors.push_back(r.error);
      // Secondary throw during cancel sweep must be suppressed!
      throw std::runtime_error("secondary-callback-boom");
    });
    FAIL() << "expected first-callback-boom";
  } catch (std::runtime_error const& e) {
    EXPECT_STREQ(e.what(), "first-callback-boom");
  }

  for (std::size_t i = 0; i < paths.size(); ++i) {
    EXPECT_EQ(seen[i], 1U) << "index " << i;
  }
  ASSERT_EQ(post_throw_errors.size(), paths.size() - 1U);
  for (std::size_t i = 0; i < post_throw_errors.size(); ++i) {
    ASSERT_NE(post_throw_errors[i], nullptr) << "swept item " << i;
    EXPECT_EQ(error_code_of(post_throw_errors[i]),
              std::make_error_code(std::errc::operation_canceled))
      << "swept item " << i;
  }
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
}

TEST_F(HttpControlPlaneTest, batch_resolve_reentry_rejected_same_context_and_cross_context_ab_ba)
{
  auto const data = make_pattern(2048);
  kt::loopback_range_server server{data};

  auto http_opts               = make_http_opts();
  http_opts.footer_probe_bytes = 512U;
  kx::IoContext ctx_a{make_remote_only(http_opts)};
  kx::IoContext ctx_b{make_remote_only(http_opts)};

  std::vector<std::string> const paths{server.endpoint() + "/bkt/a.parquet"};

  // 1. Same-context re-entry inside on_result throws std::logic_error synchronously.
  bool same_ctx_rejected = false;
  ctx_a.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
    ASSERT_EQ(r.error, nullptr);
    EXPECT_THROW(ctx_a.resolve_footer_objects(paths, [](kx::FooterResolveResult) {}),
                 std::logic_error);
    same_ctx_rejected = true;
  });
  EXPECT_TRUE(same_ctx_rejected);

  // 2. Two-thread AB-BA cross-context mutual re-entry inside on_result rejects both immediately
  //    without acquiring the other context's FIFO lock (zero deadlock!).
  std::atomic<int> arrived{0};
  std::atomic<bool> a_rejected{false};
  std::atomic<bool> b_rejected{false};

  ScopedThread ta;
  ScopedThread tb;
  struct BarrierUnblockGuard {
    std::atomic<int>* arrived_count;
    ~BarrierUnblockGuard() noexcept { arrived_count->store(2, std::memory_order_release); }
  } barrier_unblock{&arrived};

  ta.start([&] {
    ctx_a.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
      ASSERT_EQ(r.error, nullptr);
      arrived.fetch_add(1, std::memory_order_acq_rel);
      ASSERT_TRUE(wait_until([&] { return arrived.load(std::memory_order_acquire) >= 2; }));
      try {
        ctx_b.resolve_footer_objects(paths, [](kx::FooterResolveResult) {});
      } catch (std::logic_error const&) {
        a_rejected.store(true, std::memory_order_release);
      }
    });
  });

  tb.start([&] {
    ctx_b.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) {
      ASSERT_EQ(r.error, nullptr);
      arrived.fetch_add(1, std::memory_order_acq_rel);
      ASSERT_TRUE(wait_until([&] { return arrived.load(std::memory_order_acquire) >= 2; }));
      try {
        ctx_a.resolve_footer_objects(paths, [](kx::FooterResolveResult) {});
      } catch (std::logic_error const&) {
        b_rejected.store(true, std::memory_order_release);
      }
    });
  });

  ta.join();
  tb.join();
  EXPECT_TRUE(a_rejected.load());
  EXPECT_TRUE(b_rejected.load());
}

TEST_F(HttpControlPlaneTest, worker_thread_reentry_rejects_blocking_control_plane_local_and_http)
{
  auto const data = make_pattern(4096);
  kt::loopback_range_server server{data};
  auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts       = make_http_opts();
  http_opts.authorizer = auth;

  kx::IoContext target_ctx{make_remote_only(http_opts)};
  std::string const target_url = server.endpoint() + "/bkt/target.parquet";
  std::vector<std::string> const batch_paths{target_url};

  struct ProbeState {
    kx::IoContext* target{nullptr};
    std::string const* url{nullptr};
    std::vector<std::string> const* paths{nullptr};
    std::atomic<bool> invoked{false};
    std::atomic<bool> open_rejected{false};
    std::atomic<bool> open_probe_rejected{false};
    std::atomic<bool> list_paged_rejected{false};
    std::atomic<bool> list_rejected{false};
    std::atomic<bool> batch_rejected{false};
  };

  auto check_from_worker = [](std::span<kx::ReadyChunk const>, void* user) noexcept {
    auto& st = *static_cast<ProbeState*>(user);
    st.invoked.store(true, std::memory_order_relaxed);
    try {
      (void)st.target->open(*st.url);
    } catch (std::logic_error const&) {
      st.open_rejected.store(true, std::memory_order_relaxed);
    } catch (...) {
    }
    try {
      kx::OpenOptions probe_opts;
      probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
      (void)st.target->open(*st.url, probe_opts);
    } catch (std::logic_error const&) {
      st.open_probe_rejected.store(true, std::memory_order_relaxed);
    } catch (...) {
    }
    try {
      st.target->list_objects_paged(
        "bkt", "", 10, [](kx::ListObjectsV2Page const&) { return true; });
    } catch (std::logic_error const&) {
      st.list_paged_rejected.store(true, std::memory_order_relaxed);
    } catch (...) {
    }
    try {
      (void)st.target->list_objects("bkt", "");
    } catch (std::logic_error const&) {
      st.list_rejected.store(true, std::memory_order_relaxed);
    } catch (...) {
    }
    try {
      st.target->resolve_footer_objects(*st.paths, [](kx::FooterResolveResult) {});
    } catch (std::logic_error const&) {
      st.batch_rejected.store(true, std::memory_order_relaxed);
    } catch (...) {
    }
  };

  // 1. From HTTP reactor worker thread (via `on_chunk_ready`).
  {
    kx::IoContext http_src{make_remote_only(http_opts)};
    auto const obj = http_src.open(target_url);
    std::vector<std::uint8_t> buf(4096);
    std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, 4096}, buf.data()}};
    ProbeState st{&target_ctx, &target_url, &batch_paths};
    auto const res = kt::wait_for(
      http_src.batch_read(obj, slices, {}, kx::ReadyChunkCallback{check_from_worker, &st}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_TRUE(st.invoked.load());
    EXPECT_TRUE(st.open_rejected.load());
    EXPECT_TRUE(st.open_probe_rejected.load());
    EXPECT_TRUE(st.list_paged_rejected.load());
    EXPECT_TRUE(st.list_rejected.load());
    EXPECT_TRUE(st.batch_rejected.load());
  }

  // 2. From local `io_uring` reactor worker thread (via `on_chunk_ready`).
  {
    kt::TempDir dir;
    auto const file_path = dir.path() / "local.bin";
    {
      std::ofstream out{file_path, std::ios::binary};
      out.write(reinterpret_cast<char const*>(data.data()),
                static_cast<std::streamsize>(data.size()));
    }
    kx::IoContextOptions local_opts;
    local_opts.io_uring.num_reactors = 1;
    kx::IoContext local_src{local_opts};
    auto const obj = local_src.open(file_path.string());
    std::vector<std::uint8_t> buf(4096);
    std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, 4096}, buf.data()}};
    ProbeState st{&target_ctx, &target_url, &batch_paths};
    auto const res = kt::wait_for(
      local_src.batch_read(obj, slices, {}, kx::ReadyChunkCallback{check_from_worker, &st}));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_TRUE(st.invoked.load());
    EXPECT_TRUE(st.open_rejected.load());
    EXPECT_TRUE(st.open_probe_rejected.load());
    EXPECT_TRUE(st.list_paged_rejected.load());
    EXPECT_TRUE(st.list_rejected.load());
    EXPECT_TRUE(st.batch_rejected.load());
  }
}

// -------------------------------------------------------------------------------------------------
// 3. S3 ListObjectsV2 (`list_objects_paged`, `list_objects`, `list_max_matches`)

TEST_F(HttpControlPlaneTest, list_objects_pagination_chunked_clamping_and_early_stop)
{
  kt::range_fault_policy fault;
  fault.chunked_list    = true;  // verify chunked XML decoding works on LIST!
  fault.custom_list_xml = [](std::string const& target) -> std::string {
    if (target.find("continuation-token=tok1") == std::string::npos) {
      return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
             "<ListBucketResult>"
             "<IsTruncated>true</IsTruncated>"
             "<NextContinuationToken>tok1</NextContinuationToken>"
             "<Contents><Key>p/a.parquet</Key><Size>100</Size></Contents>"
             "<Contents><Key>p/b.parquet</Key><Size>200</Size></Contents>"
             "</ListBucketResult>";
    }
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
           "<ListBucketResult>"
           "<IsTruncated>false</IsTruncated>"
           "<Contents><Key>p/c.parquet</Key><Size>300</Size></Contents>"
           "</ListBucketResult>";
  };
  kt::loopback_range_server server{make_pattern(64), fault};

  auto auth                  = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts             = make_http_opts();
  http_opts.authorizer       = auth;
  http_opts.list_max_matches = 500U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  EXPECT_EQ(ctx.list_max_matches(), 500U);

  // Full multi-page listing + page_size=0 clamped to max-keys=1000.
  auto const entries = ctx.list_objects("mybucket", "p/", /*page_size=*/0U);
  ASSERT_EQ(entries.size(), 3U);
  EXPECT_EQ(entries[0].key, "p/a.parquet");
  EXPECT_EQ(entries[0].size, 100U);
  EXPECT_EQ(entries[1].key, "p/b.parquet");
  EXPECT_EQ(entries[1].size, 200U);
  EXPECT_EQ(entries[2].key, "p/c.parquet");
  EXPECT_EQ(entries[2].size, 300U);
  auto const targets = server.list_targets();
  ASSERT_EQ(targets.size(), 2U);
  EXPECT_NE(targets[0].find("max-keys=1000"), std::string::npos) << targets[0];

  // Early stop when `sink` returns false -> fetches ONLY page 1 (never fetches page 2!).
  std::size_t const list_before = server.list_count();
  std::size_t pages_seen        = 0;
  ctx.list_objects_paged("mybucket", "p/", 5000U, [&](kx::ListObjectsV2Page const& page) {
    ++pages_seen;
    EXPECT_EQ(page.entries.size(), 2U);
    return false;
  });
  EXPECT_EQ(pages_seen, 1U);
  EXPECT_EQ(server.list_count() - list_before, 1U);
  EXPECT_NE(server.list_targets().back().find("max-keys=1000"), std::string::npos);
}

TEST_F(HttpControlPlaneTest, list_objects_fail_closed_validation_caps_tokens_and_s3_blacklist)
{
  // 1. Validation & S3 static header blacklist.
  {
    kt::loopback_range_server server{make_pattern(64)};
    auto auth                 = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts            = make_http_opts();
    http_opts.authorizer      = auth;
    http_opts.default_headers = {{"X-Amz-Security-Token", "bad"}};
    kx::IoContext ctx{make_remote_only(http_opts)};

    EXPECT_THROW((void)ctx.list_objects("", "p/"), std::invalid_argument);
    EXPECT_THROW(
      ctx.list_objects_paged("bkt", "p/", 10, std::function<bool(kx::ListObjectsV2Page const&)>{}),
      std::invalid_argument);
    EXPECT_THROW((void)ctx.list_objects("bkt", "p/", 10, 0U), std::invalid_argument);
    EXPECT_THROW((void)ctx.list_objects("bkt", "p/", 10, std::nullopt, 0U), std::invalid_argument);
    // S3 static-header blacklist rejected BEFORE sending any network request.
    EXPECT_THROW((void)ctx.list_objects("bkt", "p/"), std::invalid_argument);
    EXPECT_EQ(server.list_count(), 0U);
  }

  // 2. Exceeding max_keys and max_scanned throws instead of silently truncating.
  {
    kt::range_fault_policy fault;
    fault.custom_list_xml = [](std::string const&) {
      return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
             "<ListBucketResult><IsTruncated>false</IsTruncated>"
             "<Contents><Key>a</Key><Size>1</Size></Contents>"
             "<Contents><Key>b</Key><Size>2</Size></Contents>"
             "<Contents><Key>c</Key><Size>3</Size></Contents>"
             "</ListBucketResult>";
    };
    kt::loopback_range_server server{make_pattern(64), fault};
    auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts       = make_http_opts();
    http_opts.authorizer = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    EXPECT_THROW((void)ctx.list_objects("bkt", "", 10, /*max_keys=*/2U), std::runtime_error);
    EXPECT_THROW((void)ctx.list_objects("bkt", "", 10, std::nullopt, /*max_scanned=*/2U),
                 std::runtime_error);
  }

  // 3. Repeated/cyclic continuation token fails closed.
  {
    kt::range_fault_policy fault;
    fault.custom_list_xml = [](std::string const&) {
      return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
             "<ListBucketResult><IsTruncated>true</IsTruncated>"
             "<NextContinuationToken>same-tok</NextContinuationToken>"
             "<Contents><Key>a</Key><Size>1</Size></Contents>"
             "</ListBucketResult>";
    };
    kt::loopback_range_server server{make_pattern(64), fault};
    auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts       = make_http_opts();
    http_opts.authorizer = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    EXPECT_THROW((void)ctx.list_objects("bkt", ""), std::runtime_error);
  }

  // 4. Truncated page without continuation token fails closed.
  {
    kt::range_fault_policy fault;
    fault.custom_list_xml = [](std::string const&) {
      return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
             "<ListBucketResult><IsTruncated>true</IsTruncated>"
             "<Contents><Key>a</Key><Size>1</Size></Contents>"
             "</ListBucketResult>";
    };
    kt::loopback_range_server server{make_pattern(64), fault};
    auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts       = make_http_opts();
    http_opts.authorizer = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    EXPECT_THROW((void)ctx.list_objects("bkt", ""), std::runtime_error);
  }

  // 5. HTTP 403 on LIST surfaces immediately as HTTP 403 (0 retries).
  {
    kt::range_fault_policy fault;
    fault.list_fail_status = 403;
    kt::loopback_range_server server{make_pattern(64), fault};
    auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts       = make_http_opts();
    http_opts.authorizer = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    try {
      (void)ctx.list_objects("bkt", "");
      FAIL() << "expected HTTP 403";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), http::make_http_error(403U));
    }
    EXPECT_EQ(server.list_count(), 1U);
  }
}

// -------------------------------------------------------------------------------------------------
// 4. warmup(), upkeep_http1, and aggregated http_stats()

TEST_F(HttpControlPlaneTest, warmup_accepts_s3_variants_throttles_and_skips_policy_violations)
{
  kt::loopback_range_server server{make_pattern(64)};

  // 1. Valid warmup across `s3://bucket`, `s3://bucket/`, `s3://bucket/key`, non-s3 no-op,
  //    and throttle when `conn_max_age == 0` (falls back to 60s throttle).
  {
    auto auth                 = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts            = make_http_opts(/*num_reactors=*/2);
    http_opts.max_connections = 2;
    http_opts.conn_max_age    = 0s;  // falls back to 60s throttle
    http_opts.authorizer      = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    // Non-S3 inputs are silent no-ops.
    ctx.warmup("http://127.0.0.1:8080/bkt/key");
    ctx.warmup("/tmp/local");
    ctx.warmup("s3://");
    EXPECT_EQ(ctx.http_stats().warmups, 0U);

    ctx.warmup("s3://warm-bkt");
    ASSERT_TRUE(wait_until([&] { return server.list_count() >= 4U; }));  // 2 reactors x 2 slots
    auto const after_first = server.list_count();
    EXPECT_GE(ctx.http_stats().warmups, 4U);
    auto const targets = server.list_targets();
    ASSERT_FALSE(targets.empty());
    EXPECT_NE(targets.front().find("list-type=2&max-keys=0"), std::string::npos) << targets.front();

    // Subsequent warmups for the same bucket (via slash or object key) are throttled!
    ctx.warmup("s3://warm-bkt/");
    ctx.warmup("s3://warm-bkt/dir/file.parquet");
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(server.list_count(), after_first);
  }

  // 1b. Positively verify `s3://bucket/` and `s3://bucket/key` variants each trigger a 0-key LIST
  //     for the extracted bucket on fresh `IoContext` instances.
  struct WarmupVariant {
    char const* input;
    char const* expected_target;
  };
  for (auto const& variant : {
         WarmupVariant{"s3://bkt-slash/", "/bkt-slash/?list-type=2&max-keys=0"},
         WarmupVariant{"s3://bkt-key/dir/file.parquet", "/bkt-key/?list-type=2&max-keys=0"},
       }) {
    kt::loopback_range_server variant_srv{make_pattern(64)};
    auto auth                 = std::make_shared<LoopbackS3Authorizer>(variant_srv.endpoint());
    auto http_opts            = make_http_opts(/*num_reactors=*/1);
    http_opts.max_connections = 2;
    http_opts.authorizer      = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    ctx.warmup(variant.input);
    ASSERT_TRUE(wait_until([&] { return variant_srv.list_count() >= 2U; })) << variant.input;
    EXPECT_GE(ctx.http_stats().warmups, 2U) << variant.input;
    auto const targets = variant_srv.list_targets();
    ASSERT_FALSE(targets.empty()) << variant.input;
    EXPECT_EQ(targets.front(), variant.expected_target) << variant.input;
  }

  // 2. S3 blacklisted static header -> warmup never throws, sends 0 requests.
  {
    kt::loopback_range_server srv2{make_pattern(64)};
    auto auth                 = std::make_shared<LoopbackS3Authorizer>(srv2.endpoint());
    auto http_opts            = make_http_opts();
    http_opts.authorizer      = auth;
    http_opts.default_headers = {{"Authorization", "Bearer leak"}};
    kx::IoContext ctx{make_remote_only(http_opts)};

    ctx.warmup("s3://blocked-bkt");
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(srv2.list_count(), 0U);
    EXPECT_EQ(ctx.http_stats().warmups, 0U);
    EXPECT_EQ(ctx.http_stats().failures, 0U);
  }

  // 3. Dynamic forbidden header (`Range` / `Connection`) or throwing authorizer -> warmup skips
  //    sending cleanly, never throws, 0 wire requests, 0 failures.
  {
    kt::loopback_range_server srv3{make_pattern(64)};
    auto auth = std::make_shared<LoopbackS3Authorizer>(srv3.endpoint());
    auth->set_list_headers({{"Connection", "close"}});
    auto http_opts       = make_http_opts();
    http_opts.authorizer = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    ctx.warmup("s3://dyn-bad-bkt");
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(srv3.list_count(), 0U);
    EXPECT_EQ(ctx.http_stats().warmups, 0U);
    EXPECT_EQ(ctx.http_stats().failures, 0U);

    auth->set_throw_on_list(true);
    ctx.warmup("s3://throwing-bkt");
    std::this_thread::sleep_for(50ms);
    EXPECT_EQ(srv3.list_count(), 0U);
    EXPECT_EQ(ctx.http_stats().failures, 0U);
  }

  // 4. Aging established connections (idle >= conn_max_age / 2) are proactively refreshed with a
  //    fresh connection during warmup, while freshly established slots (< conn_max_age / 2) are
  //    left untouched.
  {
    std::atomic<bool> hold_list{false};
    std::atomic<bool> list_blocked{false};
    kt::range_fault_policy fault;
    fault.fail_first_gets     = 1;
    fault.truncate_error_body = true;  // Server closes the connection after the first GET.
    fault.custom_list_xml     = [&](std::string const&) -> std::string {
      if (hold_list.load()) {
        list_blocked.store(true);
        (void)wait_until([&] { return !hold_list.load(); }, 5s);
      }
      return "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>";
    };
    kt::loopback_range_server srv4{make_pattern(64), fault};
    auto auth                    = std::make_shared<LoopbackS3Authorizer>(srv4.endpoint());
    auto http_opts               = make_http_opts(/*num_reactors=*/1);
    http_opts.max_connections    = 2;
    http_opts.conn_max_age       = 1s;
    http_opts.request_timeout_s  = 0;
    http_opts.max_retry_attempts = 1;
    http_opts.authorizer         = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    ctx.warmup("s3://aging-bkt-1");
    ASSERT_TRUE(wait_until([&] {
      return srv4.list_count() == 2U && ctx.http_stats().warmups == 2U &&
             ctx.http_stats().connects == 2U;
    }));
    auto const connects_after_initial = ctx.http_stats().connects;
    auto const warmups_after_initial  = ctx.http_stats().warmups;
    EXPECT_GE(connects_after_initial, 2U);

    // Immediately warming another bucket on the same origin (< conn_max_age / 2 idle) skips the
    // freshly established slots.
    ctx.warmup("s3://aging-bkt-fresh");
    std::this_thread::sleep_for(100ms);
    EXPECT_EQ(srv4.list_count(), 2U);
    EXPECT_EQ(ctx.http_stats().warmups, warmups_after_initial);
    EXPECT_EQ(ctx.http_stats().connects, connects_after_initial);

    // Sleep into [conn_max_age / 2, conn_max_age) (~600ms total idle): connections are still
    // younger than conn_max_age. A same-bucket warmup refreshes one and keeps one for a read.
    std::this_thread::sleep_for(550ms);
    hold_list.store(true);
    ctx.warmup("s3://aging-bkt-1");
    ASSERT_TRUE(wait_until([&] { return list_blocked.load(); }, 3s));
    kx::OpenOptions known;
    known.known_size = 64U;
    auto const obj   = ctx.open("s3://aging-bkt-1/item", known);
    std::array<char, 16> dst{};
    auto first = kt::start(ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}));
    ASSERT_TRUE(wait_until([&] { return first.done(); }, 2s));
    EXPECT_NE(first.take().error, nullptr);
    EXPECT_EQ(ctx.http_stats().connects, connects_after_initial + 1U);

    // With the refresh LIST still stalled and the demand connection now closed, another
    // bucket's warmup must leave the disconnected slot available for the next GET.
    ctx.warmup("s3://aging-bkt-other");
    std::this_thread::sleep_for(100ms);
    auto second = kt::start(ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}));
    EXPECT_TRUE(wait_until([&] { return second.done(); }, 2s));
    hold_list.store(false);
    EXPECT_TRUE(second.take().succeeded());
    EXPECT_EQ(ctx.http_stats().warmups, warmups_after_initial + 1U);
    EXPECT_EQ(ctx.http_stats().connects, connects_after_initial + 2U);
  }
}

TEST_F(HttpControlPlaneTest, upkeep_http1_sends_periodic_zero_key_list_and_respects_header_policy)
{
  auto const data = make_pattern(1024);

  // 1. Healthy periodic upkeep sends 0-key LIST on idle established S3 keep-alive connection.
  {
    kt::loopback_range_server server{data};
    auto auth                 = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto http_opts            = make_http_opts();
    http_opts.max_connections = 2;
    http_opts.upkeep_http1    = true;
    http_opts.upkeep_interval = 80ms;
    http_opts.authorizer      = auth;

    kx::IoContext ctx{make_remote_only(http_opts)};
    // Establish an S3 keep-alive connection via HEAD.
    auto const obj = ctx.open("s3://upkeep-bkt/item.parquet");
    EXPECT_EQ(obj.size(), data.size());

    // Wait for at least one periodic upkeep 0-key LIST.
    ASSERT_TRUE(
      wait_until([&] { return ctx.http_stats().upkeeps >= 1U && server.list_count() >= 1U; }, 3s));
    EXPECT_NE(server.list_targets().front().find("list-type=2&max-keys=0"), std::string::npos);
    EXPECT_EQ(ctx.http_stats().failures, 0U);
  }

  // 2. Dedicated fresh context with forbidden dynamic header configured up-front (zero TOCTOU
  // race):
  //    upkeep invokes `authorize_list()`, rejects the forbidden header, backs off cleanly, sends 0
  //    wire LIST requests, and increments 0 upkeeps / 0 failures.
  {
    kt::loopback_range_server blocked_server{data};
    auto blocked_auth = std::make_shared<LoopbackS3Authorizer>(blocked_server.endpoint());
    blocked_auth->set_list_headers({{"Range", "bytes=0-1"}});
    auto http_opts            = make_http_opts();
    http_opts.max_connections = 2;
    http_opts.upkeep_http1    = true;
    http_opts.upkeep_interval = 80ms;
    http_opts.authorizer      = blocked_auth;

    kx::IoContext blocked_ctx{make_remote_only(http_opts)};
    auto const obj = blocked_ctx.open("s3://upkeep-blocked-bkt/item.parquet");
    EXPECT_EQ(obj.size(), data.size());

    // Wait until upkeep has attempted authorization at least twice (confirming both rejection and
    // backoff), while verifying 0 wire LISTs, 0 upkeeps, and 0 failures.
    ASSERT_TRUE(wait_until([&] { return blocked_auth->list_calls() >= 2U; }, 3s));
    EXPECT_EQ(blocked_server.list_count(), 0U);
    EXPECT_EQ(blocked_ctx.http_stats().upkeeps, 0U);
    EXPECT_EQ(blocked_ctx.http_stats().failures, 0U);
  }
}

TEST_F(HttpControlPlaneTest, head_signer_reentrant_get_receives_second_slot)
{
  auto const data = make_pattern(4096);
  kt::loopback_range_server server{data};
  for (auto mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    auto auth                        = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto opts                        = make_http_opts(1, mode);
    opts.max_connections             = 2;
    opts.footer_resolve_max_inflight = 2;
    opts.footer_probe_bytes          = 0;
    opts.authorizer                  = auth;
    std::array<char, 16> dst{};
    kx::IoContext ctx{make_remote_only(opts)};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open("s3://bkt/item", known);
    auto read        = [&] { return ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}); };
    std::optional<kt::Started<decltype(read())>> pending;
    std::vector<kx::HttpMethod> order;
    auth->on_authorize = [&](kx::HttpMethod method) {
      order.push_back(method);
      if (order.size() == 1U) { pending.emplace(read()); }
    };
    std::array<std::string, 2> paths{"s3://bkt/a", "s3://bkt/b"};
    ctx.resolve_footer_objects(paths,
                               [](kx::FooterResolveResult r) { EXPECT_EQ(r.error, nullptr); });
    ASSERT_TRUE(pending.has_value());
    EXPECT_TRUE(pending->take().succeeded());
    EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
    EXPECT_EQ(order,
              (std::vector<kx::HttpMethod>{
                kx::HttpMethod::HEAD, kx::HttpMethod::GET, kx::HttpMethod::HEAD}));
  }
}

TEST_F(HttpControlPlaneTest, head_signer_crossing_retry_deadline_reserves_data_slot)
{
  auto const data = make_pattern(4096);
  for (auto mode : {kx::HttpWaitMode::EPOLL, kx::HttpWaitMode::URING}) {
    std::unordered_map<std::string, kt::key_response_script> scripts;
    // The server repeats the last scripted step on subsequent attempts.
    scripts["retry.bin"].gets = {kt::scripted_response{.status = 503},
                                 kt::scripted_response{.status = 0}};
    kt::loopback_range_server server{data, {}, {}, std::move(scripts)};
    auto auth                        = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
    auto opts                        = make_http_opts(1, mode);
    opts.max_connections             = 2;
    opts.footer_resolve_max_inflight = 2;
    opts.footer_probe_bytes          = 0;
    opts.authorizer                  = auth;
    constexpr auto backoff           = 300ms;
    opts.retry_backoff_base          = backoff;
    opts.retry_jitter                = 0ms;
    std::vector<kx::HttpMethod> grants;
    auth->on_authorize = [&](kx::HttpMethod method) {
      grants.push_back(method);
      if (method == kx::HttpMethod::HEAD && grants.size() == 2U) {
        // Starting from the first HEAD, a full backoff always crosses the GET deadline.
        std::this_thread::sleep_for(backoff + 1ms);
      }
    };
    std::array<char, 16> dst{};
    kx::IoContext ctx{make_remote_only(opts)};
    kx::OpenOptions known;
    known.known_size = data.size();
    auto const obj   = ctx.open("s3://bkt/retry.bin", known);
    auto read        = kt::start(ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}));
    ASSERT_TRUE(wait_until([&] { return ctx.http_stats().retries == 1U; }));
    std::array<std::string, 2> paths{"s3://bkt/a", "s3://bkt/b"};
    ctx.resolve_footer_objects(paths,
                               [](kx::FooterResolveResult r) { EXPECT_EQ(r.error, nullptr); });
    EXPECT_TRUE(read.wait().succeeded());
    EXPECT_TRUE(kt::wait_for(ctx.close()).succeeded());
    // Require the first HEAD to run during backoff. Two GETs before both HEADs
    // would skip the timing window this test must exercise.
    EXPECT_EQ(
      grants,
      (std::vector<kx::HttpMethod>{
        kx::HttpMethod::GET, kx::HttpMethod::HEAD, kx::HttpMethod::GET, kx::HttpMethod::HEAD}));
    EXPECT_EQ(server.get_count(), 2U);
    EXPECT_EQ(server.head_count(), 2U);
  }
}

TEST_F(HttpControlPlaneTest, warmup_yields_remaining_slot_to_reentrant_read)
{
  auto const data = make_pattern(4096);
  kt::loopback_range_server server{data};
  auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto opts            = make_http_opts();
  opts.max_connections = 2;
  opts.num_reactors    = 1;
  opts.authorizer      = auth;
  std::array<char, 16> dst{};
  kx::IoContext ctx{make_remote_only(opts)};
  kx::OpenOptions known;
  known.known_size = data.size();
  auto const obj   = ctx.open("s3://warm-bkt/item", known);
  auto read        = [&] { return ctx.read(obj, kx::ReadSlice{{0, dst.size()}, dst.data()}); };
  std::optional<kt::Started<decltype(read())>> pending;
  auth->on_list = [&](std::size_t index, std::string_view) {
    if (index == 0) { pending.emplace(read()); }
  };
  ctx.warmup("s3://warm-bkt");
  EXPECT_TRUE(wait_until([&] { return ctx.http_stats().gets == 1U; }));
  ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());
  ASSERT_TRUE(pending.has_value());
  EXPECT_TRUE(pending->take().succeeded());
  EXPECT_EQ(auth->list_calls(), 1U);
}

TEST_F(HttpControlPlaneTest, http_stats_aggregates_control_and_data_counters_across_reactors)
{
  auto const data = make_pattern(4096);
  kt::loopback_range_server server{data};
  auto auth                    = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts               = make_http_opts(/*num_reactors=*/2);
  http_opts.authorizer         = auth;
  http_opts.footer_probe_bytes = 512U;

  kx::IoContext ctx{make_remote_only(http_opts)};

  // Spread HEAD + PROBE + LIST + GET across the 2 reactors.
  auto const obj_head = ctx.open("s3://bkt/a.parquet");
  EXPECT_EQ(obj_head.size(), data.size());

  kx::OpenOptions probe_opts;
  probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
  auto const obj_probe = ctx.open("s3://bkt/b.parquet", probe_opts);
  EXPECT_EQ(obj_probe.retained_bytes(), 512U);

  auto const listed = ctx.list_objects("bkt", "");
  EXPECT_TRUE(listed.empty());

  std::vector<std::uint8_t> buf(1024);
  auto const r = kt::wait_for(ctx.read(obj_head, kx::ReadSlice{{0, 1024}, buf.data()}));
  ASSERT_TRUE(r.succeeded()) << r.what();

  ASSERT_TRUE(wait_until([&] {
    auto const st = ctx.http_stats();
    return st.heads >= 1U && st.control_requests >= 3U && st.gets >= 1U && st.get_bytes >= 1024U;
  }));
  auto const st = ctx.http_stats();
  EXPECT_EQ(st.heads, 1U);
  EXPECT_EQ(st.control_requests, 3U);  // 1 HEAD + 1 PROBE + 1 LIST
  EXPECT_EQ(st.gets, 1U);
  EXPECT_EQ(st.get_bytes, 1024U);
  EXPECT_GE(st.responses_2xx, 4U);
  EXPECT_EQ(st.failures, 0U);
}

TEST_F(HttpControlPlaneTest, https_probe_and_known_size_skips_network)
{
  auto const data = make_pattern(8192, 0x33U);
  kt::tls::ca_file ca;
  kt::loopback_tls tls_cfg{.enabled = true, .ctx = nullptr};
  kt::loopback_range_server server{data, {}, {}, {}, tls_cfg};

  auto http_opts               = make_http_opts(1, kx::HttpWaitMode::EPOLL, ca.path());
  http_opts.footer_probe_bytes = 1024U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  // 1. HTTPS single probe populates stash with 0 HEADs.
  kx::OpenOptions probe_opts;
  probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
  auto const obj       = ctx.open(server.endpoint() + "/bkt/tls.parquet", probe_opts);
  EXPECT_EQ(obj.size(), data.size());
  EXPECT_EQ(obj.retained_bytes(), 1024U);
  EXPECT_EQ(server.get_count(), 1U);
  EXPECT_EQ(server.head_count(), 0U);

  // 2. `known_size` combined with `PARQUET_FOOTER_PROBE` is rejected synchronously (0 extra IO).
  kx::OpenOptions zero_rtt_opts;
  zero_rtt_opts.open_hint  = kx::OpenHint::PARQUET_FOOTER_PROBE;
  zero_rtt_opts.known_size = data.size();
  zero_rtt_opts.etag       = "\"known-etag\"";
  EXPECT_THROW((void)ctx.open(server.endpoint() + "/bkt/tls.parquet", zero_rtt_opts),
               std::invalid_argument);
  EXPECT_EQ(server.get_count(), 1U);
  EXPECT_EQ(server.head_count(), 0U);
}

TEST_F(HttpControlPlaneTest, closed_context_rejects_control_plane_and_warmup_is_noop)
{
  auto const data = make_pattern(1024);
  kt::loopback_range_server server{data};
  auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts       = make_http_opts();
  http_opts.authorizer = auth;
  kx::IoContext ctx{make_remote_only(http_opts)};

  ASSERT_TRUE(kt::wait_for(ctx.close()).succeeded());

  // Closed context rejects blocking control-plane calls with std::logic_error.
  std::vector<std::string> const paths{server.endpoint() + "/bkt/a.parquet"};
  EXPECT_THROW(ctx.resolve_footer_objects(paths, [](kx::FooterResolveResult) {}), std::logic_error);
  EXPECT_THROW(
    ctx.list_objects_paged("bkt", "", 10, [](kx::ListObjectsV2Page const&) { return true; }),
    std::logic_error);
  EXPECT_THROW((void)ctx.list_objects("bkt", ""), std::logic_error);

  // Closed warmup is a silent no-op and sends 0 requests.
  ctx.warmup("s3://bkt");
  EXPECT_EQ(server.list_count(), 0U);
}

TEST_F(HttpControlPlaneTest,
       batch_resolve_retry_exhaustion_403_and_held_owner_unblocked_by_stop_token)
{
  auto const data = make_pattern(4096);
  std::unordered_map<std::string, kt::key_response_script> scripts;
  scripts["exh.parquet"].gets.push_back(kt::scripted_response{.status = 503});
  scripts["exh.parquet"].gets.push_back(kt::scripted_response{.status = 503});
  scripts["e403.parquet"].gets.push_back(kt::scripted_response{.status = 403});
  kt::loopback_range_server server{data, {}, {}, std::move(scripts)};

  auto auth                             = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts                        = make_http_opts();
  http_opts.authorizer                  = auth;
  http_opts.max_retry_attempts          = 2U;
  http_opts.footer_probe_bytes          = 1024U;
  http_opts.footer_resolve_max_inflight = 1U;
  http_opts.footer_resolve_stash_budget = 1024U;
  kx::IoContext ctx{make_remote_only(http_opts)};

  // 1. Retry exhaustion (budget=2 -> 2 GETs, 0 HEADs, throttled) & S3 403 (1 GET, 0 HEADs).
  {
    std::vector<std::string> const paths{"s3://bkt/exh.parquet", "s3://bkt/e403.parquet"};
    std::vector<std::exception_ptr> errs(2);
    ctx.resolve_footer_objects(paths, [&](kx::FooterResolveResult r) { errs[r.index] = r.error; });
    EXPECT_EQ(error_code_of(errs[0]), http::make_error_code(http::errc::throttled));
    EXPECT_EQ(error_code_of(errs[1]), http::make_http_error(403U));
    EXPECT_EQ(server.get_count(), 3U);   // 2 for exh + 1 for 403 (no 3x auth retry!)
    EXPECT_EQ(server.head_count(), 0U);  // 0 HEAD fallbacks
  }

  // 2. Held owner filling entire budget unblocked by `std::stop_token`!
  {
    std::vector<std::string> const paths{
      server.endpoint() + "/bkt/p0.parquet",
      server.endpoint() + "/bkt/p1.parquet",
    };
    std::stop_source ss;
    std::atomic<bool> held{false};
    std::atomic<bool> abort_stopper{false};
    std::shared_ptr<std::byte const> owner;
    std::vector<std::exception_ptr> errs(2);

    ScopedThread stopper;
    struct StopperUnblockGuard {
      std::atomic<bool>* held_flag;
      std::atomic<bool>* abort_flag;
      std::stop_source* stop_src;
      ~StopperUnblockGuard() noexcept
      {
        abort_flag->store(true, std::memory_order_release);
        held_flag->store(true, std::memory_order_release);
        stop_src->request_stop();
      }
    } stopper_unblock{&held, &abort_stopper, &ss};

    stopper.start([&] {
      ASSERT_TRUE(wait_until([&] {
        return held.load(std::memory_order_acquire) ||
               abort_stopper.load(std::memory_order_acquire);
      }));
      if (abort_stopper.load(std::memory_order_acquire)) { return; }
      std::this_thread::sleep_for(30ms);
      ss.request_stop();
    });

    ctx.resolve_footer_objects(
      paths,
      [&](kx::FooterResolveResult r) {
        errs[r.index] = r.error;
        if (r.index == 0U && r.error == nullptr) {
          owner = std::move(r.owner);
          held.store(true, std::memory_order_release);
        }
      },
      ss.get_token());

    stopper.join();
    EXPECT_EQ(errs[0], nullptr);
    EXPECT_EQ(error_code_of(errs[1]), std::make_error_code(std::errc::operation_canceled));
    owner.reset();
    EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
  }
}

TEST_F(HttpControlPlaneTest, list_objects_canceled_by_concurrent_close)
{
  struct ListGate {
    std::mutex mtx;
    std::condition_variable cv;
    bool entered{false};
    bool released{false};
    void release() noexcept
    {
      {
        std::lock_guard lk{mtx};
        released = true;
      }
      cv.notify_all();
    }
  };
  auto gate = std::make_shared<ListGate>();
  struct GateGuard {
    std::shared_ptr<ListGate> g;
    ~GateGuard() noexcept { g->release(); }
  } gate_guard{gate};

  kt::range_fault_policy fault;
  fault.custom_list_xml = [gate](std::string const&) -> std::string {
    std::unique_lock lk{gate->mtx};
    gate->entered = true;
    gate->cv.notify_all();
    gate->cv.wait_for(lk, 5s, [&] { return gate->released; });
    return "<?xml version=\"1.0\" encoding=\"UTF-8\"?>"
           "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>";
  };
  kt::loopback_range_server server{make_pattern(64), fault};

  auto auth            = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts       = make_http_opts();
  http_opts.authorizer = auth;
  kx::IoContext ctx{make_remote_only(http_opts)};

  std::optional<std::error_code> list_ec;
  std::atomic<bool> unexpected_exception{false};
  ScopedThread lister;
  struct ListerUnblockGuard {
    std::shared_ptr<ListGate> g;
    ~ListerUnblockGuard() noexcept { g->release(); }
  } lister_unblock{gate};

  lister.start([&] {
    try {
      (void)ctx.list_objects("bkt", "");
    } catch (std::system_error const& e) {
      list_ec = e.code();
    } catch (...) {
      unexpected_exception.store(true, std::memory_order_release);
    }
  });

  {
    std::unique_lock lk{gate->mtx};
    ASSERT_TRUE(gate->cv.wait_for(lk, 5s, [&] { return gate->entered; }));
  }
  auto close_result = kt::wait_for(ctx.close());
  gate->release();
  lister.join();

  ASSERT_TRUE(close_result.succeeded()) << close_result.what();
  EXPECT_FALSE(unexpected_exception.load());
  ASSERT_TRUE(list_ec.has_value());
  EXPECT_EQ(*list_ec, std::make_error_code(std::errc::operation_canceled));
}

#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
namespace {

class ScopedWarnLogCapture {
 public:
  ScopedWarnLogCapture() : _logger(kvikio::default_logger()), _prev_level(_logger.level())
  {
    _sink = std::make_shared<rapids_logger::ostream_sink_mt>(_stream, /*force_flush=*/true);
    _logger.sinks().push_back(_sink);
    _logger.set_level(rapids_logger::level_enum::warn);
  }

  ~ScopedWarnLogCapture()
  {
    _logger.flush();
    _logger.set_level(_prev_level);
    _logger.sinks().pop_back();
  }

  ScopedWarnLogCapture(ScopedWarnLogCapture const&)            = delete;
  ScopedWarnLogCapture& operator=(ScopedWarnLogCapture const&) = delete;

  /// Call only after all logging worker threads have joined (e.g. after `ctx.close()`).
  [[nodiscard]] std::string text()
  {
    _logger.flush();
    return _stream.str();
  }

 private:
  std::ostringstream _stream;
  rapids_logger::logger& _logger;
  rapids_logger::level_enum _prev_level;
  rapids_logger::sink_ptr _sink;
};

}  // namespace
#endif

TEST_F(HttpControlPlaneTest,
       warmup_and_upkeep_authorizer_exception_redacts_presigned_url_in_warn_log)
{
  auto const payload = make_pattern(4096, 0x5AU);
  kt::loopback_range_server server{payload};

  class ThrowingListAuthorizer final : public kx::RequestAuthorizer {
   public:
    explicit ThrowingListAuthorizer(std::string endpoint) : _endpoint{std::move(endpoint)} {}

    [[nodiscard]] kx::AuthorizedRequest authorize(kx::ObjectRef const& obj,
                                                  kx::HttpMethod,
                                                  std::chrono::seconds) override
    {
      return kx::AuthorizedRequest{_endpoint + "/" + obj.bucket + "/" + obj.key, {}};
    }

    [[nodiscard]] kx::AuthorizedRequest authorize_list(std::string_view,
                                                       std::string_view,
                                                       std::chrono::seconds) override
    {
      list_calls.fetch_add(1U, std::memory_order_acq_rel);
      throw std::runtime_error(
        "presign failure for https://s3.example.test/secret-bkt/path"
        "?X-Amz-Algorithm=AWS4-HMAC-SHA256"
        "&X-Amz-Signature=SUPERSECRETTOKEN123"
        "&X-Amz-Security-Token=TOPSECRET999");
    }

    std::atomic<std::size_t> list_calls{0};

   private:
    std::string _endpoint;
  };

  // Async failures only log status and bucket, without retries or poisoning later reads.
  {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedWarnLogCapture log_capture;
#endif
    kt::range_fault_policy fault;
    fault.list_fail_status = 503;
    kt::loopback_range_server unavailable{payload, fault};
    auto opts            = make_http_opts(1);
    opts.max_connections = 1;
    opts.authorizer      = std::make_shared<LoopbackS3Authorizer>(unavailable.endpoint());
    kx::IoContext ctx{make_remote_only(opts)};
    ctx.warmup("s3://log-bkt");
    ASSERT_TRUE(wait_until([&] { return ctx.http_stats().responses_5xx == 1U; }));
    EXPECT_EQ(ctx.open("s3://log-bkt/ok").size(), payload.size());
    EXPECT_EQ(ctx.http_stats().failures, 0U);
    EXPECT_EQ(ctx.http_stats().retries, 0U);
    EXPECT_EQ(unavailable.list_count(), 1U);
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    EXPECT_NE(log_capture.text().find("warmup/upkeep failed for 's3://log-bkt/'"),
              std::string::npos);
#endif
  }

  // The same exception must also be safe when it escapes through the blocking LIST API.
  {
    auto opts       = make_http_opts(1);
    opts.authorizer = std::make_shared<ThrowingListAuthorizer>(server.endpoint());
    kx::IoContext ctx{make_remote_only(opts)};
    try {
      (void)ctx.list_objects("secret-bkt", "");
      FAIL() << "expected an authorization error";
    } catch (kx::CredentialError const& e) {
      EXPECT_EQ(std::string_view{e.what()}.find("X-Amz-"), std::string_view::npos);
    }
    EXPECT_EQ(server.list_count(), 0U);
    EXPECT_EQ(ctx.open("s3://secret-bkt/obj.bin").size(), payload.size());
  }

  // 1. `warmup()` catches throwing authorizer, emits zero wire requests, never throws, and redacts
  //    presigned URL query parameters from the WARN log.
  {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedWarnLogCapture log_capture;
#endif
    auto auth                 = std::make_shared<ThrowingListAuthorizer>(server.endpoint());
    auto http_opts            = make_http_opts(1);
    http_opts.max_connections = 2;
    http_opts.authorizer      = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    EXPECT_NO_THROW(ctx.warmup("s3://secret-bkt"));
    ASSERT_TRUE(
      wait_until([&] { return auth->list_calls.load(std::memory_order_acquire) >= 1U; }, 5000ms));
    auto const close_res = kt::wait_for(ctx.close());
    ASSERT_TRUE(close_res.succeeded()) << close_res.what();

    EXPECT_EQ(server.list_count(), 0U);
    EXPECT_EQ(ctx.http_stats().warmups, 0U);

#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    auto const logs = log_capture.text();
    EXPECT_NE(logs.find("skipping S3 warmup/upkeep request"), std::string::npos) << logs;
    EXPECT_NE(logs.find("https://s3.example.test/secret-bkt/path"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("SUPERSECRETTOKEN123"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("TOPSECRET999"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("X-Amz-Signature"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("X-Amz-Security-Token"), std::string::npos) << logs;
#endif
  }

  // 2. `upkeep_http1` catches the same throwing authorizer on an established idle connection,
  //    sends zero LIST requests, and redacts presigned URL query parameters from the WARN log.
  {
#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    ScopedWarnLogCapture log_capture;
#endif
    auto auth                 = std::make_shared<ThrowingListAuthorizer>(server.endpoint());
    auto http_opts            = make_http_opts(1);
    http_opts.max_connections = 2;
    http_opts.upkeep_http1    = true;
    http_opts.upkeep_interval = 1s;
    http_opts.authorizer      = auth;
    kx::IoContext ctx{make_remote_only(http_opts)};

    // Establish an idle keep-alive connection and record `last_s3_bucket` via normal S3 HEAD.
    auto const obj = ctx.open("s3://secret-bkt/obj.bin");
    ASSERT_EQ(obj.size(), payload.size());

    ASSERT_TRUE(
      wait_until([&] { return auth->list_calls.load(std::memory_order_acquire) >= 1U; }, 5000ms));
    auto const close_res = kt::wait_for(ctx.close());
    ASSERT_TRUE(close_res.succeeded()) << close_res.what();

    EXPECT_EQ(server.list_count(), 0U);
    EXPECT_EQ(ctx.http_stats().upkeeps, 0U);

#if KVIKIO_LOG_ACTIVE_LEVEL <= RAPIDS_LOGGER_LOG_LEVEL_WARN
    auto const logs = log_capture.text();
    EXPECT_NE(logs.find("skipping S3 warmup/upkeep request"), std::string::npos) << logs;
    EXPECT_NE(logs.find("https://s3.example.test/secret-bkt/path"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("SUPERSECRETTOKEN123"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("TOPSECRET999"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("X-Amz-Signature"), std::string::npos) << logs;
    EXPECT_EQ(logs.find("X-Amz-Security-Token"), std::string::npos) << logs;
#endif
  }
}

TEST_F(HttpControlPlaneTest, warmup_throttle_map_stays_bounded_under_unique_bucket_burst)
{
  auto const payload = make_pattern(64, 0x33U);
  kt::loopback_range_server server{payload};

  auto auth                 = std::make_shared<LoopbackS3Authorizer>(server.endpoint());
  auto http_opts            = make_http_opts(1);
  http_opts.max_connections = 1;
  http_opts.conn_max_age    = 60s;
  http_opts.authorizer      = auth;
  kx::IoContext ctx{make_remote_only(http_opts)};

  // Coalesce the whole burst during the first signing attempt. The last accepted
  // warmup must still be a different bucket, even if the initial signer failed.
  std::atomic<int> first_calls{0};
  auth->set_throw_on_list(true);
  auth->on_list = [&](std::size_t index, std::string_view bucket) {
    if (bucket == "burst-bkt-0") { ++first_calls; }
    if (index != 0U) { return; }
    for (std::size_t i = 1; i < 1100U; ++i) {
      ctx.warmup("s3://burst-bkt-" + std::to_string(i));
    }
    ctx.warmup("s3://burst-bkt-0");
  };
  ctx.warmup("s3://burst-bkt-0");
  EXPECT_TRUE(wait_until([&] { return auth->list_calls() >= 2U; }));
  auto& remote = dynamic_cast<kx::detail::HttpTransport&>(
    *kx::detail::IoContextAccess::impl(ctx).get_remote_transport());
  EXPECT_EQ(remote.warm_bucket_count_for_testing(), 1024U);
  auto const close_res = kt::wait_for(ctx.close());
  ASSERT_TRUE(close_res.succeeded()) << close_res.what();
  EXPECT_EQ(first_calls.load(), 1);
}

TEST_F(HttpControlPlaneTest,
       conflicting_duplicate_etag_rejected_on_head_and_footer_probe_identical_allowed)
{
  auto const data               = make_pattern(16);
  auto const expect_bad_message = [](std::exception_ptr const& eptr) {
    ASSERT_NE(eptr, nullptr);
    try {
      std::rethrow_exception(eptr);
      FAIL() << "expected std::system_error(http_bad_message)";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), http::make_error_code(http::errc::http_bad_message));
    }
  };

  // 1. Conflicting duplicate ETag on HEAD and PARQUET_FOOTER_PROBE in both tag orders ("old"/"new"
  //    and "new"/"old") MUST fail with http_bad_message (no identity, no stash, no HEAD fallback).
  for (auto const& pair : std::array<std::pair<std::string, std::string>, 2>{
         {{"\"old\"", "\"new\""}, {"\"new\"", "\"old\""}}}) {
    kt::range_fault_policy fault{};
    fault.successful_head_etag = pair.first + "\r\nETag: " + pair.second;
    fault.successful_get_etag  = fault.successful_head_etag;
    if (pair.first == "\"new\"") { fault.second_content_range = "bytes 0-7/16"; }
    kt::loopback_range_server server{data, fault};
    auto http_opts               = make_http_opts(1);
    http_opts.footer_probe_bytes = 8U;
    kx::IoContext ctx{make_remote_only(http_opts)};
    auto const url = server.endpoint() + "/dup/file.parquet";

    // (a) Single HEAD open
    try {
      (void)ctx.open(url);
      FAIL() << "HEAD with conflicting duplicate ETag should throw";
    } catch (...) {
      expect_bad_message(std::current_exception());
    }

    // (b) Single PARQUET_FOOTER_PROBE open (must NOT fall back to HEAD or stash bytes!)
    EXPECT_EQ(server.head_count(), 1U);
    kx::OpenOptions probe_opts;
    probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
    try {
      (void)ctx.open(url, probe_opts);
      FAIL() << "footer probe with conflicting duplicate ETag should throw";
    } catch (...) {
      expect_bad_message(std::current_exception());
    }
    EXPECT_EQ(server.head_count(), 1U);
    EXPECT_EQ(server.get_count(), 1U);

    // (c) Batched resolve_footer_objects (probe path + HEAD-only path)
    for (std::size_t const probe_sz : {std::size_t{8}, std::size_t{0}}) {
      auto opts2               = make_http_opts(1);
      opts2.footer_probe_bytes = probe_sz;
      kx::IoContext ctx2{make_remote_only(opts2)};
      std::array<std::string, 1> paths{url};
      auto const heads     = server.head_count();
      auto const gets      = server.get_count();
      std::size_t cb_count = 0;
      ctx2.resolve_footer_objects(paths, [&](kx::FooterResolveResult res) {
        ++cb_count;
        EXPECT_FALSE(static_cast<bool>(res.object));
        EXPECT_EQ(res.owner, nullptr);
        EXPECT_TRUE(res.footer.empty());
        expect_bad_message(res.error);
      });
      EXPECT_EQ(cb_count, 1U);
      EXPECT_EQ(server.head_count() - heads, probe_sz == 0 ? 1U : 0U);
      EXPECT_EQ(server.get_count() - gets, probe_sz == 0 ? 0U : 1U);
    }
  }

  // 2. Identical duplicate ETag (both short and >1024B) succeeds on HEAD and PARQUET_FOOTER_PROBE.
  std::string const huge_etag = "\"" + std::string(1300, 'e') + "\"";
  for (std::string const& etag : {std::string{"\"same-v1\""}, huge_etag}) {
    kt::range_fault_policy fault{};
    fault.successful_head_etag = etag + "\r\nETag: " + etag;
    fault.successful_get_etag  = fault.successful_head_etag;
    kt::loopback_range_server server{data, fault};
    auto http_opts               = make_http_opts(1);
    http_opts.footer_probe_bytes = 8U;
    kx::IoContext ctx{make_remote_only(http_opts)};
    auto const url = server.endpoint() + "/dup/ok.parquet";

    auto const head_obj = ctx.open(url);
    EXPECT_EQ(head_obj.size(), 16U);
    EXPECT_EQ(head_obj.etag(), etag);
    EXPECT_FALSE(head_obj.identity().empty());

    kx::OpenOptions probe_opts;
    probe_opts.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
    auto const probe_obj = ctx.open(url, probe_opts);
    EXPECT_EQ(probe_obj.size(), 16U);
    EXPECT_EQ(probe_obj.etag(), etag);
    EXPECT_FALSE(probe_obj.identity().empty());
    EXPECT_EQ(probe_obj.retained_bytes(), 8U);

    // Zero-network read served from stash.
    EXPECT_EQ(server.get_count(), 1U);
    std::array<char, 8> out{};
    auto const r = kt::wait_for(ctx.read(probe_obj, kx::ReadSlice{{8U, 8U}, out.data()}));
    ASSERT_TRUE(r.succeeded()) << r.what();
    EXPECT_EQ(std::memcmp(out.data(), data.data() + 8, out.size()), 0);
    EXPECT_EQ(server.get_count(), 1U);
    EXPECT_EQ(server.head_count(), 1U);
  }
}
