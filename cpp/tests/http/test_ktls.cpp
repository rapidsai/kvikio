/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_ktls.cpp
 * @brief kTLS installed by KvikIO from `session::export_keys` (`ktls.cpp`) against a loopback
 * OpenSSL server: plaintext `send`/`recv` after `install` (TLS 1.2 and 1.3, AES-128/256-GCM,
 * NO_PAD), control records drained with `recvmsg` + `TLS_GET_RECORD_TYPE` and handled by
 * `on_control_record` (tickets skipped, also when they span records on a kernel that cannot
 * re-key; RX resumed after records that only start like a KeyUpdate; KeyUpdate re-key of RX and,
 * when requested, our reply + TX re-key through `flush_reply`, close_notify), a TLS 1.2 Finished
 * split across records, a tampered record, and the control record rules in isolation. Tests that
 * need the kernel module SKIP when `install` reports the kernel refused (tls.ko missing, TCP_ULP
 * blocked).
 */

#include <linux/tls.h>
#include <openssl/ssl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/tls/key_schedule.hpp"
#include "experimental/http/tls/ktls.hpp"
#include "experimental/http/tls/tls.hpp"
#include "tls_test_pki.hpp"
#include "tls_test_server.hpp"

#ifndef SOL_TLS
#define SOL_TLS 282
#endif

using namespace kvikio::experimental::detail::tls;
namespace t = kvikio::test::tls;

namespace {

config trusting(ktls_mode k = ktls_mode::prefer)
{
  config c;
  c.ca_blob = t::default_pki().ca.cert_pem;
  c.ktls    = k;
  return c;
}

t::server_ctx_options server_options(int version, std::string const& suite)
{
  t::server_ctx_options o;
  o.min_version = version;
  o.max_version = version;
  if (version == TLS1_3_VERSION) {
    o.ciphersuites = suite;
  } else {
    o.cipher_list = suite;
  }
  return o;
}

std::map<std::string, long> read_tls_stat()
{
  std::map<std::string, long> out;
  std::ifstream f("/proc/net/tls_stat");
  std::string key;
  long value = 0;
  while (f >> key >> value) {
    out[key] = value;
  }
  return out;
}

long delta(std::map<std::string, long> const& before,
           std::map<std::string, long> const& after,
           std::string const& key)
{
  auto const a = after.find(key);
  auto const b = before.find(key);
  return (a != after.end() ? a->second : 0) - (b != before.end() ? b->second : 0);
}

/// The client side of a kTLS connection, after `install`: plaintext send/recv, control records
/// drained with recvmsg + TLS_GET_RECORD_TYPE (what the transport does on -EIO).
struct ktls_client {
  int fd{-1};
  ktls::rekey_state* state{nullptr};
  unsigned controls{0};
  unsigned replies{0};
  bool closed{false};
  int last_errno{0};
  std::error_code error{};
  std::vector<std::uint8_t> handshake_starts{};  ///< first plaintext byte of each handshake record

  bool drain_control(int timeout_ms)
  {
    std::array<std::byte, 16384 + 256> buf{};
    for (;;) {
      iovec iov{buf.data(), buf.size()};
      alignas(cmsghdr) std::array<char, CMSG_SPACE(sizeof(unsigned char))> cbuf{};
      msghdr msg{};
      msg.msg_iov        = &iov;
      msg.msg_iovlen     = 1;
      msg.msg_control    = cbuf.data();
      msg.msg_controllen = cbuf.size();
      ssize_t const n    = ::recvmsg(fd, &msg, 0);
      if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        if (!t::wait_fd(fd, POLLIN, timeout_ms)) { return false; }
        continue;
      }
      if (n <= 0) {
        last_errno = n < 0 ? errno : 0;
        return false;
      }
      std::uint8_t type = ktls::record_data;
      for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
        if (c->cmsg_level == SOL_TLS && c->cmsg_type == TLS_GET_RECORD_TYPE) {
          type = *reinterpret_cast<unsigned char*>(CMSG_DATA(c));
        }
      }
      if ((msg.msg_flags & MSG_EOR) == 0) { return false; }  // larger than the buffer
      ++controls;
      if (type == ktls::record_handshake) {
        handshake_starts.push_back(std::to_integer<std::uint8_t>(buf[0]));
      }
      auto const a =
        ktls::on_control_record(fd,
                                state,
                                type,
                                std::span<std::byte const>(buf.data(), static_cast<std::size_t>(n)),
                                error);
      switch (a) {
        case ktls::control_action::consumed: return true;
        case ktls::control_action::closed: closed = true; return true;
        case ktls::control_action::failed: return false;
        case ktls::control_action::reply_owed: {
          for (;;) {
            auto const e = ktls::flush_reply(fd, state);
            if (e == std::errc::operation_would_block) {
              if (!t::wait_fd(fd, POLLOUT, timeout_ms)) { return false; }
              continue;
            }
            if (e) {
              error = e;
              return false;
            }
            ++replies;
            return true;
          }
        }
      }
      return false;
    }
  }

  /// Receive exactly @p dst.size() plaintext bytes; an empty @p dst reads to close_notify.
  bool receive(std::span<std::byte> dst, int timeout_ms = 10000)
  {
    if (dst.empty()) {  // only control records may come before close_notify
      while (!closed) {
        if (!drain_control(timeout_ms)) { return false; }
      }
      return true;
    }
    std::size_t got = 0;
    while (got < dst.size()) {
      ssize_t const n = ::recv(fd, dst.data() + got, dst.size() - got, 0);
      if (n > 0) {
        got += static_cast<std::size_t>(n);
        continue;
      }
      if (n == 0) { return false; }
      if (errno == EIO) {  // a non-data record is queued: drain it (the transport's -EIO path)
        if (!drain_control(timeout_ms) || closed) { return false; }
        continue;
      }
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        if (!t::wait_fd(fd, POLLIN, timeout_ms)) { return false; }
        continue;
      }
      if (errno == EINTR) { continue; }
      last_errno = errno;
      return false;
    }
    return true;
  }
};

/// Handshake + export + install; SKIPs when the kernel refused kTLS.
struct ktls_connection {
  void connect(provider const& p, std::uint16_t port)
  {
    fd = t::unique_fd{t::connect_loopback(port)};
    ASSERT_GE(fd.get(), 0);
    std::error_code ec;
    s = p.new_session(fd.get(), {"localhost", port}, ec);
    ASSERT_NE(s, nullptr);
    ASSERT_FALSE(t::drive_handshake(*s, fd.get()));
    ASSERT_EQ(s->info().buffered_bytes, 0U);
    ASSERT_FALSE(s->export_keys(direction::receive, rx));
    ASSERT_FALSE(s->export_keys(direction::send, tx));
    result = ktls::install(fd.get(), rx, tx, p.policy().expect_no_pad);
    rekey  = ktls::make_rekey_state(rx, tx, p.kdf());
    rx.wipe();
    tx.wipe();
    c.fd    = fd.get();
    c.state = rekey.get();
  }
  t::unique_fd fd;
  std::unique_ptr<session> s;
  traffic_keys rx;
  traffic_keys tx;
  ktls::install_result result;
  ktls::rekey_state_ptr rekey;
  ktls_client c;
};

/// TCP_ULP "tls" fails with ENOENT when the kernel TLS module is not loaded.
#define REQUIRE_KTLS(conn)                                                  \
  do {                                                                      \
    if (!(conn).result.rx && !(conn).result.tx) {                           \
      auto const& why_ = (conn).result.error;                               \
      GTEST_SKIP() << "kTLS not installable here (" << why_.message()       \
                   << (why_ == std::errc::no_such_file_or_directory         \
                         ? "; the kernel TLS module (tls.ko) is not loaded" \
                         : "")                                              \
                   << ")";                                                  \
    }                                                                       \
  } while (false)

/// TLS 1.3 traffic keys of @p suite from a made-up secret.
traffic_keys made_up_keys13(std::uint16_t suite, std::uint8_t fill)
{
  suite_info const s = suite_of(protocol_version::tls1_3, suite);
  openssl_kdf const k;
  traffic_keys out;
  out.version      = protocol_version::tls1_3;
  out.cipher       = s.cipher;
  out.cipher_suite = suite;
  out.key_len      = s.key_len;
  out.iv_len       = 12;
  out.secret_len   = s.hash_len;
  out.secret.fill(fill);
  EXPECT_FALSE(tls13_traffic_keys(k,
                                  s,
                                  std::span<std::uint8_t const>(out.secret.data(), s.hash_len),
                                  std::span<std::uint8_t>(out.key.data(), s.key_len),
                                  std::span<std::uint8_t, 12>(out.iv)));
  return out;
}

std::span<std::byte const> as_bytes(std::vector<std::uint8_t> const& v)
{
  return {reinterpret_cast<std::byte const*>(v.data()), v.size()};
}

/// Handshake message type of KeyUpdate (RFC 8446 §4), the byte Linux >= 6.14 checks.
constexpr std::uint8_t key_update_type = 24;

/// Pretend the kernel is @p major.@p minor for the scope; the real one is restored after.
struct kernel_override {
  kernel_override(unsigned major, unsigned minor)
  {
    ktls::override_kernel_version_for_testing(major, minor);
  }
  ~kernel_override() { ktls::override_kernel_version_for_testing(0, 0); }
  kernel_override(kernel_override const&)            = delete;
  kernel_override& operator=(kernel_override const&) = delete;
};

}  // namespace

TEST(KtlsTest, InstallThenPlainSendRecvTls12AndTls13)
{
  struct kcase {
    char const* name;
    int version;
    char const* suite;
  };
  for (kcase const& kc : {kcase{"1.3 AES-128", TLS1_3_VERSION, "TLS_AES_128_GCM_SHA256"},
                          kcase{"1.3 AES-256", TLS1_3_VERSION, "TLS_AES_256_GCM_SHA384"},
                          kcase{"1.2 AES-128", TLS1_2_VERSION, "ECDHE-ECDSA-AES128-GCM-SHA256"},
                          kcase{"1.2 AES-256", TLS1_2_VERSION, "ECDHE-ECDSA-AES256-GCM-SHA384"}}) {
    SCOPED_TRACE(kc.name);
    bool const tls13 = kc.version == TLS1_3_VERSION;
    std::atomic<bool> request_ok{false};
    t::loopback_server srv(
      t::make_server_ctx(t::default_pki(), server_options(kc.version, kc.suite)),
      [&](t::server_conn& c) {
        request_ok = c.expect_pattern(20'000, 1);
        c.send_pattern(300'000, 2);
        c.wait_peer_close();
      });
    auto const before = read_tls_stat();
    auto const p      = make_openssl_provider(trusting());
    {
      ktls_connection k;
      ASSERT_NO_FATAL_FAILURE(k.connect(*p, srv.port()));
      REQUIRE_KTLS(k);
      EXPECT_TRUE(k.result.rx);
      EXPECT_TRUE(k.result.tx);
      EXPECT_FALSE(k.result.error);
      EXPECT_EQ(k.result.no_pad, tls13);       // TLS 1.3 only
      EXPECT_EQ((k.rekey != nullptr), tls13);  // post-handshake framing (+ secrets on >= 6.14)
      ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(20'000, 1)));  // the kernel encrypts
      std::vector<std::byte> got(300'000);
      ASSERT_TRUE(k.c.receive(got));
      EXPECT_EQ(t::check_pattern(got, 2), std::string_view::npos);
      EXPECT_EQ(k.c.controls, (tls13 ? 2U : 0U));  // OpenSSL's two tickets, skipped
      EXPECT_EQ(k.c.replies, 0U);
    }
    srv.join();
    EXPECT_TRUE(request_ok);
    auto const after = read_tls_stat();
    if (!before.empty()) {
      EXPECT_GE(delta(before, after, "TlsTxSw"), 1L);
      EXPECT_GE(delta(before, after, "TlsRxSw"), 1L);
    }
  }
}

TEST(KtlsTest, KeyUpdateRequestedMidStreamRekeysBothDirections)
{
  if (!ktls::probe().tls13_rekey) { GTEST_SKIP() << "the kernel cannot re-key TLS 1.3 kTLS"; }
  std::atomic<bool> request_ok{false};
  std::atomic<bool> after_update_ok{false};
  std::atomic<unsigned> updates_at_server{0};
  t::loopback_server srv(
    t::make_server_ctx(t::default_pki(), server_options(TLS1_3_VERSION, "TLS_AES_128_GCM_SHA256")),
    [&](t::server_conn& c) {
      request_ok = c.expect_pattern(1000, 1);
      c.send_pattern(50'000, 2);
      c.new_session_ticket();
      c.key_update(true);  // the client re-keys RX and owes a reply + TX re-key
      c.send_pattern(50'000, 3);
      after_update_ok   = c.expect_pattern(20'000, 4);  // decrypted under the client's new key
      updates_at_server = c.key_updates_received();
      c.key_update(false);  // RX re-key only
      c.send_pattern(1000, 5);
      c.close_notify();
      c.wait_peer_close();
    });
  auto const before = read_tls_stat();
  auto const p      = make_openssl_provider(trusting());
  {
    ktls_connection k;
    ASSERT_NO_FATAL_FAILURE(k.connect(*p, srv.port()));
    REQUIRE_KTLS(k);
    ASSERT_NE(k.rekey, nullptr);
    ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(1000, 1)));
    std::vector<std::byte> a(50'000);
    ASSERT_TRUE(k.c.receive(a));
    EXPECT_EQ(t::check_pattern(a, 2), std::string_view::npos);
    std::vector<std::byte> b(50'000);
    ASSERT_TRUE(k.c.receive(b));
    EXPECT_EQ(t::check_pattern(b, 3), std::string_view::npos);
    EXPECT_EQ(k.c.replies, 1U);
    ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(20'000, 4)));
    std::vector<std::byte> c5(1000);
    ASSERT_TRUE(k.c.receive(c5));
    EXPECT_EQ(t::check_pattern(c5, 5), std::string_view::npos);
    std::vector<std::byte> none;
    EXPECT_TRUE(k.c.receive(none));  // close_notify
    EXPECT_TRUE(k.c.closed);
    EXPECT_EQ(k.c.error, make_error_code(errc::closed));
    EXPECT_EQ(k.c.controls, 2U + 1U + 1U + 1U + 1U);  // tickets, ticket, 2 KeyUpdates, close_notify
  }
  srv.join();
  EXPECT_TRUE(request_ok);
  EXPECT_TRUE(after_update_ok);
  EXPECT_EQ(updates_at_server, 1U);
  auto const after = read_tls_stat();
  if (!before.empty()) {
    EXPECT_GE(delta(before, after, "TlsRxRekeyOk"), 2L);
    EXPECT_GE(delta(before, after, "TlsTxRekeyOk"), 1L);
  }
}

TEST(KtlsTest, Tls13TicketSpanningRecordsWithoutKernelRekeyThenAppData)
{
  // Linux 6.0-6.13 serve TLS 1.3 kTLS but cannot re-key: the connection still keeps the
  // handshake message framing, so a ticket split across records is skipped; a KeyUpdate is not
  // followed and ends the connection. Only the version is pretended: a kernel >= 6.14 running
  // this test pauses RX after any handshake record whose first byte is 24 (KeyUpdate's type),
  // blind to message boundaries, and a connection set up as on 6.13 does not resume it. A
  // random ticket starts a continuation record with 24 once in 256, so the ticket key is fixed
  // and the app data chosen to keep 24 off every record start.
  auto const fill = t::spanning_ticket_fill(key_update_type, false);
  ASSERT_TRUE(fill.has_value());
  std::atomic<bool> request_ok{false};
  std::atomic<std::size_t> ticket_records{0};
  auto o             = server_options(TLS1_3_VERSION, "TLS_AES_128_GCM_SHA256");
  o.num_tickets      = 0;  // only the scripted ticket
  o.fixed_ticket_key = true;
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), o), [&](t::server_conn& c) {
    request_ok = c.expect_pattern(1000, 1);
    c.send_pattern(20'000, 2);
    ticket_records = c.new_session_ticket_spanning(*fill);
    c.send_pattern(50'000, 3);
    c.key_update(false);
    c.send_pattern(1000, 4);
    c.wait_peer_close();
  });
  unsigned controls_after_ticket = 0;
  std::vector<std::uint8_t> ticket_starts;
  {
    kernel_override const k613(6, 13);
    auto const p = make_openssl_provider(trusting());
    ASSERT_EQ(p->max_version(), protocol_version::tls1_3);  // allow_tls13_without_rekey
    ktls_connection k;
    ASSERT_NO_FATAL_FAILURE(k.connect(*p, srv.port()));
    REQUIRE_KTLS(k);
    ASSERT_NE(k.rekey, nullptr);  // framing only: no secrets kept
    ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(1000, 1)));
    std::vector<std::byte> a(20'000);
    ASSERT_TRUE(k.c.receive(a));
    EXPECT_EQ(t::check_pattern(a, 2), std::string_view::npos);
    std::vector<std::byte> b(50'000);
    ASSERT_TRUE(k.c.receive(b));  // the ticket's records are drained and skipped on the way
    EXPECT_EQ(t::check_pattern(b, 3), std::string_view::npos);
    controls_after_ticket = k.c.controls;
    ticket_starts         = k.c.handshake_starts;
    std::vector<std::byte> c4(1000);
    EXPECT_FALSE(k.c.receive(c4));  // KeyUpdate: protocol error, the connection is replaced
    EXPECT_EQ(k.c.error, make_error_code(errc::protocol_error));
  }
  srv.join();
  EXPECT_TRUE(request_ok);
  EXPECT_GE(ticket_records.load(), 2U);
  EXPECT_EQ(controls_after_ticket, ticket_records.load());
  ASSERT_EQ(ticket_starts.size(), ticket_records.load());
  EXPECT_EQ(ticket_starts[0], 4U);  // NewSessionTicket
  for (std::size_t r = 1; r < ticket_starts.size(); ++r) {
    SCOPED_TRACE("ticket record " + std::to_string(r));
    EXPECT_EQ(ticket_starts[r], t::spanning_ticket_continuation_start(*fill));  // layout assumed
    EXPECT_NE(ticket_starts[r], key_update_type);
  }
}

TEST(KtlsTest, TicketRecordsStartingWithKeyUpdateTypeDoNotStallRx)
{
  // The kernel pauses RX after each handshake record whose first byte is 24, blind to message
  // boundaries. Here every continuation record of a ticket starts with 24: each pause is
  // resumed with the current key, data follows, and a real KeyUpdate still re-keys both ways.
  if (!ktls::probe().tls13_rekey) { GTEST_SKIP() << "the kernel cannot re-key TLS 1.3 kTLS"; }
  auto const fill = t::spanning_ticket_fill(key_update_type, true);
  ASSERT_TRUE(fill.has_value());
  std::atomic<bool> request_ok{false};
  std::atomic<bool> after_update_ok{false};
  std::atomic<std::size_t> ticket_records{0};
  auto o             = server_options(TLS1_3_VERSION, "TLS_AES_256_GCM_SHA384");
  o.num_tickets      = 0;  // only the scripted ticket
  o.fixed_ticket_key = true;
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), o), [&](t::server_conn& c) {
    request_ok = c.expect_pattern(1000, 1);
    c.send_pattern(20'000, 2);
    ticket_records = c.new_session_ticket_spanning(*fill);
    c.send_pattern(50'000, 3);
    c.key_update(true);
    c.send_pattern(30'000, 4);
    after_update_ok = c.expect_pattern(5000, 5);  // under the client's new key
    c.close_notify();
    c.wait_peer_close();
  });
  std::vector<std::uint8_t> starts;
  unsigned controls = 0;
  {
    auto const p = make_openssl_provider(trusting());
    ktls_connection k;
    ASSERT_NO_FATAL_FAILURE(k.connect(*p, srv.port()));
    REQUIRE_KTLS(k);
    ASSERT_NE(k.rekey, nullptr);
    ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(1000, 1)));
    std::vector<std::byte> a(20'000);
    ASSERT_TRUE(k.c.receive(a));
    EXPECT_EQ(t::check_pattern(a, 2), std::string_view::npos);
    std::vector<std::byte> b(50'000);
    EXPECT_TRUE(k.c.receive(b));  // without the resume: EKEYEXPIRED after the first continuation
    EXPECT_EQ(k.c.last_errno, 0);
    EXPECT_EQ(t::check_pattern(b, 3), std::string_view::npos);
    std::vector<std::byte> c4(30'000);
    ASSERT_TRUE(k.c.receive(c4));
    EXPECT_EQ(t::check_pattern(c4, 4), std::string_view::npos);
    EXPECT_EQ(k.c.replies, 1U);
    ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(5000, 5)));
    std::vector<std::byte> none;
    EXPECT_TRUE(k.c.receive(none));  // close_notify
    starts   = k.c.handshake_starts;
    controls = k.c.controls;
  }
  srv.join();
  EXPECT_TRUE(request_ok);
  EXPECT_TRUE(after_update_ok);
  ASSERT_GE(ticket_records.load(), 2U);
  EXPECT_EQ(controls, ticket_records.load() + 2U);  // the ticket, the KeyUpdate, close_notify
  ASSERT_EQ(starts.size(), ticket_records.load() + 1U);
  EXPECT_EQ(starts[0], 4U);
  for (std::size_t r = 1; r < ticket_records.load(); ++r) {
    SCOPED_TRACE("ticket record " + std::to_string(r));
    EXPECT_EQ(starts[r], key_update_type);
  }
  EXPECT_EQ(starts.back(), key_update_type);  // the real KeyUpdate
}

TEST(KtlsTest, Tls12FinishedSplitAcrossTwoRecordsThenAppData)
{
  // The server's Finished takes sequence numbers 0 and 1: the kernel must start RX at 2 (it
  // fails the first application record with EBADMSG at 1).
  std::atomic<bool> request_ok{false};
  t::loopback_server srv(
    t::make_server_ctx(t::default_pki(),
                       server_options(TLS1_2_VERSION, "ECDHE-ECDSA-AES128-GCM-SHA256")),
    [&](t::server_conn& c) {
      request_ok = c.expect_pattern(20'000, 1);
      c.send_pattern(300'000, 2);
      c.close_notify();
      c.wait_peer_close();
    });
  srv.split_tls12_finished(8);  // 16-byte Finished: 8 + 8
  auto const p = make_openssl_provider(trusting());
  {
    ktls_connection k;
    ASSERT_NO_FATAL_FAILURE(k.connect(*p, srv.port()));
    REQUIRE_KTLS(k);
    ASSERT_TRUE(t::send_all(k.fd.get(), t::pattern(20'000, 1)));
    std::vector<std::byte> got(300'000);
    ASSERT_TRUE(k.c.receive(got));
    EXPECT_EQ(t::check_pattern(got, 2), std::string_view::npos);
    std::vector<std::byte> none;
    EXPECT_TRUE(k.c.receive(none));  // close_notify
    EXPECT_TRUE(k.c.closed);
  }
  srv.join();
  EXPECT_TRUE(request_ok);
  EXPECT_EQ(srv.finished_records(), 2U);
}

TEST(KtlsTest, TamperedRecordFailsReceiveWithEbadmsg)
{
  t::loopback_server srv(
    t::make_server_ctx(t::default_pki(),
                       server_options(TLS1_2_VERSION, "ECDHE-ECDSA-AES128-GCM-SHA256")),
    [&](t::server_conn& c) {
      c.send_pattern(2000, 1);
      c.send_tampered(t::pattern(3000, 2), 200);
      c.wait_peer_close();
    });
  auto const p = make_openssl_provider(trusting());
  ktls_connection k;
  ASSERT_NO_FATAL_FAILURE(k.connect(*p, srv.port()));
  REQUIRE_KTLS(k);
  std::vector<std::byte> a(2000);
  ASSERT_TRUE(k.c.receive(a));
  EXPECT_EQ(t::check_pattern(a, 1), std::string_view::npos);
  std::vector<std::byte> b(3000);
  EXPECT_FALSE(k.c.receive(b));
  EXPECT_EQ(k.c.last_errno, EBADMSG);
}

TEST(KtlsTest, InstallRefusesNonAesGcmOrMismatchedDirections)
{
  traffic_keys rx     = made_up_keys13(0x1301, 1);
  traffic_keys tx     = made_up_keys13(0x1301, 2);
  traffic_keys chacha = made_up_keys13(0x1301, 3);
  chacha.cipher       = aead_cipher::other;
  chacha.cipher_suite = 0x1303;
  auto r              = ktls::install(-1, chacha, tx, true);
  EXPECT_FALSE(r.rx);
  EXPECT_FALSE(r.tx);
  EXPECT_EQ(r.error, make_error_code(errc::not_supported));
  traffic_keys other = made_up_keys13(0x1302, 3);
  r                  = ktls::install(-1, rx, other, true);
  EXPECT_EQ(r.error, make_error_code(errc::not_supported));
}

TEST(KtlsTest, InstallRefusesTls13WithoutKernelSupport)
{
  traffic_keys rx = made_up_keys13(0x1301, 1);
  traffic_keys tx = made_up_keys13(0x1301, 2);
  kernel_override const k515(5, 15);
  auto const r = ktls::install(-1, rx, tx, true);
  EXPECT_EQ(r.error, make_error_code(errc::not_supported));
}

TEST(KtlsTest, InstallOnNonTcpSocketLeavesSocketUsable)
{
  traffic_keys rx = made_up_keys13(0x1301, 1);
  traffic_keys tx = made_up_keys13(0x1301, 2);
  int sv[2]       = {-1, -1};
  ASSERT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0);
  auto const r = ktls::install(sv[0], rx, tx, true);
  EXPECT_FALSE(r.rx);
  EXPECT_FALSE(r.tx);
  EXPECT_TRUE(static_cast<bool>(r.error));
  char x = 'x';
  EXPECT_EQ(::send(sv[0], &x, 1, MSG_NOSIGNAL), 1);
  ::close(sv[0]);
  ::close(sv[1]);
}

TEST(KtlsTest, EveryTls13ConnectionHasStateOnlyRekeyKernelsFollowKeyUpdate)
{
  openssl_kdf const k;
  traffic_keys rx = made_up_keys13(0x1301, 1);
  traffic_keys tx = made_up_keys13(0x1301, 2);
  ktls::rekey_state_ptr rekey;
  ktls::rekey_state_ptr framing;
  {
    kernel_override const k614(6, 14);
    rekey = ktls::make_rekey_state(rx, tx, k);
  }
  {
    kernel_override const k613(6, 13);
    framing = ktls::make_rekey_state(rx, tx, k);
  }
  ASSERT_NE(rekey, nullptr);
  ASSERT_NE(framing, nullptr);  // a ticket may span records on any TLS 1.3 connection
  std::vector<std::uint8_t> const ku{24, 0, 0, 1, 0};
  std::error_code ec;
  // Re-key kernel: the KeyUpdate reaches setsockopt(TLS_RX), refused here (no socket).
  EXPECT_EQ(ktls::on_control_record(-1, rekey.get(), 22, as_bytes(ku), ec),
            ktls::control_action::failed);
  EXPECT_EQ(ec, std::errc::bad_file_descriptor);
  // Otherwise a protocol error before any socket call: the connection is replaced.
  EXPECT_EQ(ktls::on_control_record(-1, framing.get(), 22, as_bytes(ku), ec),
            ktls::control_action::failed);
  EXPECT_EQ(ec, make_error_code(errc::protocol_error));
  EXPECT_FALSE(ktls::flush_reply(-1, framing.get()));  // never owes a reply
  traffic_keys rx12;
  rx12.version = protocol_version::tls1_2;
  EXPECT_EQ(ktls::make_rekey_state(rx12, rx12, k), nullptr);
  EXPECT_FALSE(ktls::flush_reply(-1, nullptr));  // nothing owed
}

TEST(KtlsTest, ControlRecordRulesWithoutStateTls12)
{
  using A  = ktls::control_action;
  auto rec = [](std::vector<std::uint8_t> const& v) { return as_bytes(v); };
  std::error_code ec;
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 22, rec({0, 0, 0, 0}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 22, rec({0, 0, 0, 0, 0, 0, 0, 0}), ec),
            A::consumed);  // two HelloRequests
  std::vector<std::uint8_t> nst{4, 0, 0, 3, 9, 9, 9};
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 22, rec(nst), ec), A::consumed);
  // A message spanning records cannot be followed without state (TLS 1.3 always has one).
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 22, rec({4, 0, 0, 9, 1}), ec), A::failed);
  EXPECT_EQ(ec, make_error_code(errc::protocol_error));
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 22, rec({24, 0, 0, 1, 1}), ec), A::failed);
  EXPECT_EQ(ec, make_error_code(errc::protocol_error));  // KeyUpdate: reconnect
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 22, rec({}), ec), A::failed);
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 21, rec({1, 0}), ec), A::closed);
  EXPECT_EQ(ec, make_error_code(errc::closed));
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 21, rec({2, 0}), ec), A::closed);
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 21, rec({2, 40}), ec), A::failed);
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 21, rec({1, 0, 0}), ec), A::failed);
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 23, rec({1, 2, 3}), ec), A::failed);
  EXPECT_EQ(ktls::on_control_record(-1, nullptr, 20, rec({1}), ec), A::failed);
}

TEST(KtlsTest, ControlRecordRulesTls13WithoutKernelRekey)
{
  openssl_kdf const kdf;
  auto rec = [](std::vector<std::uint8_t> const& v) { return as_bytes(v); };
  std::error_code ec;
  using A         = ktls::control_action;
  traffic_keys rx = made_up_keys13(0x1301, 1);
  traffic_keys tx = made_up_keys13(0x1301, 2);
  auto const make = [&] {
    kernel_override const k613(6, 13);
    return ktls::make_rekey_state(rx, tx, kdf);
  };
  auto st = make();
  ASSERT_NE(st, nullptr);
  EXPECT_FALSE(ktls::handshake_pending(st.get()));
  // A 9-byte ticket: header and one body byte, the rest over two more records.
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({4, 0, 0, 9, 1}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({2, 3, 4, 5}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({6, 7, 8, 9}), ec), A::consumed);
  EXPECT_FALSE(ktls::handshake_pending(st.get()));
  // A ticket with its header split, ending in the record that carries a whole one.
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({4, 0}), ec), A::consumed);
  EXPECT_TRUE(ktls::handshake_pending(st.get()));
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({0, 2, 1}), ec), A::consumed);
  EXPECT_TRUE(ktls::handshake_pending(st.get()));
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({2, 4, 0, 0, 1, 7}), ec), A::consumed);
  // Every message complete: close_notify ends the stream.
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 21, rec({1, 0}), ec), A::closed);
  // An alert inside a ticket is an interleaving violation (RFC 8446 §5.1).
  auto mid = make();
  EXPECT_EQ(ktls::on_control_record(-1, mid.get(), 22, rec({4, 0, 0, 9, 1}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, mid.get(), 21, rec({1, 0}), ec), A::failed);
  // A KeyUpdate cannot be followed: a protocol error before any socket call (reconnect).
  auto ku = make();
  EXPECT_EQ(ktls::on_control_record(-1, ku.get(), 22, rec({24, 0, 0, 1, 1}), ec), A::failed);
  EXPECT_EQ(ec, make_error_code(errc::protocol_error));
  auto ku_after_ticket = make();
  EXPECT_EQ(ktls::on_control_record(
              -1, ku_after_ticket.get(), 22, rec({4, 0, 0, 1, 9, 24, 0, 0, 1, 0}), ec),
            A::failed);
  EXPECT_EQ(ec, make_error_code(errc::protocol_error));
}

TEST(KtlsTest, ControlRecordRulesLinux614PausesRxOnByte24AndResumes)
{
  openssl_kdf const kdf;
  auto rec = [](std::vector<std::uint8_t> const& v) { return as_bytes(v); };
  std::error_code ec;
  using A         = ktls::control_action;
  traffic_keys rx = made_up_keys13(0x1301, 1);
  traffic_keys tx = made_up_keys13(0x1301, 2);
  auto const make = [&](unsigned minor) {
    kernel_override const k(6, minor);
    return ktls::make_rekey_state(rx, tx, kdf);
  };
  // A ticket continuation starting with 24: TLS_RX is read back and set again. Without a
  // socket the getsockopt fails (EBADF), which shows the resume was attempted.
  auto st = make(14);
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({4, 0, 0, 9, 1}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({24, 3, 4}), ec), A::failed);
  EXPECT_EQ(ec, std::errc::bad_file_descriptor);
  // The first part of a KeyUpdate that continues in the next record: likewise.
  auto ku = make(14);
  EXPECT_EQ(ktls::on_control_record(-1, ku.get(), 22, rec({24, 0, 0, 1}), ec), A::failed);
  EXPECT_EQ(ec, std::errc::bad_file_descriptor);
  // A continuation not starting with 24 (24 later in it is ticket content): no socket call.
  auto other = make(14);
  EXPECT_EQ(ktls::on_control_record(-1, other.get(), 22, rec({4, 0, 0, 9, 1}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, other.get(), 22, rec({2, 24, 4}), ec), A::consumed);
  // Linux 6.13 never pauses: nothing to resume.
  auto old = make(13);
  EXPECT_EQ(ktls::on_control_record(-1, old.get(), 22, rec({4, 0, 0, 9, 1}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, old.get(), 22, rec({24, 3, 4}), ec), A::consumed);
}

TEST(KtlsTest, ControlRecordRulesWithRekeyStateTicketsAndKeyUpdate)
{
  openssl_kdf const kdf;
  auto rec = [](std::vector<std::uint8_t> const& v) { return as_bytes(v); };
  std::error_code ec;
  using A = ktls::control_action;
  ktls::override_kernel_version_for_testing(6, 14);
  traffic_keys rx = made_up_keys13(0x1301, 1);
  traffic_keys tx = made_up_keys13(0x1301, 2);
  auto st         = ktls::make_rekey_state(rx, tx, kdf);
  ktls::override_kernel_version_for_testing(0, 0);
  ASSERT_NE(st, nullptr);
  // A 9-byte ticket split over three records, header split too.
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({4, 0}), ec), A::consumed);
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({0, 9, 1, 2, 3}), ec), A::consumed);
  // An alert while the ticket is incomplete is an interleaving violation.
  auto bad = ktls::make_rekey_state(rx, tx, kdf);
  if (bad) {
    EXPECT_EQ(ktls::on_control_record(-1, bad.get(), 22, rec({4, 0, 0, 9, 1}), ec), A::consumed);
    EXPECT_EQ(ktls::on_control_record(-1, bad.get(), 21, rec({1, 0}), ec), A::failed);
  }
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({4, 5, 6, 7, 8, 9}), ec), A::consumed);
  // KeyUpdate framing errors fail before any re-key.
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({24, 0, 0, 2, 0, 0}), ec), A::failed);
  auto st2 = ktls::make_rekey_state(rx, tx, kdf);
  if (st2) {
    EXPECT_EQ(ktls::on_control_record(-1, st2.get(), 22, rec({24, 0, 0, 1, 2}), ec), A::failed);
  }
  auto st3 = ktls::make_rekey_state(rx, tx, kdf);
  if (st3) {
    EXPECT_EQ(ktls::on_control_record(-1, st3.get(), 22, rec({24, 0, 0, 1, 0, 4}), ec), A::failed);
    // A well-formed KeyUpdate on a socket without kTLS: the TLS_RX re-key itself fails.
    auto st4 = ktls::make_rekey_state(rx, tx, kdf);
    EXPECT_EQ(ktls::on_control_record(-1, st4.get(), 22, rec({24, 0, 0, 1, 1}), ec), A::failed);
    EXPECT_TRUE(static_cast<bool>(ec));
  }
  EXPECT_EQ(ktls::on_control_record(-1, st.get(), 22, rec({2, 0, 0, 0}), ec), A::failed);
}
