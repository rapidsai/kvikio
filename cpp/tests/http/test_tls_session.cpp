/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * @file test_tls_session.cpp
 * @brief The OpenSSL `tls::session` against a loopback TLS server: handshakes (TLS 1.2 / 1.3,
 * AES-128/256-GCM), verification (CA file and blob, wrong host, unknown CA, IP literals, verify
 * off), key export against the server's view (and after a TLS 1.2 Finished split across
 * records), user-space tiers 2 (built-in opener + library sealer) and 1 (library opener and
 * sealer after `detach_from_socket`) with KeyUpdates, tickets, close_notify and tampered records,
 * the SIGPIPE guard, session resumption and SSLKEYLOGFILE.
 */

#include <openssl/ssl.h>
#include <signal.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/tls/key_schedule.hpp"
#include "experimental/http/tls/openssl_internal.hpp"
#include "experimental/http/tls/record_opener.hpp"
#include "experimental/http/tls/tls.hpp"
#include "tls_test_pki.hpp"
#include "tls_test_server.hpp"

using namespace kvikio::experimental::detail::tls;
namespace t    = kvikio::test::tls;
namespace ossl = kvikio::experimental::detail::tls::openssl;

namespace {

config trusting(ktls_mode k = ktls_mode::disable)
{
  config c;
  c.ca_blob = t::default_pki().ca.cert_pem;
  c.ktls    = k;
  return c;
}

t::server_ctx_options server_version(int v)
{
  t::server_ctx_options o;
  o.min_version = v;
  o.max_version = v;
  return o;
}

/// A client connection: a non-blocking socket and a session on it.
struct client {
  void connect(provider const& p,
               std::uint16_t port,
               std::string_view host = "localhost",
               bool ipv6             = false)
  {
    fd = t::unique_fd{t::connect_loopback(port, ipv6)};
    ASSERT_GE(fd.get(), 0);
    std::error_code ec;
    s = p.new_session(fd.get(), {host, port}, ec);
    ASSERT_NE(s, nullptr);
    EXPECT_FALSE(ec);
  }
  std::error_code handshake() { return t::drive_handshake(*s, fd.get()); }
  std::string error_text() const
  {
    std::array<char, 256> b{};
    s->describe_error(b);
    return b.data();
  }

  t::unique_fd fd;
  std::unique_ptr<session> s;
};

bool same_hex(std::string const& hex, traffic_keys const& k)
{
  static constexpr char digits[] = "0123456789abcdef";
  std::string h;
  for (std::size_t i = 0; i < k.secret_len; ++i) {
    h.push_back(digits[k.secret[i] >> 4]);
    h.push_back(digits[k.secret[i] & 0xF]);
  }
  return !hex.empty() && h == hex;
}

/// User-space TLS on a finished session: tier 2 (built-in opener) or tier 1 (library opener).
struct user_tls {
  void attach(provider const& p, client& c, bool tier2)
  {
    if (tier2) {
      traffic_keys rx_keys;
      ASSERT_FALSE(c.s->export_keys(direction::receive, rx_keys));
      std::error_code ec;
      own = make_record_opener(std::move(rx_keys), p, ec);
      ASSERT_NE(own, nullptr);
    }
    ASSERT_FALSE(c.s->detach_from_socket());
    ASSERT_FALSE(c.s->detach_from_socket());  // idempotent
    sealer = c.s->sealer();
    ASSERT_NE(sealer, nullptr);
    rx.fd     = c.fd.get();
    rx.opener = tier2 ? own.get() : c.s->opener();
    ASSERT_NE(rx.opener, nullptr);
    rx.on_key_update = [this] { return !sealer->request_key_update_reply(); };
  }
  std::unique_ptr<record_opener> own;
  record_sealer* sealer{nullptr};
  t::user_rx rx;
};

/// RAII setenv/unsetenv restoring the previous value.
class scoped_env {
 public:
  scoped_env(char const* name, std::optional<std::string> value) : _name(name)
  {
    if (char const* old = std::getenv(name)) { _old = old; }
    if (value) {
      ::setenv(name, value->c_str(), 1);
    } else {
      ::unsetenv(name);
    }
  }
  ~scoped_env()
  {
    if (_old) {
      ::setenv(_name.c_str(), _old->c_str(), 1);
    } else {
      ::unsetenv(_name.c_str());
    }
  }
  scoped_env(scoped_env const&)            = delete;
  scoped_env& operator=(scoped_env const&) = delete;

 private:
  std::string _name;
  std::optional<std::string> _old;
};

}  // namespace

TEST(TlsSessionTest, Tls12And13HandshakesWithAesGcmVerifyOn)
{
  struct hs_case {
    char const* name;
    int version;
    char const* suites;
    std::uint16_t suite;
    aead_cipher cipher;
    bool ca_file;
  };
  for (hs_case const& hc : {hs_case{"1.3 AES-128",
                                    TLS1_3_VERSION,
                                    "TLS_AES_128_GCM_SHA256",
                                    0x1301,
                                    aead_cipher::aes_128_gcm,
                                    false},
                            hs_case{"1.3 AES-256",
                                    TLS1_3_VERSION,
                                    "TLS_AES_256_GCM_SHA384",
                                    0x1302,
                                    aead_cipher::aes_256_gcm,
                                    true},
                            hs_case{"1.2 AES-128",
                                    TLS1_2_VERSION,
                                    "ECDHE-ECDSA-AES128-GCM-SHA256",
                                    0xC02B,
                                    aead_cipher::aes_128_gcm,
                                    true},
                            hs_case{"1.2 AES-256",
                                    TLS1_2_VERSION,
                                    "ECDHE-ECDSA-AES256-GCM-SHA384",
                                    0xC02C,
                                    aead_cipher::aes_256_gcm,
                                    false}}) {
    SCOPED_TRACE(hc.name);
    t::server_ctx_options so = server_version(hc.version);
    if (hc.version == TLS1_3_VERSION) {
      so.ciphersuites = hc.suites;
    } else {
      so.cipher_list = hc.suites;
    }
    std::atomic<bool> sni_ok{false};
    t::loopback_server srv(t::make_server_ctx(t::default_pki(), so), [&](t::server_conn& c) {
      char const* sni = SSL_get_servername(c.ssl(), TLSEXT_NAMETYPE_host_name);
      sni_ok          = sni != nullptr && std::string_view{sni} == "localhost";
      c.wait_peer_close();
    });
    std::optional<t::ca_file> file;
    config cfg = trusting();
    if (hc.ca_file) {
      file.emplace();
      cfg.ca_blob.clear();
      cfg.ca_file = file->path();
    }
    auto const p = make_openssl_provider(cfg);
    {
      client c;
      ASSERT_NO_FATAL_FAILURE(
        c.connect(*p, srv.port(), "LocalHost."));  // normalised: lower-cased, trailing dot dropped
      ASSERT_FALSE(c.handshake());
      session_info const i = c.s->info();
      EXPECT_EQ(
        i.version,
        (hc.version == TLS1_3_VERSION ? protocol_version::tls1_3 : protocol_version::tls1_2));
      EXPECT_EQ(i.cipher_suite, hc.suite);
      EXPECT_EQ(i.cipher, hc.cipher);
      EXPECT_TRUE(i.alpn_http11);
      EXPECT_FALSE(i.resumed);
      EXPECT_EQ(i.buffered_bytes, 0U);
      std::error_code ec;
      EXPECT_EQ(c.s->handshake(ec), handshake_status::done);  // idempotent once done
    }
    srv.join();
    EXPECT_TRUE(sni_ok);
    EXPECT_EQ(srv.accepted(), 1U);
  }
}

TEST(TlsSessionTest, VerifyWrongHostnameFails)
{
  t::loopback_server srv4(t::make_server_ctx(t::default_pki()),
                          [](t::server_conn& c) { c.wait_peer_close(); });
  auto const p = make_openssl_provider(trusting());
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv4.port(), "other.example"));
  EXPECT_EQ(c.handshake(), make_error_code(errc::verify_failed));
  EXPECT_NE(c.error_text().find("verify"), std::string::npos);
}

TEST(TlsSessionTest, VerifyUnknownCaFails)
{
  t::loopback_server srv4(t::make_server_ctx(t::default_pki()),
                          [](t::server_conn& c) { c.wait_peer_close(); });
  config cfg   = trusting();
  cfg.ca_blob  = t::make_pki().ca.cert_pem;  // a different, unrelated CA
  auto const q = make_openssl_provider(cfg);
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*q, srv4.port()));
  EXPECT_EQ(c.handshake(), make_error_code(errc::verify_failed));
  EXPECT_FALSE(c.error_text().empty());
}

TEST(TlsSessionTest, VerifyOffAcceptsUnknownCa)
{
  t::loopback_server srv4(t::make_server_ctx(t::default_pki()),
                          [](t::server_conn& c) { c.wait_peer_close(); });
  config cfg   = trusting();
  cfg.verify   = false;
  cfg.ca_blob  = t::make_pki().ca.cert_pem;
  auto const q = make_openssl_provider(cfg);
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*q, srv4.port(), "whatever.example"));
  EXPECT_FALSE(c.handshake());
}

TEST(TlsSessionTest, IpLiteralVerifiedAgainstIpSanNoSniSent)
{
  std::atomic<int> sni_seen{0};
  t::loopback_server srv4(t::make_server_ctx(t::default_pki()), [&](t::server_conn& c) {
    if (SSL_get_servername(c.ssl(), TLSEXT_NAMETYPE_host_name) != nullptr) { ++sni_seen; }
    c.wait_peer_close();
  });
  auto const p = make_openssl_provider(trusting());
  {
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv4.port(), "127.0.0.1"));
    EXPECT_FALSE(c.handshake());
    client wrong;
    ASSERT_NO_FATAL_FAILURE(wrong.connect(*p, srv4.port(), "127.0.0.2"));
    EXPECT_EQ(wrong.handshake(), make_error_code(errc::verify_failed));
  }
  srv4.join();
  EXPECT_EQ(sni_seen.load(), 0);
}

TEST(TlsSessionTest, SniOverrideReplacesHostForSniAndIdentity)
{
  t::loopback_server srv4(t::make_server_ctx(t::default_pki()),
                          [](t::server_conn& c) { c.wait_peer_close(); });
  config cfg       = trusting();
  cfg.sni_override = "localhost";
  auto const q     = make_openssl_provider(cfg);
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*q, srv4.port(), "bogus.example"));
  EXPECT_FALSE(c.handshake());
}

TEST(TlsSessionTest, Ipv6LiteralWithBrackets)
{
  auto const p = make_openssl_provider(trusting());
  std::unique_ptr<t::loopback_server> srv6;
  try {
    srv6 = std::make_unique<t::loopback_server>(
      t::make_server_ctx(t::default_pki()), [](t::server_conn& c) { c.wait_peer_close(); }, true);
  } catch (std::exception const&) {
    GTEST_SKIP() << "no IPv6 loopback";
  }
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv6->port(), "[::1]", true));
  EXPECT_FALSE(c.handshake());
}

TEST(TlsSessionTest, EmptyOrOverlongHostOrBadFdRefusedBeforeIo)
{
  using namespace std::string_view_literals;
  t::loopback_server srv4(t::make_server_ctx(t::default_pki()),
                          [](t::server_conn& c) { c.wait_peer_close(); });
  auto const p = make_openssl_provider(trusting());
  t::unique_fd fd(t::connect_loopback(srv4.port()));
  std::error_code ec;
  EXPECT_EQ(p->new_session(fd.get(), {"", 443}, ec), nullptr);
  EXPECT_EQ(ec, std::make_error_code(std::errc::invalid_argument));
  EXPECT_EQ(p->new_session(fd.get(), {std::string(300, 'a'), 443}, ec), nullptr);
  // Embedded NUL bytes must be rejected by normalize_host() and new_session().
  for (std::string_view const bad :
       {"good.example.com\0.evil.com"sv, "localhost\0."sv, "[::1\0]"sv}) {
    std::array<char, 256> norm{};
    bool is_ip = false;
    EXPECT_FALSE(ossl::normalize_host(bad, norm, is_ip));
    ec.clear();
    EXPECT_EQ(p->new_session(fd.get(), {bad, 443}, ec), nullptr);
    EXPECT_EQ(ec, std::make_error_code(std::errc::invalid_argument));
  }
  EXPECT_EQ(p->new_session(-1, {"localhost", 443}, ec), nullptr);
}

TEST(TlsSessionTest, ExportedKeysTls13BothTrafficSecretsWipedOnceExported)
{
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_3_VERSION)),
                         [](t::server_conn& c) { c.wait_peer_close(); });
  auto const p = make_openssl_provider(trusting(ktls_mode::prefer));
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
  ASSERT_FALSE(c.handshake());
  traffic_keys rx;
  traffic_keys tx;
  ASSERT_FALSE(c.s->export_keys(direction::receive, rx));
  ASSERT_FALSE(c.s->export_keys(direction::send, tx));
  // The server logs the client secret once it processed our Finished (SSL_accept returned).
  for (int i = 0; i < 500 && srv.accepted() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_EQ(srv.accepted(), 1U);
  EXPECT_TRUE(same_hex(srv.keylog_secret("SERVER_TRAFFIC_SECRET_0"), rx));
  EXPECT_TRUE(same_hex(srv.keylog_secret("CLIENT_TRAFFIC_SECRET_0"), tx));
  for (traffic_keys const* k : {&rx, &tx}) {
    EXPECT_EQ(k->version, protocol_version::tls1_3);
    EXPECT_EQ(k->cipher_suite, 0x1301U);
    EXPECT_EQ(k->cipher, aead_cipher::aes_128_gcm);
    EXPECT_EQ(k->key_len, 16U);
    EXPECT_EQ(k->iv_len, 12U);
    EXPECT_EQ(k->secret_len, 32U);
    EXPECT_EQ(k->sequence, 0U);
  }
  // The key and IV are the RFC 8446 §7.3 derivation of the secret.
  std::array<std::uint8_t, 16> key{};
  std::array<std::uint8_t, 12> iv{};
  ASSERT_FALSE(tls13_traffic_keys(p->kdf(),
                                  suite_of(protocol_version::tls1_3, 0x1301),
                                  std::span<std::uint8_t const>(rx.secret.data(), 32),
                                  key,
                                  iv));
  EXPECT_TRUE(std::equal(key.begin(), key.end(), rx.key.begin()));
  EXPECT_EQ(iv, rx.iv);
  traffic_keys again;
  EXPECT_EQ(c.s->export_keys(direction::receive, again), make_error_code(errc::not_supported));
}

TEST(TlsSessionTest, ExportedKeysTls13UserSpaceOnlyClientSecretNeverCaptured)
{
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_3_VERSION)),
                         [](t::server_conn& c) { c.wait_peer_close(); });
  auto const p = make_openssl_provider(trusting(ktls_mode::disable));
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
  ASSERT_FALSE(c.handshake());
  traffic_keys k;
  EXPECT_EQ(c.s->export_keys(direction::send, k), make_error_code(errc::not_supported));
  EXPECT_EQ(k.key_len, 0U);
  EXPECT_FALSE(c.s->export_keys(direction::receive, k));
  config lib      = trusting(ktls_mode::disable);
  lib.fallback_rx = user_space_rx::library;  // tier 1 only: no capture at all
  auto const q    = make_openssl_provider(lib);
  client d;
  ASSERT_NO_FATAL_FAILURE(d.connect(*q, srv.port()));
  ASSERT_FALSE(d.handshake());
  EXPECT_EQ(d.s->export_keys(direction::receive, k), make_error_code(errc::not_supported));
}

TEST(TlsSessionTest, ExportedKeysTls12KeyBlockSequence1BothDirections)
{
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_2_VERSION)),
                         [](t::server_conn& c) { c.wait_peer_close(); });
  auto const p = make_openssl_provider(trusting(ktls_mode::prefer));
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
  ASSERT_FALSE(c.handshake());
  traffic_keys rx;
  traffic_keys tx;
  ASSERT_FALSE(c.s->export_keys(direction::receive, rx));
  ASSERT_FALSE(c.s->export_keys(direction::send, tx));
  EXPECT_EQ(rx.version, protocol_version::tls1_2);
  EXPECT_EQ(rx.sequence, 1U);
  EXPECT_EQ(tx.sequence, 1U);
  EXPECT_EQ(rx.iv_len, 4U);
  EXPECT_EQ(rx.secret_len, 0U);
  // Server view: the same block from the server's master secret and the hello randoms. The
  // server records them only after its SSL_accept returned, which can lag our handshake.
  for (int i = 0; i < 500 && srv.accepted() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_EQ(srv.accepted(), 1U);
  std::vector<std::uint8_t> const master = srv.master_key();
  ASSERT_EQ(master.size(), 48U);
  auto const cr = srv.client_random();
  auto const sr = srv.server_random();
  tls12_key_block kb;
  ASSERT_FALSE(tls12_derive_key_block(
    p->kdf(), suite_of(protocol_version::tls1_2, rx.cipher_suite), master, cr, sr, kb));
  EXPECT_EQ(rx.key_len, kb.key_len);
  EXPECT_TRUE(std::equal(rx.key.begin(), rx.key.begin() + rx.key_len, kb.server_write_key.begin()));
  EXPECT_TRUE(std::equal(tx.key.begin(), tx.key.begin() + tx.key_len, kb.client_write_key.begin()));
  EXPECT_TRUE(std::equal(rx.iv.begin(), rx.iv.begin() + 4, kb.server_write_iv.begin()));
  EXPECT_TRUE(std::equal(tx.iv.begin(), tx.iv.begin() + 4, kb.client_write_iv.begin()));
  // Exporting TLS 1.2 keys again works (nothing captured); after detach it does not.
  traffic_keys again;
  ASSERT_FALSE(c.s->export_keys(direction::receive, again));
  EXPECT_EQ(again.key, rx.key);
  ASSERT_FALSE(c.s->detach_from_socket());
  EXPECT_EQ(c.s->export_keys(direction::receive, again), make_error_code(errc::not_supported));
}

TEST(TlsSessionTest, Tls12FinishedSplitAcrossRecordsThenAppData)
{
  // RFC 5246 §6.2.1 lets the server split its Finished: the records it took carry sequence
  // numbers 0 .. n-1 under the new keys, so the receive sequence handed on is n, not 1.
  for (std::size_t const piece : {std::size_t{8}, std::size_t{5}}) {  // 2 and 4 records
    std::uint64_t const records = (16 + piece - 1) / piece;
    for (bool const tier2 : {true, false}) {
      SCOPED_TRACE((tier2 ? std::string{"tier 2, "} : std::string{"tier 1, "}) + "Finished in " +
                   std::to_string(records) + " records");
      std::atomic<bool> request_ok{false};
      t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_2_VERSION)),
                             [&](t::server_conn& c) {
                               request_ok = c.expect_pattern(1000, 1);
                               c.send_pattern(100'000, 2);
                               c.close_notify();
                               c.wait_peer_close();
                             });
      srv.split_tls12_finished(piece);
      auto const p = make_openssl_provider(trusting(ktls_mode::disable));
      {
        client c;
        ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
        ASSERT_FALSE(c.handshake());
        traffic_keys rx;
        traffic_keys tx;
        ASSERT_FALSE(c.s->export_keys(direction::receive, rx));
        ASSERT_FALSE(c.s->export_keys(direction::send, tx));
        EXPECT_EQ(rx.sequence, records);
        EXPECT_EQ(tx.sequence, 1U);  // our Finished went in one record
        user_tls u;
        ASSERT_NO_FATAL_FAILURE(u.attach(*p, c, tier2));
        ASSERT_TRUE(t::send_sealed(c.fd.get(), *u.sealer, t::pattern(1000, 1)));
        std::vector<std::byte> got(100'000);
        ASSERT_TRUE(u.rx.receive(got));  // tier 2 decrypts with the exported sequence number
        EXPECT_EQ(t::check_pattern(got, 2), std::string_view::npos);
        EXPECT_TRUE(u.rx.wait_closed());
      }
      srv.join();
      EXPECT_TRUE(request_ok);
      EXPECT_EQ(srv.finished_records(), records);
    }
  }
}

TEST(TlsSessionTest, UserSpaceTiersRoundTripWithKeyUpdateTicketsAndCloseNotify)
{
  for (bool const tier2 : {true, false}) {
    for (int const version : {TLS1_3_VERSION, TLS1_2_VERSION}) {
      bool const tls13 = version == TLS1_3_VERSION;
      SCOPED_TRACE((tier2 ? std::string{"tier 2 "} : std::string{"tier 1 "}) +
                   (tls13 ? "TLS 1.3" : "TLS 1.2"));
      std::atomic<bool> request_ok{false};
      std::atomic<bool> second_ok{false};
      std::atomic<unsigned> key_updates_at_server{0};
      t::loopback_server srv(
        t::make_server_ctx(t::default_pki(), server_version(version)), [&](t::server_conn& c) {
          request_ok = c.expect_pattern(1000, 1);
          if (!request_ok) { return; }
          c.send_pattern(100'000, 2);
          if (tls13) {
            c.new_session_ticket();  // a ticket mid-stream
            c.key_update(true);      // the client owes a reply before its next record
          }
          c.send_pattern(100'000, 2, 100'000);
          second_ok             = c.expect_pattern(70'000, 3);
          key_updates_at_server = c.key_updates_received();
          c.send_pattern(5'000, 4);
          c.close_notify();
          c.wait_peer_close();
        });
      auto const p = make_openssl_provider(trusting(ktls_mode::disable));
      {
        client c;
        ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
        ASSERT_FALSE(c.handshake());
        user_tls u;
        ASSERT_NO_FATAL_FAILURE(u.attach(*p, c, tier2));
        ASSERT_TRUE(t::send_sealed(c.fd.get(), *u.sealer, t::pattern(1000, 1)));
        std::vector<std::byte> got(200'000);
        ASSERT_TRUE(u.rx.receive(got, 7'000));
        EXPECT_EQ(t::check_pattern(got, 2), std::string_view::npos);
        EXPECT_EQ(u.rx.key_updates, (tls13 ? 1U : 0U));
        // The owed KeyUpdate reply goes out ahead of this request (RFC 8446 §4.6.3).
        ASSERT_TRUE(t::send_sealed(c.fd.get(), *u.sealer, t::pattern(70'000, 3), 2));
        std::vector<std::byte> tail(5'000);
        ASSERT_TRUE(u.rx.receive(tail));
        EXPECT_EQ(t::check_pattern(tail, 4), std::string_view::npos);
        EXPECT_TRUE(u.rx.wait_closed());  // close_notify
        EXPECT_TRUE(u.rx.closed);
        auto const r = u.rx.opener->open(u.rx.ring.view(), {}, 0, false);
        EXPECT_EQ(r.stop, open_stop::closed);  // sticky
        EXPECT_EQ(u.rx.opener->pending(), 0U);
        if (tier2) {
          auto const& b = dynamic_cast<builtin_record_opener const&>(*u.rx.opener);
          EXPECT_EQ(b.counters().tickets, (tls13 ? 3U : 0U));  // 2 after the handshake + 1
          EXPECT_EQ(b.counters().key_updates, (tls13 ? 1U : 0U));
        }
      }
      srv.join();
      EXPECT_TRUE(request_ok);
      EXPECT_TRUE(second_ok);
      EXPECT_EQ(key_updates_at_server, (tls13 ? 1U : 0U));
    }
  }
}

TEST(TlsSessionTest, TamperedRecordFailsBothUserSpaceTiers)
{
  for (bool const tier2 : {true, false}) {
    SCOPED_TRACE(tier2 ? "tier 2" : "tier 1");
    t::loopback_server srv(t::make_server_ctx(t::default_pki()), [&](t::server_conn& c) {
      c.send_pattern(3000, 5);
      c.send_tampered(t::pattern(4000, 6), 100);  // inside the encrypted body
      c.wait_peer_close();
    });
    auto const p = make_openssl_provider(trusting(ktls_mode::disable));
    {
      client c;
      ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
      ASSERT_FALSE(c.handshake());
      user_tls u;
      ASSERT_NO_FATAL_FAILURE(u.attach(*p, c, tier2));
      std::vector<std::byte> got(3000);
      ASSERT_TRUE(u.rx.receive(got));
      EXPECT_EQ(t::check_pattern(got, 5), std::string_view::npos);
      std::vector<std::byte> bad(4000, std::byte{0x5A});
      EXPECT_FALSE(u.rx.receive(bad));
      EXPECT_TRUE(u.rx.failed);
      EXPECT_EQ(u.rx.opener->error(), make_error_code(errc::protocol_error));
      // No forged plaintext stays in the window: tier 2 decrypted the record straight into it and
      // wiped it; tier 1 never wrote unverified bytes there.
      std::byte const left_over = tier2 ? std::byte{0} : std::byte{0x5A};
      EXPECT_TRUE(std::all_of(bad.begin(), bad.end(), [&](std::byte b) { return b == left_over; }));
      auto const r = u.rx.opener->open(u.rx.ring.view(), {}, 0, false);
      EXPECT_EQ(r.stop, open_stop::failed);  // sticky
    }
  }
}

TEST(TlsSessionTest, Tier1KeyUpdateStormDrainsLibraryControlOutput)
{
  constexpr int updates = 120;
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_3_VERSION)),
                         [&](t::server_conn& c) {
                           for (int i = 0; i < updates; ++i) {
                             c.key_update(true);
                             c.send_pattern(1, 7, static_cast<std::uint64_t>(i));
                           }
                           c.send_pattern(10, 8);
                           c.wait_peer_close();
                         });
  auto const p = make_openssl_provider(trusting(ktls_mode::disable));
  {
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
    ASSERT_FALSE(c.handshake());
    user_tls u;
    ASSERT_NO_FATAL_FAILURE(u.attach(*p, c, false));
    unsigned flushes = 0;
    // Answer every stop by sending whatever the library owes right away.
    u.rx.on_key_update = [&] {
      ++flushes;
      return !u.sealer->request_key_update_reply() && t::send_sealed(c.fd.get(), *u.sealer, {});
    };
    std::vector<std::byte> got(updates);
    ASSERT_TRUE(u.rx.receive(got));
    EXPECT_EQ(t::check_pattern(got, 7), std::string_view::npos);
    std::vector<std::byte> tail(10);
    ASSERT_TRUE(u.rx.receive(tail));
    EXPECT_EQ(t::check_pattern(tail, 8), std::string_view::npos);
    EXPECT_GE(flushes, 1U);
    EXPECT_FALSE(u.rx.failed);
  }
}

TEST(TlsSessionTest, Tier1SealDuringFragmentedTls13PostHandshakeDoesNotBreakSession)
{
  std::mutex mu;
  std::condition_variable cv;
  std::size_t rec1_len{0};
  std::size_t rest_len{0};
  bool first_sent{false};
  bool send_rest{false};
  bool server_setup_ok{false};
  std::atomic<bool> request_ok{false};
  std::atomic<unsigned> server_ku_rx{0};

  t::server_ctx_options so = server_version(TLS1_3_VERSION);
  so.num_tickets           = 0;  // keep handshake tickets out of the way of our split ticket
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), so), [&](t::server_conn& c) {
    // Produce a multi-record TLS 1.3 NewSessionTicket, then send only the first record.
    std::vector<unsigned char> const app_data(4096, 0x42);
    SSL_SESSION* const sess = SSL_get_session(c.ssl());
    bool ok =
      sess != nullptr &&
      SSL_SESSION_set1_ticket_appdata(sess, app_data.data(), app_data.size()) == 1 &&
      SSL_set_max_send_fragment(c.ssl(), static_cast<long>(t::spanning_ticket_record)) == 1 &&
      SSL_new_session_ticket(c.ssl()) == 1 && SSL_do_handshake(c.ssl()) == 1;
    (void)SSL_set_max_send_fragment(c.ssl(), SSL3_RT_MAX_PLAIN_LENGTH);
    std::vector<std::byte> const wire = c.take();
    std::size_t r1                    = 0;
    if (ok && wire.size() >= 5) {
      r1 = 5U + ((static_cast<std::size_t>(wire[3]) << 8) | static_cast<std::size_t>(wire[4]));
      ok = r1 < wire.size() && c.send_raw(std::span<std::byte const>(wire.data(), r1));
    } else {
      ok = false;
    }
    {
      std::lock_guard l(mu);
      server_setup_ok = ok;
      rec1_len        = r1;
      rest_len        = ok ? (wire.size() - r1) : 0;
      first_sent      = true;
    }
    cv.notify_all();
    if (!ok) { return; }
    {
      std::unique_lock l(mu);
      if (!cv.wait_for(l, std::chrono::seconds(5), [&] { return send_rest; })) { return; }
    }
    if (!c.send_raw(std::span<std::byte const>(wire.data() + r1, wire.size() - r1))) { return; }
    request_ok   = c.expect_pattern(1024, 42);
    server_ku_rx = c.key_updates_received();
    if (!request_ok) { return; }
    c.send_pattern(512, 99);
    c.close_notify();
    c.wait_peer_close();
  });

  auto const p = make_openssl_provider(trusting(ktls_mode::disable));
  {
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
    ASSERT_FALSE(c.handshake());
    user_tls u;
    ASSERT_NO_FATAL_FAILURE(u.attach(*p, c, false));

    auto release_rest = [&] {
      {
        std::lock_guard l(mu);
        send_rest = true;
      }
      cv.notify_all();
    };
    struct rest_guard {
      decltype(release_rest)& fn;
      ~rest_guard() { fn(); }
    } const ensure_release{release_rest};

    std::size_t want_rec1 = 0;
    std::size_t want_rest = 0;
    {
      std::unique_lock l(mu);
      ASSERT_TRUE(cv.wait_for(l, std::chrono::seconds(5), [&] { return first_sent; }));
      ASSERT_TRUE(server_setup_ok);
      want_rec1 = rec1_len;
      want_rest = rest_len;
    }

    auto recv_bytes = [&](std::size_t target) -> bool {
      while (u.rx.ring.size() < target) {
        if (!t::wait_fd(c.fd.get(), POLLIN, 5000)) { return false; }
        ssize_t const n = u.rx.ring.recv_from(c.fd.get());
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR)) { return false; }
      }
      return true;
    };

    // Pull record 1 of the fragmented post-handshake ticket into rx_open().
    ASSERT_TRUE(recv_bytes(want_rec1));
    std::array<std::byte, 64> rx_buf{};
    iovec const rx_iov{rx_buf.data(), rx_buf.size()};
    auto const r1 =
      u.rx.opener->open(u.rx.ring.view(), std::span<iovec const>(&rx_iov, 1), 0, false);
    u.rx.ring.consume(r1.consumed);
    EXPECT_EQ(r1.consumed, want_rec1);
    EXPECT_EQ(r1.plaintext, 0U);
    EXPECT_EQ(r1.stop, open_stop::starved);

    // 1. Empty seal (pending == 0) with no KeyUpdate scheduled must not invoke SSL_do_handshake
    //    or break TX.
    std::vector<std::byte> out(4096);
    auto const s0 = u.sealer->seal({}, 0, out, 1);
    EXPECT_FALSE(s0.error);
    EXPECT_EQ(s0.ciphertext, 0U);
    EXPECT_EQ(s0.plaintext, 0U);
    EXPECT_FALSE(s0.output_full);

    // 2. Sealing application data (pending > 0) while OpenSSL is mid-read of the post-handshake
    //    ticket must return recoverable operation_would_block, not break the session.
    std::vector<std::byte> const req = t::pattern(1024, 42);
    iovec const req_iov{const_cast<std::byte*>(req.data()), req.size()};
    auto const s1 = u.sealer->seal(std::span<iovec const>(&req_iov, 1), 0, out, 1);
    EXPECT_EQ(s1.error, std::make_error_code(std::errc::operation_would_block));
    EXPECT_EQ(s1.plaintext, 0U);

    // 3. Scheduling a KeyUpdate reply and running an empty seal mid-fragmented-ticket also returns
    //    recoverable operation_would_block without breaking TX.
    EXPECT_FALSE(u.sealer->request_key_update_reply());
    auto const s2 = u.sealer->seal({}, 0, out, 1);
    EXPECT_EQ(s2.error, std::make_error_code(std::errc::operation_would_block));

    // Release the rest of the ticket; once rx_open() consumes it, sealing succeeds cleanly.
    release_rest();
    ASSERT_TRUE(recv_bytes(want_rest));
    auto const r2 =
      u.rx.opener->open(u.rx.ring.view(), std::span<iovec const>(&rx_iov, 1), 0, false);
    u.rx.ring.consume(r2.consumed);
    EXPECT_EQ(r2.consumed, want_rest);
    EXPECT_EQ(r2.plaintext, 0U);
    EXPECT_EQ(r2.stop, open_stop::starved);

    ASSERT_TRUE(t::send_sealed(c.fd.get(), *u.sealer, req));
    std::vector<std::byte> reply(512);
    ASSERT_TRUE(u.rx.receive(reply));
    EXPECT_EQ(t::check_pattern(reply, 99), std::string_view::npos);
    EXPECT_TRUE(u.rx.wait_closed());
  }
  srv.join();
  EXPECT_TRUE(request_ok);
  EXPECT_EQ(server_ku_rx.load(), 1U);
}

TEST(TlsSessionTest, Tier1ConsumesTicketsAndFeedsSessionCacheTls13Resumption)
{
  config cfg        = trusting(ktls_mode::disable);
  cfg.fallback_rx   = user_space_rx::library;
  cfg.session_cache = true;
  auto const p      = make_openssl_provider(cfg);
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_3_VERSION)),
                         [](t::server_conn& c) {
                           c.send_pattern(100, 1);
                           c.wait_peer_close();
                         });
  {
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
    ASSERT_FALSE(c.handshake());
    EXPECT_FALSE(c.s->info().resumed);
    user_tls u;
    ASSERT_NO_FATAL_FAILURE(u.attach(*p, c, false));
    std::vector<std::byte> got(100);
    ASSERT_TRUE(u.rx.receive(got));  // the two tickets come first and reach the cache
  }
  {
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
    ASSERT_FALSE(c.handshake());
    EXPECT_TRUE(c.s->info().resumed);
  }
}

TEST(TlsSessionTest, Tls12SessionResumedOnNextConnectionOptIn)
{
  config cfg        = trusting(ktls_mode::disable);
  cfg.max_version   = version_bound::tls1_2;
  cfg.session_cache = true;
  auto const p      = make_openssl_provider(cfg);
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_2_VERSION)),
                         [](t::server_conn& c) { c.wait_peer_close(); });
  {
    client first;
    ASSERT_NO_FATAL_FAILURE(first.connect(*p, srv.port()));
    ASSERT_FALSE(first.handshake());
    EXPECT_FALSE(first.s->info().resumed);
  }
  {
    client second;
    ASSERT_NO_FATAL_FAILURE(second.connect(*p, srv.port()));
    ASSERT_FALSE(second.handshake());
    EXPECT_TRUE(second.s->info().resumed);
  }
  {
    client other;
    ASSERT_NO_FATAL_FAILURE(
      other.connect(*p, srv.port(), "127.0.0.1"));  // different endpoint key: no session
    ASSERT_FALSE(other.handshake());
    EXPECT_FALSE(other.s->info().resumed);
  }
  // Off by default: never resumed.
  auto const q = make_openssl_provider(trusting(ktls_mode::disable));
  for (int i = 0; i < 2; ++i) {
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*q, srv.port()));
    ASSERT_FALSE(c.handshake());
    EXPECT_FALSE(c.s->info().resumed);
  }
}

TEST(TlsSessionTest, PeerResetNeverRaisesSigpipeInCaller)
{
  // OpenSSL's socket BIO writes with write(2). In a child with the default SIGPIPE disposition,
  // a handshake towards a closed peer must fail with an error code, not kill the process.
  auto const p    = make_openssl_provider(trusting());
  pid_t const pid = ::fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    ::signal(SIGPIPE, SIG_DFL);
    int sv[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK, 0, sv) != 0) { ::_exit(2); }
    ::close(sv[1]);  // peer gone: the ClientHello write gets EPIPE (+ SIGPIPE without the guard)
    std::error_code ec;
    auto s = p->new_session(sv[0], {"localhost", 443}, ec);
    if (s == nullptr) { ::_exit(4); }
    auto const st = s->handshake(ec);
    bool const ok = st == handshake_status::failed && ec == make_error_code(errc::handshake_failed);
    ::_exit(ok ? 0 : 3);
  }
  int status = 0;
  ASSERT_EQ(::waitpid(pid, &status, 0), pid);
  EXPECT_FALSE(WIFSIGNALED(status));
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(TlsSessionTest, SslKeylogFileReceivesLinesOnlyOnOptIn)
{
  t::temp_dir dir("keylog");
  std::string const path = (dir.path() / "keys.log").string();
  scoped_env keylog("SSLKEYLOGFILE", path);
  t::loopback_server srv(t::make_server_ctx(t::default_pki(), server_version(TLS1_3_VERSION)),
                         [](t::server_conn& c) { c.wait_peer_close(); });
  {
    auto const p = make_openssl_provider(trusting());  // default: no key log written
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
    ASSERT_FALSE(c.handshake());
  }
  EXPECT_FALSE(std::filesystem::exists(path));
  {
    config cfg     = trusting();
    cfg.keylog_env = true;
    auto const p   = make_openssl_provider(cfg);
    client c;
    ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
    ASSERT_FALSE(c.handshake());
  }
  std::ifstream f(path);
  std::stringstream ss;
  ss << f.rdbuf();
  EXPECT_NE(ss.str().find("CLIENT_TRAFFIC_SECRET_0 "), std::string::npos);
  EXPECT_NE(ss.str().find("SERVER_HANDSHAKE_TRAFFIC_SECRET "), std::string::npos);
}

TEST(TlsSessionTest, MisuseBeforeHandshakeIsRefused)
{
  t::loopback_server srv(t::make_server_ctx(t::default_pki()),
                         [](t::server_conn& c) { c.wait_peer_close(); });
  auto const p = make_openssl_provider(trusting());
  client c;
  ASSERT_NO_FATAL_FAILURE(c.connect(*p, srv.port()));
  traffic_keys k;
  EXPECT_EQ(c.s->export_keys(direction::receive, k),
            std::make_error_code(std::errc::invalid_argument));
  EXPECT_EQ(c.s->detach_from_socket(), std::make_error_code(std::errc::invalid_argument));
  EXPECT_EQ(c.s->opener(), nullptr);
  EXPECT_EQ(c.s->sealer(), nullptr);
  EXPECT_EQ(c.s->info().version, protocol_version::none);
  ASSERT_FALSE(c.handshake());
  ASSERT_FALSE(c.s->detach_from_socket());
  ASSERT_NE(c.s->sealer(), nullptr);
  EXPECT_GE(c.s->sealer()->record_overhead(), 22U);
}
