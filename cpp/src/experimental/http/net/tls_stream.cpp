/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/net/tls_stream.hpp"

#include <pthread.h>
#include <signal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <new>
#include <string_view>
#include <utility>

#include <kvikio/logger.hpp>

namespace kvikio::experimental::detail::net {

namespace {

/// Block `SIGPIPE` on this thread while OpenSSL may write to the socket during the handshake.
class sigpipe_block {
 public:
  sigpipe_block() noexcept
  {
    sigset_t block;
    sigemptyset(&block);
    sigaddset(&block, SIGPIPE);
    _active = pthread_sigmask(SIG_BLOCK, &block, &_old) == 0 && sigismember(&_old, SIGPIPE) == 0;
  }

  ~sigpipe_block()
  {
    if (!_active) { return; }
    sigset_t pending;
    if (sigpending(&pending) == 0 && sigismember(&pending, SIGPIPE) == 1) {
      sigset_t only;
      sigemptyset(&only);
      sigaddset(&only, SIGPIPE);
      timespec const zero{0, 0};
      (void)sigtimedwait(&only, nullptr, &zero);
    }
    pthread_sigmask(SIG_SETMASK, &_old, nullptr);
  }

  sigpipe_block(sigpipe_block const&)            = delete;
  sigpipe_block& operator=(sigpipe_block const&) = delete;

 private:
  sigset_t _old{};
  bool _active{false};
};

std::atomic<int> g_force_rx_tier{-1};
std::atomic<tls_support::install_fn> g_ktls_install{nullptr};
std::array<std::atomic<std::uint64_t>, 64> g_logged{};

[[nodiscard]] bool first_fallback_for(std::uint64_t key) noexcept
{
  key |= 1ULL;
  for (auto& slot : g_logged) {
    std::uint64_t v = slot.load(std::memory_order_acquire);
    if (v == key) { return false; }
    if (v == 0) {
      if (slot.compare_exchange_strong(v, key, std::memory_order_acq_rel)) { return true; }
      if (v == key) { return false; }
    }
  }
  return false;
}

[[nodiscard]] std::uint64_t fnv1a(std::string_view s,
                                  std::uint64_t h = 0xcbf29ce484222325ULL) noexcept
{
  for (char const c : s) {
    h ^= static_cast<unsigned char>(c);
    h *= 0x100000001b3ULL;
  }
  return h;
}

void log_fallback_once(std::string_view host,
                       std::uint16_t port,
                       tls::session_info const& info,
                       bool ktls_disabled,
                       std::string_view rx) noexcept
{
  if (!first_fallback_for(fnv1a(host) ^ (static_cast<std::uint64_t>(port) << 48))) { return; }
  try {
    if (ktls_disabled) {
      KVIKIO_LOG_INFO(
        "kvikio: http: TLS for %.*s:%u uses user-space record layer (receive: %.*s): kTLS disabled "
        "by policy",
        static_cast<int>(host.size()),
        host.data(),
        static_cast<unsigned>(port),
        static_cast<int>(rx.size()),
        rx.data());
    } else {
      KVIKIO_LOG_WARN(
        "kvikio: http: kTLS not engaged for %.*s:%u (TLS version 0x%04x, suite 0x%04x): using "
        "user-space record layer (receive: %.*s)",
        static_cast<int>(host.size()),
        host.data(),
        static_cast<unsigned>(port),
        static_cast<unsigned>(info.version),
        static_cast<unsigned>(info.cipher_suite),
        static_cast<int>(rx.size()),
        rx.data());
    }
  } catch (...) {
    // Best-effort diagnostic logging must never throw from noexcept paths.
  }
  (void)info;
  (void)ktls_disabled;
  (void)rx;
}

}  // namespace

// ================================================================================================
// tls_stream: lifetime
// ================================================================================================

tls_stream::tls_stream() noexcept = default;

void tls_stream::force_rx_tier_for_testing(int tier) noexcept
{
  g_force_rx_tier.store(tier, std::memory_order_relaxed);
}

int tls_stream::forced_rx_tier() noexcept
{
  return g_force_rx_tier.load(std::memory_order_relaxed);
}

tls_stream* tls_stream::create(int fd,
                               tls::session& session,
                               std::unique_ptr<tls::record_opener> opener,
                               stream_options opts,
                               std::error_code& ec) noexcept
{
  ec.clear();
  tls::record_sealer* const sealer = session.sealer();
  tls::record_opener* const rx     = opener ? opener.get() : session.opener();
  if (fd < 0 || sealer == nullptr || rx == nullptr) {
    ec = make_error_code(errc::invalid_argument);
    return nullptr;
  }
  auto* s = new (std::nothrow) tls_stream;
  if (s == nullptr) {
    ec = std::make_error_code(std::errc::not_enough_memory);
    return nullptr;
  }
  s->_fd         = fd;
  s->_sealer     = sealer;
  s->_opener     = rx;
  s->_tier2      = static_cast<bool>(opener);
  s->_own_opener = std::move(opener);
  s->_waitall    = opts.waitall;
  return s;
}

void tls_stream::destroy(tls_stream* s) noexcept { delete s; }

// ================================================================================================
// Send path
// ================================================================================================

void tls_stream::prep_send(io_uring_sqe* sqe, std::span<iovec const> tx) noexcept
{
  if (_broken || _tx_inflight != 0) {
    io_uring_prep_nop(sqe);
    _tx_err = _broken ? EPROTO : EBUSY;
    return;
  }
  if (_tx_owed == 0) { seal(tx); }
  if (_broken || _tx_owed == 0 || _tx.empty()) {
    io_uring_prep_nop(sqe);
    _tx_err = _broken ? EPROTO : ENOBUFS;
    return;
  }
  auto const q = _tx.readable();
  io_uring_prep_send(sqe, _fd, q.data(), q.size(), send_msg_flags | MSG_WAITALL);
  _tx_inflight = static_cast<std::uint32_t>(q.size());
}

void tls_stream::seal(std::span<iovec const> tx) noexcept
{
  _tx.compact();
  std::span<std::byte> const out = _tx.write_span();
  if (out.size() < _sealer->record_overhead()) {
    _broken = true;
    return;
  }
  tls::seal_result const r = _sealer->seal(tx, 0, out, tx_batch_records);
  if (r.error) {
    _broken = true;
    return;
  }
  _tx.produce(r.ciphertext);
  _tx_enq += r.ciphertext;
  _tx_owed += static_cast<std::uint32_t>(r.plaintext);
  _tx_mark = _tx_enq;
}

void tls_stream::seal_control() noexcept
{
  _tx.compact();
  tls::seal_result const r = _sealer->seal({}, 0, _tx.write_span(), tx_batch_records);
  if (r.error) {
    if (r.error == std::errc::operation_would_block) { return; }
    _broken = true;
    return;
  }
  _tx.produce(r.ciphertext);
  _tx_enq += r.ciphertext;
}

void tls_stream::tx_sent(std::size_t n) noexcept
{
  _tx.consume(n);
  _tx_sent_total += n;
  _ctr.send_bytes += n;
}

int tls_stream::on_send(int res) noexcept
{
  if (_tx_err != 0) {
    int const e = _tx_err;
    _tx_err     = 0;
    return -e;
  }
  std::uint32_t const n = _tx_inflight;
  _tx_inflight          = 0;
  ++_ctr.sends;
  if (res < 0) {
    if (res == -EAGAIN || res == -EWOULDBLOCK || res == -EINTR) { return -EAGAIN; }
    _broken = true;
    return res;
  }
  std::size_t const sent = std::min<std::size_t>(static_cast<std::size_t>(res), n);
  if (sent == 0) {
    _broken = true;
    return -EPIPE;
  }
  tx_sent(sent);
  if (sent < n) { ++_ctr.short_sends; }
  if (_tx_sent_total >= _tx_mark) {
    auto const r = static_cast<int>(_tx_owed);
    _tx_owed     = 0;
    if (r == 0) { return -EPROTO; }
    _ctr.plaintext_tx += static_cast<std::uint64_t>(r);
    return r;
  }
  return -EAGAIN;
}

// ================================================================================================
// Receive path
// ================================================================================================

tls::ciphertext_view tls_stream::buffered() const noexcept
{
  auto const v = _rx.segments();
  return tls::ciphertext_view{v.a, v.b};
}

bool tls_stream::progress_possible() const noexcept
{
  return _opener->progress_possible(buffered());
}

void tls_stream::prep_recv_header(io_uring_sqe* sqe, std::span<char> hb, bool poll_first) noexcept
{
  (void)hb;
  prep_rx(sqe, true, poll_first);
}

void tls_stream::prep_recv(io_uring_sqe* sqe, std::span<iovec const> rx) noexcept
{
  std::uint64_t w = 0;
  for (auto const& v : rx) {
    w += v.iov_len;
  }
  _rx_window = w;
  prep_rx(sqe, false, false);
  _rx_window = 0;
}

void tls_stream::prep_rx(io_uring_sqe* sqe, bool header, bool poll_first) noexcept
{
  _header_phase = header;
  if (_flush_pending && !_broken) {
    if (_tx_inflight != 0) {
      io_uring_prep_nop(sqe);
      _rx_op = rx_op::nop;
      ++_ctr.flush_waits;
      return;
    }
    if (_tx.empty()) { seal_control(); }
    if (!_broken && !_tx.empty()) {
      auto const q = _tx.readable();
      io_uring_prep_send(sqe, _fd, q.data(), q.size(), send_msg_flags | MSG_WAITALL);
      _tx_inflight = static_cast<std::uint32_t>(q.size());
      _rx_op       = rx_op::flush;
      ++_ctr.flushes;
      return;
    }
    _flush_pending = false;
  }
  if (_broken || _rx_err != 0 || _peer_eof || _closed || progress_possible()) {
    io_uring_prep_nop(sqe);
    _rx_op = rx_op::nop;
    return;
  }
  prep_ring_recv(sqe);
  if (poll_first && _rx_op == rx_op::recv) {
#ifdef IORING_RECVSEND_POLL_FIRST
    sqe->ioprio |= IORING_RECVSEND_POLL_FIRST;
#endif
  }
}

void tls_stream::prep_ring_recv(io_uring_sqe* sqe) noexcept
{
  if (!_tier2) {
    if (_rx.compact() != 0) { ++_ctr.compactions; }
    auto const w = _rx.write_span();
    if (w.empty()) {
      // Ciphertext ring full without progress possible: fail explicitly rather than issuing a
      // zero-length recv that would masquerade as EOF.
      _broken = true;
      _rx_err = EPROTO;
      io_uring_prep_nop(sqe);
      _rx_op = rx_op::nop;
      return;
    }
    io_uring_prep_recv(sqe, _fd, w.data(), w.size(), 0);
    _rx_op = rx_op::recv;
    return;
  }
  iovec iov_tmp[2];
  std::size_t n = _rx.recv_iov(iov_tmp);
  if (n == 0) {
    _broken = true;
    _rx_err = EPROTO;
    io_uring_prep_nop(sqe);
    _rx_op = rx_op::nop;
    return;
  }
  for (std::size_t i = 0; i < n; ++i) {
    _rx_iov[i] = iov_tmp[i];
  }
  int flags                = 0;
  std::uint64_t const have = _rx.size() + _opener->pending();
  std::uint64_t const owed = _rx_window > have ? _rx_window - have : 0;
  if (_waitall && owed >= waitall_min) {
    std::uint64_t left = owed;
    for (std::size_t i = 0; i < n; ++i) {
      if (left <= _rx_iov[i].iov_len) {
        _rx_iov[i].iov_len = static_cast<std::size_t>(left);
        n                  = i + 1;
        break;
      }
      left -= _rx_iov[i].iov_len;
    }
    flags = MSG_WAITALL;
    ++_ctr.waitall_recvs;
  }
  if (n == 1) {
    io_uring_prep_recv(sqe, _fd, _rx_iov[0].iov_base, _rx_iov[0].iov_len, flags);
  } else {
    _rx_msg            = msghdr{};
    _rx_msg.msg_iov    = _rx_iov.data();
    _rx_msg.msg_iovlen = n;
    io_uring_prep_recvmsg(sqe, _fd, &_rx_msg, static_cast<unsigned>(flags));
  }
  _rx_op = rx_op::recv;
}

rx_result tls_stream::on_recv(int res, unsigned flags, std::span<iovec const> rx) noexcept
{
  (void)flags;
  rx_op const op = _rx_op;
  _rx_op         = rx_op::none;
  switch (op) {
    case rx_op::recv:
      ++_ctr.recvs;
      if (res > 0) {
        _rx.produce(static_cast<std::size_t>(res));
        _ctr.recv_bytes += static_cast<std::uint64_t>(res);
      } else if (res == 0) {
        _peer_eof = true;
      } else if (res == -EAGAIN || res == -EWOULDBLOCK || res == -EINTR) {
        ++_ctr.again;
        return {0, rx_kind::again, 0};
      } else {
        return {0, rx_kind::error, -res};
      }
      break;
    case rx_op::nop:
      ++_ctr.nops;
      if (res < 0) { return {0, rx_kind::error, -res}; }
      break;
    case rx_op::flush: {
      std::uint32_t const n = _tx_inflight;
      _tx_inflight          = 0;
      ++_ctr.sends;
      if (res == -EAGAIN || res == -EWOULDBLOCK || res == -EINTR) {
        ++_ctr.again;
        return {0, rx_kind::again, 0};
      }
      if (res < 0) {
        _broken = true;
        return {0, rx_kind::error, -res};
      }
      std::size_t const sent = std::min<std::size_t>(static_cast<std::size_t>(res), n);
      if (sent == 0) {
        _broken = true;
        return {0, rx_kind::error, EPIPE};
      }
      tx_sent(sent);
      if (sent < n) { ++_ctr.short_sends; }
      _flush_pending = !_tx.empty();
      break;
    }
    case rx_op::none: return {0, rx_kind::error, EPROTO};
  }
  if (_rx_err != 0) { return {0, rx_kind::error, _rx_err}; }
  if (_broken) { return {0, rx_kind::error, EPROTO}; }
  if (_flush_pending) {
    ++_ctr.again;
    return {0, rx_kind::again, 0};
  }
  return decrypt(rx);
}

bool tls_stream::request_key_update_reply() noexcept
{
  ++_ctr.key_updates;
  if (_sealer->request_key_update_reply()) {
    _broken = true;
    _rx_err = EPROTO;
    return false;
  }
  ++_ctr.key_update_requests;
  return true;
}

rx_result tls_stream::decrypt(std::span<iovec const> rx) noexcept
{
  std::size_t total  = 0;
  bool starved       = false;
  std::size_t window = 0;
  for (auto const& v : rx) {
    window += v.iov_len;
  }
  KVIKIO_NET_ASSERT(window != 0);
  if (window == 0) [[unlikely]] {
    _broken = true;
    _rx_err = EPROTO;
    return {0, rx_kind::error, EPROTO};
  }
  for (;;) {
    tls::open_result const st = _opener->open(buffered(), rx, total, _header_phase);
    _rx.consume(st.consumed);
    total += st.plaintext;
    if (st.stop == tls::open_stop::key_update) {
      if (!request_key_update_reply()) { break; }
      if (st.consumed != 0 || st.plaintext != 0) { continue; }
      _flush_pending = true;
      break;
    }
    if (st.stop == tls::open_stop::closed) {
      _closed = true;
    } else if (st.stop == tls::open_stop::failed) {
      _broken = true;
      _rx_err = EBADMSG;
    }
    starved = st.stop == tls::open_stop::starved;
    break;
  }
  if (_broken) { return {0, rx_kind::error, _rx_err != 0 ? _rx_err : EPROTO}; }
  if (total != 0) {
    _ctr.plaintext_rx += total;
    return {total, rx_kind::data, 0};
  }
  if (_closed) { return {0, rx_kind::eof, 0}; }
  if (_peer_eof && starved) {
    if (!_rx.empty()) {
      _broken = true;
      _rx_err = EBADMSG;
      return {0, rx_kind::error, EBADMSG};
    }
    return {0, rx_kind::eof, 0};
  }
  ++_ctr.again;
  return {0, rx_kind::again, 0};
}

bool tls_stream::consume_control_records() noexcept
{
  for (;;) {
    tls::open_result const st = _opener->open(buffered(), {}, 0, false);
    _rx.consume(st.consumed);
    if (st.stop == tls::open_stop::key_update) {
      if (!request_key_update_reply() || (st.consumed == 0 && st.plaintext == 0)) { return false; }
      continue;
    }
    if (st.stop == tls::open_stop::starved) { return _opener->pending() == 0; }
    if (st.stop == tls::open_stop::closed) {
      _closed = true;
    } else if (st.stop == tls::open_stop::failed) {
      _broken = true;
      _rx_err = EBADMSG;
    }
    return false;
  }
}

// ================================================================================================
// Check-in & idle connection
// ================================================================================================

bool tls_stream::clean_for_reuse() const noexcept
{
  if (_broken || _closed || _peer_eof || _flush_pending || _rx_err != 0 || !_rx.empty() ||
      !_tx.empty()) {
    return false;
  }
  return _opener->pending() == 0;
}

bool tls_stream::drain_for_reuse() noexcept
{
  if (_broken || _closed || _peer_eof || _flush_pending || _rx_err != 0 || !_tx.empty()) {
    return false;
  }
  if (_opener->pending() != 0) { return false; }
  if (!consume_control_records()) { return false; }
  return _rx.empty() && _tx.empty();
}

bool tls_stream::drain_idle_socket() noexcept
{
  _header_phase = false;
  if (_broken || _closed || _peer_eof || _rx_err != 0 || _flush_pending || !_tx.empty()) {
    return false;
  }
  if (_rx.size() == ring_bytes) { return false; }

  ssize_t r = 0;
  if (!_tier2) {
    // Tier 1 keeps `_rx` strictly in linear mode (never wrapping).
    if (_rx.compact() != 0) { ++_ctr.compactions; }
    auto const w = _rx.write_span();
    if (w.empty()) { return false; }
    r = ::recv(_fd, w.data(), w.size(), MSG_DONTWAIT);
  } else {
    iovec iov_tmp[2];
    std::size_t const n = _rx.recv_iov(iov_tmp);
    if (n == 0) { return false; }
    for (std::size_t i = 0; i < n; ++i) {
      _rx_iov[i] = iov_tmp[i];
    }
    msghdr msg{};
    msg.msg_iov    = _rx_iov.data();
    msg.msg_iovlen = n;
    r              = ::recvmsg(_fd, &msg, MSG_DONTWAIT);
  }
  if (r < 0) { return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR; }
  if (r == 0) {
    _peer_eof = true;
    return false;
  }
  ++_ctr.idle_drains;
  ++_ctr.recvs;
  _rx.produce(static_cast<std::size_t>(r));
  _ctr.recv_bytes += static_cast<std::uint64_t>(r);
  return consume_control_records();
}

// ================================================================================================
// tls_support
// ================================================================================================

void tls_support::set_ktls_install_for_testing(install_fn fn) noexcept
{
  g_ktls_install.store(fn, std::memory_order_relaxed);
}

tls::handshake_status tls_support::handshake(tls::session& s, std::error_code& ec) noexcept
{
  sigpipe_block const no_sigpipe;
  return s.handshake(ec);
}

std::error_code tls_support::handshake_error(std::error_code ec) noexcept
{
  if (!ec) { return make_error_code(errc::tls_handshake_failed); }
  if (ec.category() == tls::error_category()) {
    switch (static_cast<tls::errc>(ec.value())) {
      case tls::errc::verify_failed: return make_error_code(errc::tls_verify_failed);
      case tls::errc::ktls_unavailable: return make_error_code(errc::ktls_unavailable);
      case tls::errc::protocol_error: return make_error_code(errc::tls_protocol_error);
      default: return make_error_code(errc::tls_handshake_failed);
    }
  }
  if (ec.category() == std::system_category() || ec.category() == std::generic_category()) {
    return ec;
  }
  return make_error_code(errc::tls_handshake_failed);
}

tls_support::setup_result tls_support::finish(int fd,
                                              tls::session& s,
                                              tls::provider const& p,
                                              stream_options const& opts,
                                              std::string_view host,
                                              std::uint16_t port) noexcept
{
  setup_result r{};
  r.info                = s.info();
  tls::config const& cf = p.policy();
  bool const clean      = r.info.buffered_bytes == 0;
  tls::traffic_keys rx;
  tls::traffic_keys tx;
  bool have_rx = false;

  if (cf.ktls != tls::ktls_mode::disable) {
    bool have_tx = false;
    if (clean) {
      have_rx = !s.export_keys(tls::direction::receive, rx);
      have_tx = have_rx && !s.export_keys(tls::direction::send, tx);
    }
    if (have_rx && have_tx) {
      bool const tls13         = r.info.version == tls::protocol_version::tls1_3;
      install_fn const install = g_ktls_install.load(std::memory_order_relaxed);
      tls::ktls::install_result const ir =
        install != nullptr ? install(fd, rx, tx, cf.expect_no_pad && tls13)
                           : tls::ktls::install(fd, rx, tx, cf.expect_no_pad && tls13);
      r.ktls_rx = ir.rx;
      r.ktls_tx = ir.tx;
      r.no_pad  = ir.no_pad;
      if (ir.rx && ir.tx) {
        if (tls13) {
          r.rekey = tls::ktls::make_rekey_state(rx, tx, p.kdf()).release();
          if (r.rekey == nullptr) {
            r.ec = std::make_error_code(std::errc::not_enough_memory);
            return r;
          }
        }
        r.path = tls_path::ktls;
        return r;
      }
      if (ir.rx || ir.tx) {
        r.ec = make_error_code(errc::ktls_unavailable);
        return r;
      }
    }
    if (cf.ktls == tls::ktls_mode::require) {
      r.ec = make_error_code(errc::ktls_unavailable);
      return r;
    }
  }

  r.user_space     = true;
  int const forced = tls_stream::forced_rx_tier();
  bool const want2 = forced >= 0 ? forced == 1 : opts.rx_record_layer;
  std::unique_ptr<tls::record_opener> opener;
  std::string_view rx_name = "library record layer (tier 1)";
  if (want2 && clean) {
    if (!have_rx) { have_rx = !s.export_keys(tls::direction::receive, rx); }
    if (have_rx && rx.cipher != tls::aead_cipher::other) {
      std::error_code oe;
      opener = tls::make_record_opener(std::move(rx), p, oe);
    }
    rx_name = opener ? std::string_view{"built-in record layer (tier 2)"}
                     : std::string_view{"library record layer (tier 1; suite not served)"};
  }
  rx.wipe();
  tx.wipe();
  if (s.detach_from_socket()) {
    r.ec = make_error_code(errc::tls_handshake_failed);
    return r;
  }
  std::error_code ec;
  r.stream = tls_stream::create(fd, s, std::move(opener), opts, ec);
  if (r.stream == nullptr) {
    r.ec = ec;
    return r;
  }
  r.path         = tls_path::user_space;
  r.fallback     = cf.ktls != tls::ktls_mode::disable;
  r.record_layer = r.stream->record_layer();
  log_fallback_once(host, port, r.info, cf.ktls == tls::ktls_mode::disable, rx_name);
  return r;
}

void tls_support::release_rekey(tls::ktls::rekey_state* state) noexcept
{
  if (state != nullptr) { tls::ktls::rekey_state_deleter{}(state); }
}

}  // namespace kvikio::experimental::detail::net
