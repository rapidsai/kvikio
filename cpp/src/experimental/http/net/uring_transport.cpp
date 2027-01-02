/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/net/uring_transport.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstring>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "experimental/http/codec/request_head.hpp"
#include "experimental/http/net/tls_stream.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/http/uri_parser.hpp"

namespace kvikio::experimental::detail::net {

namespace {

using clock_type = std::chrono::steady_clock;

// 64-bit user_data layout:
//   bits 63..62: tag kind (0 = primary, 1 = cancel, 2 = watch, 3 = revoked NOP)
//   bits 61..32: 30-bit per-slot generation
//   bits 31..0 : slot index
constexpr std::uint64_t tag_kind_shift = 62;
constexpr std::uint64_t tag_gen_shift  = 32;
constexpr std::uint64_t tag_gen_mask   = 0x3FFFFFFFULL;
constexpr std::uint64_t tag_slot_mask  = 0xFFFFFFFFULL;

constexpr std::uint64_t kind_primary = 0ULL;
constexpr std::uint64_t kind_cancel  = 1ULL;
constexpr std::uint64_t kind_watch   = 2ULL;
constexpr std::uint64_t kind_nop     = 3ULL;

[[nodiscard]] constexpr std::uint64_t make_slot_tag(std::uint64_t kind,
                                                    std::size_t slot,
                                                    std::uint32_t gen) noexcept
{
  return (kind << tag_kind_shift) |
         ((static_cast<std::uint64_t>(gen) & tag_gen_mask) << tag_gen_shift) |
         (static_cast<std::uint64_t>(slot) & tag_slot_mask);
}

[[nodiscard]] constexpr std::uint64_t tag_kind(std::uint64_t id) noexcept
{
  return id >> tag_kind_shift;
}

[[nodiscard]] constexpr std::uint32_t tag_gen(std::uint64_t id) noexcept
{
  return static_cast<std::uint32_t>((id >> tag_gen_shift) & tag_gen_mask);
}

[[nodiscard]] constexpr std::size_t tag_slot(std::uint64_t id) noexcept
{
  return static_cast<std::size_t>(id & tag_slot_mask);
}

constexpr std::uint64_t tag_watch = kind_watch << tag_kind_shift;
constexpr std::uint64_t tag_nop   = kind_nop << tag_kind_shift;

constexpr std::size_t head_bytes       = 8 * KiB;
constexpr std::size_t drain_bytes      = 16 * KiB;
constexpr std::size_t max_send_iovecs  = 64;
constexpr std::size_t max_drained_body = 64 * KiB;
constexpr unsigned max_control_run     = 64;

std::atomic<mtu_probe_fn> g_mtu_probe{nullptr};

[[nodiscard]] std::uint64_t mono_ns() noexcept
{
  timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

[[nodiscard]] std::error_code sys_error(int err) noexcept { return {err, std::system_category()}; }

[[nodiscard]] bool is_host_field(std::string_view name) noexcept
{
  if (name.size() != 4) { return false; }
  auto lower = [](char ch) noexcept {
    return ch >= 'A' && ch <= 'Z' ? static_cast<char>(ch - 'A' + 'a') : ch;
  };
  return lower(name[0]) == 'h' && lower(name[1]) == 'o' && lower(name[2]) == 's' &&
         lower(name[3]) == 't';
}

[[nodiscard]] std::string_view trim_ows(std::string_view s) noexcept
{
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) {
    s.remove_prefix(1);
  }
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) {
    s.remove_suffix(1);
  }
  return s;
}

}  // namespace

// ================================================================================================
// URL parsing & MTU probing
// ================================================================================================

std::string url_parts::origin() const
{
  bool const bracket = is_ipv6 || host.find(':') != std::string::npos;
  std::string out(tls ? "https://" : "http://");
  if (bracket) { out.push_back('['); }
  out.append(host);
  if (bracket) { out.push_back(']'); }
  out.push_back(':');
  out.append(std::to_string(port));
  return out;
}

url_parts parse_url(std::string_view url)
{
  auto parsed = http::parse_http_url(url);
  url_parts out{};
  out.tls       = parsed.tls;
  out.is_ipv6   = parsed.is_ipv6;
  out.host      = std::move(parsed.host);
  out.port      = parsed.port;
  out.authority = std::move(parsed.authority);
  out.target    = parsed.target();
  return out;
}

void set_mtu_probe_for_testing(mtu_probe_fn fn) noexcept
{
  g_mtu_probe.store(fn, std::memory_order_relaxed);
}

mtu_sample mtu_probe(int fd) noexcept
{
  mtu_sample s{};
  int mss       = 0;
  socklen_t len = sizeof(mss);
  if (::getsockopt(fd, IPPROTO_TCP, TCP_MAXSEG, &mss, &len) != 0 || mss <= 0) { return s; }
  s.ok  = true;
  s.mss = mss;

  tcp_info ti{};
  socklen_t tlen = sizeof(ti);
  if (::getsockopt(fd, IPPROTO_TCP, TCP_INFO, &ti, &tlen) == 0 && tlen >= sizeof(ti.tcpi_options)) {
    s.timestamps = (ti.tcpi_options & TCPI_OPT_TIMESTAMPS) != 0;
  }
  sockaddr_storage ss{};
  socklen_t slen = sizeof(ss);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
    s.ipv6 = ss.ss_family == AF_INET6;
  }
  return s;
}

// ================================================================================================
// Per-slot connection state
// ================================================================================================

enum class uring_transport::op : std::uint8_t {
  none,
  connect,
  handshake,
  send,
  recv,
  drain,
  writable,
};

struct uring_transport::connection {
  enum class conn_kind : std::uint8_t { none, plain, ktls, user };
  enum class phase : std::uint8_t { idle, dns, connecting, handshaking, sending, head, body };
  enum class body_mode : std::uint8_t { none, sink, buffer, discard, error_body };

  int fd{-1};
  conn_kind kind{conn_kind::none};
  bool established{false};
  std::string origin;
  clock_type::time_point idle_since{};
  std::uint64_t bytes_carried{0};
  std::unique_ptr<tls::session> session;
  tls_stream* stream{nullptr};
  tls::ktls::rekey_state* rekey{nullptr};
  ktls_reply reply{};

  // Current exchange / SQE 3-state tracking
  std::uint32_t gen{0};
  bool has_request{false};
  exchange x;
  url_parts remote;
  phase ph{phase::idle};
  op cur{op::none};
  sqe_state primary_state{sqe_state::none};
  sqe_state cancel_state{sqe_state::none};
  bool canceling{false};
  bool abort_requested{false};
  bool completed_before_cancel{false};
  std::error_code cancel_ec{};
  std::error_code primary_error{};

  // Connect / DNS state
  bool literal{false};
  std::uint32_t dns_handle{dns_resolver::invalid};
  sockaddr_storage addr{};
  socklen_t addr_len{0};
  std::size_t connect_tries{0};
  unsigned mtu_rejects{0};

  // Timeouts & stall detection
  std::optional<clock_type::time_point> connect_deadline;
  std::optional<clock_type::time_point> exchange_deadline;
  bool stall_on{false};
  clock_type::time_point stall_start{};
  std::uint64_t stall_base{0};
  std::uint64_t progress{0};

  // Send state
  std::vector<char> head;
  std::vector<iovec> tx;
  std::size_t tx_idx{0};
  msghdr txmsg{};
  bool body_held{false};

  // Receive / parse state
  http::response_parser parser;
  http::response_meta meta{};
  bool head_done{false};
  std::vector<char> scratch;
  std::size_t sbeg{0};
  std::size_t slen{0};
  std::vector<iovec> rx_iov;
  bool direct{false};
  msghdr rxmsg{};
  ktls_cmsg_buffer cmsg{};
  std::vector<std::byte> drain_buf;
  http::iovec_sink sink;
  http::chunked_decoder chunked;
  body_mode bmode{body_mode::none};
  bool body_done{false};
  bool no_reuse{false};
  bool reused{false};
  unsigned control_run{0};
  exchange_result res;

  http::parse_status parse_response_head(std::error_code& ec) noexcept
  {
    std::size_t consumed = 0;
    std::span<char const> input{scratch.data() + sbeg, slen - sbeg};
    auto const status = (x.capture_full_etag || !x.expected_etag.empty())
                          ? parser.parse_header(
                              input,
                              consumed,
                              meta,
                              ec,
                              [](std::string_view, std::string_view) noexcept {},
                              [&](std::string_view v) {
                                // Matching data reads compare in place. Only control or error
                                // results need a copy.
                                if (x.capture_full_etag ||
                                    (v.size() > meta.etag.capacity() && v != x.expected_etag)) {
                                  res.full_etag.assign(v);
                                }
                              })
                          : parser.parse_header(input, consumed, meta, ec);
    sbeg += consumed;
    if (status == http::parse_status::error) {
      no_reuse = true;
      res.full_etag.clear();
    }
    return status;
  }

  /// True when a complete accepted response head already proves the exchange fails upper-layer
  /// version/range validation, so the body must not be read or written into caller buffers.
  [[nodiscard]] bool head_rejects_body(bool accept) const noexcept
  {
    auto const status = meta.status;
    if (status == 412U && x.expected_total_size) { return true; }
    if (!accept) { return false; }
    if (status == 206U && x.suffix_bytes && !meta.range) { return true; }
    if (x.expected_total_size.has_value() && x.range.has_value()) {
      auto const [want_first, want_last] = *x.range;
      auto const want_len                = want_last - want_first + 1U;
      auto const want_total              = *x.expected_total_size;
      if (status == 206U) {
        if (!meta.range.has_value() || meta.range->unsatisfied ||
            meta.range->complete == http::unknown_length || meta.range->complete != want_total ||
            meta.range->first != want_first || meta.range->last != want_last) {
          return true;
        }
        if (!meta.content_length.has_value() || *meta.content_length != want_len) { return true; }
      } else if (status == 200U) {
        bool const full_object = (want_first == 0U && want_last + 1U == want_total);
        if (!full_object || !meta.content_length.has_value() ||
            *meta.content_length != want_total) {
          return true;
        }
      } else {
        return true;
      }
    }
    if (!x.expected_etag.empty() && meta.etag_match != http::etag_match_state::matched) {
      return true;
    }
    return false;
  }

  [[nodiscard]] bool unsupported_framing(bool accept) const noexcept
  {
    // A server may ignore Range. Even a 200 rejected by accept_status must be framed
    // correctly before a suffix probe may fall back to HEAD.
    return (accept && meta.body == http::framing::until_eof) ||
           (x.require_length && (accept || meta.status / 100 == 2) &&
            meta.body != http::framing::length);
  }

  // Once the header is built, body_length tracks bytes still owed by the body producer.
  [[nodiscard]] bool account_body(std::span<iovec const> batch) noexcept
  {
    for (auto const& part : batch) {
      if (part.iov_len > x.body_length) { return false; }
      x.body_length -= part.iov_len;
    }
    return true;
  }
};

// ================================================================================================
// Construction / teardown
// ================================================================================================

uring_transport::uring_transport(transport_options opts, transport_services services)
  : _opts(std::move(opts)), _services(std::move(services))
{
  if (_opts.max_connections == 0) {
    throw std::invalid_argument("uring_transport: max_connections must be > 0");
  }
  if (_opts.receive_buffer_bytes == 0) {
    throw std::invalid_argument("uring_transport: receive_buffer_bytes must be > 0");
  }
  if (_opts.max_recv_iovecs == 0) {
    throw std::invalid_argument("uring_transport: max_recv_iovecs must be > 0");
  }
  constexpr std::size_t max_queue_depth = std::numeric_limits<unsigned>::max();
  if (_opts.max_connections > (max_queue_depth - 4) / 2 ||
      _opts.max_connections > static_cast<std::size_t>(tag_slot_mask) ||
      _opts.queue_depth > max_queue_depth) {
    throw std::invalid_argument("uring_transport: max_connections or queue_depth overflows");
  }
  _opts.queue_depth = std::max(_opts.queue_depth, 2 * _opts.max_connections + 4);
  _slots.reserve(_opts.max_connections);
  for (std::size_t i = 0; i < _opts.max_connections; ++i) {
    _slots.push_back(std::make_unique<connection>());
  }
  _completed.reserve(_opts.max_connections);
  _returned.reserve(_opts.max_connections);

  io_uring_params params{};
  if (_opts.sqpoll) {
    params.flags |= IORING_SETUP_SQPOLL;
    params.sq_thread_idle = 10;
  }
  if (_opts.single_issuer || _opts.defer_taskrun) {
#ifdef IORING_SETUP_SINGLE_ISSUER
    params.flags |= IORING_SETUP_SINGLE_ISSUER;
#else
    throw std::system_error(
      ENOTSUP, std::system_category(), "uring_transport: IORING_SETUP_SINGLE_ISSUER unsupported");
#endif
  }
  if (_opts.single_issuer && !_opts.sqpoll && !_opts.defer_taskrun) {
#ifdef IORING_SETUP_COOP_TASKRUN
    params.flags |= IORING_SETUP_COOP_TASKRUN;
#endif
  }
  if (_opts.defer_taskrun) {
#if defined(IORING_SETUP_DEFER_TASKRUN) && defined(IORING_SETUP_TASKRUN_FLAG)
    params.flags |= IORING_SETUP_DEFER_TASKRUN | IORING_SETUP_TASKRUN_FLAG;
#else
    throw std::system_error(
      ENOTSUP, std::system_category(), "uring_transport: IORING_SETUP_DEFER_TASKRUN unsupported");
#endif
  }

  int const rc =
    io_uring_queue_init_params(static_cast<unsigned>(_opts.queue_depth), &_ring, &params);
  if (rc < 0) {
    throw std::system_error(
      -rc, std::system_category(), "uring_transport: io_uring_queue_init_params failed");
  }
  _ring_live = true;
  _sqpoll    = (_ring.flags & IORING_SETUP_SQPOLL) != 0;

  try {
    _staged.reserve(_ring.sq.ring_entries);
    if (_opts.register_ring_fd) { (void)io_uring_register_ring_fd(&_ring); }
    if (_opts.iowq_max_bound != 0 || _opts.iowq_max_unbound != 0) {
      unsigned values[2] = {_opts.iowq_max_bound, _opts.iowq_max_unbound};
      (void)io_uring_register_iowq_max_workers(&_ring, values);
    }
    (void)http::register_iowq_affinity(&_ring, _opts.iowq_cpus);

    // Non-blocking io_uring_enter probe: catches seccomp EPERM/ENOSYS at construction.
    int probe_rc = 0;
    do {
      probe_rc = io_uring_get_events(&_ring);
    } while (probe_rc == -EINTR);
    if (probe_rc < 0) {
      throw std::system_error(
        -probe_rc, std::system_category(), "uring_transport: io_uring_get_events probe failed");
    }

    // In URING wait mode, arm and probe watch_fd multishot poll right on the real ring.
    if (_opts.watch_fd >= 0) { watch_fd(_opts.watch_fd); }
  } catch (...) {
    io_uring_queue_exit(&_ring);
    _ring_live = false;
    throw;
  }
}

uring_transport::~uring_transport() { shutdown(); }

bool uring_transport::any_slot_in_kernel() const noexcept
{
  return std::any_of(_slots.begin(), _slots.end(), [](auto const& c) {
    return c->primary_state == sqe_state::in_kernel || c->cancel_state == sqe_state::in_kernel;
  });
}

void uring_transport::shutdown() noexcept
{
  if (!_ring_live) { return; }
  _stopping = true;

  // Revoke any unsubmitted staged watch SQE.
  if (_watch_state == sqe_state::staged) { revoke_staged(staged_entry::kind::watch, 0); }

  // Revoke staged slot SQEs immediately (no ghost waits); cancel in-kernel primary SQEs.
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    auto& c = *_slots[i];
    if (c.primary_state == sqe_state::staged) { revoke_staged(staged_entry::kind::primary, i); }
    if (c.cancel_state == sqe_state::staged) { revoke_staged(staged_entry::kind::cancel, i); }
    if (c.primary_state == sqe_state::in_kernel) {
      c.abort_requested = true;
      c.canceling       = true;
      if (!_ring_faulted && c.cancel_state == sqe_state::none) {
        auto* entry =
          acquire_sqe(staged_entry::kind::cancel, i, make_slot_tag(kind_cancel, i, c.gen));
        if (entry != nullptr) {
          io_uring_prep_cancel64(entry, make_slot_tag(kind_primary, i, c.gen), 0);
        } else if (c.fd >= 0) {
          ::shutdown(c.fd, SHUT_RDWR);
        }
      } else if (_ring_faulted && c.fd >= 0) {
        ::shutdown(c.fd, SHUT_RDWR);
      }
    }
  }

  // Only flush cancel SQEs if the ring is healthy; fault drain NEVER submits again.
  if (!_ring_faulted && staged_count() > 0) { flush(); }

  bool const cancel_flush_incomplete = staged_count() > 0;
  if (cancel_flush_incomplete) {
    revoke_all_staged();
    nudge_in_kernel();
  } else if (_ring_faulted && any_slot_in_kernel()) {
    // Best-effort nudge for faulted rings or if cancel submission failed.
    nudge_in_kernel();
  }

  std::chrono::microseconds backoff{500};
  while (any_slot_in_kernel()) {
    bool reaped       = false;
    io_uring_cqe* cqe = nullptr;
    while (io_uring_peek_cqe(&_ring, &cqe) == 0 && cqe != nullptr) {
      auto const id    = io_uring_cqe_get_data64(cqe);
      auto const flags = cqe->flags;
      io_uring_cqe_seen(&_ring, cqe);
      reaped       = true;
      auto const k = tag_kind(id);
      if (k == kind_nop) { continue; }
      if (k == kind_watch) {
        if ((flags & IORING_CQE_F_MORE) == 0) { _watch_state = sqe_state::none; }
        continue;
      }
      auto const idx = tag_slot(id);
      if (idx >= _slots.size()) { continue; }
      auto& c = *_slots[idx];
      if (tag_gen(id) != (c.gen & tag_gen_mask)) { continue; }
      if (k == kind_cancel) {
        c.cancel_state = sqe_state::none;
      } else if (k == kind_primary) {
        c.primary_state = sqe_state::none;
      }
    }
    if (!any_slot_in_kernel()) { break; }
    if (reaped) {
      backoff = std::chrono::microseconds{500};
      continue;
    }

    // Wait for remaining in-kernel CQEs without submitting any SQEs (zero-submit drain).
    if ((_ring.features & IORING_FEAT_EXT_ARG) != 0) {
      __kernel_timespec ts{};
      ts.tv_sec    = static_cast<long long>(backoff.count() / 1'000'000);
      ts.tv_nsec   = static_cast<long long>((backoff.count() % 1'000'000) * 1'000);
      int const rc = io_uring_wait_cqe_timeout(&_ring, &cqe, &ts);
      if (rc == 0 && cqe != nullptr) { continue; }
      if (rc == -ETIME || rc == -EINTR || rc == -EAGAIN) {
        nudge_in_kernel();
        backoff = std::min(backoff * 2, std::chrono::microseconds{50'000});
        continue;
      }
    } else if (!_ring_faulted && !cancel_flush_incomplete) {
      if (io_uring_wait_cqe(&_ring, &cqe) == 0 && cqe != nullptr) { continue; }
    } else {
      (void)io_uring_get_events(&_ring);
    }
    nudge_in_kernel();
    std::this_thread::sleep_for(backoff);
    backoff = std::min(backoff * 2, std::chrono::microseconds{50'000});
  }

  io_uring_queue_exit(&_ring);
  _ring_live = false;
  _staged.clear();
  _staged_head = 0;
  _watch_state = sqe_state::none;
  _watch_fd    = -1;
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    close(i);
    auto& c                   = *_slots[i];
    c.has_request             = false;
    c.primary_state           = sqe_state::none;
    c.cancel_state            = sqe_state::none;
    c.canceling               = false;
    c.abort_requested         = false;
    c.completed_before_cancel = false;
    c.cancel_ec.clear();
    c.primary_error.clear();
    c.connect_deadline.reset();
    c.exchange_deadline.reset();
    c.stall_on = false;
    c.ph       = connection::phase::idle;
    c.cur      = op::none;
    c.x        = exchange{};
    c.res      = exchange_result{};
    c.meta     = http::response_meta{};
    c.tx.clear();
    c.rx_iov.clear();
    c.sink = http::iovec_sink{};
  }
}

// ================================================================================================
// SQE 3-state staging, promotion, revocation, and fault isolation
// ================================================================================================

io_uring_sqe* uring_transport::acquire_sqe(staged_entry::kind k,
                                           std::size_t slot,
                                           std::uint64_t id) noexcept
{
  if (_ring_faulted || !_ring_live) { return nullptr; }
  io_uring_sqe* entry = io_uring_get_sqe(&_ring);
  if (entry == nullptr) {
    flush();
    if (_ring_faulted) { return nullptr; }
    entry = io_uring_get_sqe(&_ring);
  }
  if (entry == nullptr) {
    enter_ring_fault(make_error_code(errc::ring_error));
    return nullptr;
  }
  io_uring_sqe_set_data64(entry, id);
  if (_staged_head > 0 && _staged.size() == _staged.capacity()) {
    _staged.erase(_staged.begin(), _staged.begin() + static_cast<std::ptrdiff_t>(_staged_head));
    _staged_head = 0;
  }
  try {
    _staged.push_back(staged_entry{k, slot, entry, false});
  } catch (...) {
    io_uring_prep_nop(entry);
    io_uring_sqe_set_data64(entry, tag_nop);
    enter_ring_fault(std::make_error_code(std::errc::not_enough_memory));
    return nullptr;
  }
  switch (k) {
    case staged_entry::kind::primary: _slots[slot]->primary_state = sqe_state::staged; break;
    case staged_entry::kind::cancel: _slots[slot]->cancel_state = sqe_state::staged; break;
    case staged_entry::kind::watch: _watch_state = sqe_state::staged; break;
  }
  return entry;
}

void uring_transport::revoke_staged(staged_entry::kind k, std::size_t slot) noexcept
{
  for (std::size_t i = _staged_head; i < _staged.size(); ++i) {
    auto& e = _staged[i];
    if (e.revoked || e.k != k) { continue; }
    if (k != staged_entry::kind::watch && e.slot != slot) { continue; }
    e.revoked = true;
    io_uring_prep_nop(e.sqe);
    io_uring_sqe_set_data64(e.sqe, tag_nop);
    switch (k) {
      case staged_entry::kind::primary: _slots[slot]->primary_state = sqe_state::none; break;
      case staged_entry::kind::cancel: _slots[slot]->cancel_state = sqe_state::none; break;
      case staged_entry::kind::watch: _watch_state = sqe_state::none; break;
    }
    break;
  }
}

void uring_transport::revoke_all_staged() noexcept
{
  for (std::size_t i = _staged_head; i < _staged.size(); ++i) {
    auto& e = _staged[i];
    if (e.revoked) { continue; }
    e.revoked = true;
    io_uring_prep_nop(e.sqe);
    io_uring_sqe_set_data64(e.sqe, tag_nop);
    switch (e.k) {
      case staged_entry::kind::primary: _slots[e.slot]->primary_state = sqe_state::none; break;
      case staged_entry::kind::cancel: _slots[e.slot]->cancel_state = sqe_state::none; break;
      case staged_entry::kind::watch: _watch_state = sqe_state::none; break;
    }
  }
  _staged.clear();
  _staged_head = 0;
}

void uring_transport::promote_staged(std::size_t count) noexcept
{
  std::size_t const avail = _staged.size() - _staged_head;
  if (count > avail) { count = avail; }
  for (std::size_t i = 0; i < count; ++i) {
    auto const& e = _staged[_staged_head++];
    if (e.revoked) { continue; }
    switch (e.k) {
      case staged_entry::kind::primary: _slots[e.slot]->primary_state = sqe_state::in_kernel; break;
      case staged_entry::kind::cancel: _slots[e.slot]->cancel_state = sqe_state::in_kernel; break;
      case staged_entry::kind::watch: _watch_state = sqe_state::in_kernel; break;
    }
  }
  if (_staged_head == _staged.size()) {
    _staged.clear();
    _staged_head = 0;
  }
}

void uring_transport::nudge_in_kernel() noexcept
{
  if (!_ring_live || !any_slot_in_kernel()) { return; }
  io_uring_sync_cancel_reg reg{};
  reg.flags           = IORING_ASYNC_CANCEL_ANY | IORING_ASYNC_CANCEL_ALL;
  reg.timeout.tv_sec  = 0;
  reg.timeout.tv_nsec = 1'000'000;  // 1 ms
  // Best-effort only: NEVER clear in_kernel flags based on sync_cancel's return value (T1).
  int const rc = io_uring_register_sync_cancel(&_ring, &reg);
  if (rc == -EINVAL) {
    reg.flags = IORING_ASYNC_CANCEL_ANY;
    (void)io_uring_register_sync_cancel(&_ring, &reg);
  }
  for (auto& p : _slots) {
    auto& c = *p;
    if (c.primary_state == sqe_state::in_kernel && c.fd >= 0) { ::shutdown(c.fd, SHUT_RDWR); }
  }
}

void uring_transport::enter_ring_fault(std::error_code ec) noexcept
{
  if (!_ring_faulted) {
    _ring_faulted  = true;
    _ring_fault_ec = ec ? ec : make_error_code(errc::ring_error);
  }
  // Under non-SQPOLL (and for any SQPOLL entries not yet published to *ktail), immediately revoke
  // remaining unaccepted staged entries so they never create ghost waits or get flushed later.
  revoke_all_staged();

  for (std::size_t i = 0; i < _slots.size(); ++i) {
    auto& c = *_slots[i];
    if (c.primary_state == sqe_state::in_kernel || c.cancel_state == sqe_state::in_kernel) {
      c.abort_requested = true;
      c.canceling       = true;
      if (!c.cancel_ec) { c.cancel_ec = _ring_fault_ec; }
    } else if (c.has_request) {
      try {
        finish(i, _ring_fault_ec);
      } catch (...) {
        // Out-of-memory while recording completion; close slot cleanly.
        close(i);
        c.has_request = false;
        c.ph          = connection::phase::idle;
        c.cur         = op::none;
      }
    } else if (c.ph != connection::phase::idle || (!c.established && c.fd >= 0)) {
      // Warmup slot whose SQE was revoked or waiting in phase::dns: close & reset cleanly.
      close(i);
      c.ph  = connection::phase::idle;
      c.cur = op::none;
      c.connect_deadline.reset();
      c.canceling       = false;
      c.abort_requested = false;
      c.cancel_ec.clear();
    }
  }
  if (any_slot_in_kernel()) { nudge_in_kernel(); }
}

std::size_t uring_transport::staged_count() const noexcept
{
  std::size_t n = 0;
  for (std::size_t i = _staged_head; i < _staged.size(); ++i) {
    if (!_staged[i].revoked) { ++n; }
  }
  return n;
}

std::size_t uring_transport::in_kernel_count() const noexcept
{
  std::size_t n = 0;
  for (auto const& c : _slots) {
    if (c->primary_state == sqe_state::in_kernel) { ++n; }
    if (c->cancel_state == sqe_state::in_kernel) { ++n; }
  }
  return n;
}

sqe_state uring_transport::primary_sqe_state(std::size_t slot) const noexcept
{
  if (slot >= _slots.size()) { return sqe_state::none; }
  return _slots[slot]->primary_state;
}

sqe_state uring_transport::cancel_sqe_state(std::size_t slot) const noexcept
{
  if (slot >= _slots.size()) { return sqe_state::none; }
  return _slots[slot]->cancel_state;
}

uring_transport::slot_tags uring_transport::slot_tags_for_testing(std::size_t slot) const noexcept
{
  if (slot >= _slots.size()) { return {}; }
  auto const& c = *_slots[slot];
  return {make_slot_tag(kind_primary, slot, c.gen), make_slot_tag(kind_cancel, slot, c.gen)};
}

std::uint64_t uring_transport::watch_tag_for_testing() const noexcept { return tag_watch; }

void uring_transport::dispatch_cqe_for_testing(std::uint64_t user_data,
                                               int res,
                                               std::uint32_t flags)
{
  handle_cqe(user_data, res, flags);
}

// ================================================================================================
// Public entry points
// ================================================================================================

std::chrono::microseconds uring_transport::timeout_us() const noexcept
{
  if (!_completed.empty()) { return std::chrono::microseconds{0}; }
  std::optional<clock_type::time_point> earliest;
  auto consider = [&](clock_type::time_point t) {
    if (!earliest || t < *earliest) { earliest = t; }
  };
  auto const now = clock_type::now();
  // EPOLL cannot wake for an unsubmitted SQE. Retry a backpressured flush even when
  // the only outstanding operation is a cancel for a silent peer.
  if (!_opts.defer_flush && _staged_head < _staged.size()) {
    consider(now + std::chrono::milliseconds{1});
  }
  for (auto const& p : _slots) {
    auto const& c = *p;
    bool const has_active_sqe =
      c.primary_state != sqe_state::none || c.cancel_state != sqe_state::none;
    if (c.abort_requested && !c.canceling &&
        (c.has_request || c.primary_state != sqe_state::none)) {
      return std::chrono::microseconds{0};
    }
    if (c.ph == connection::phase::dns && c.primary_state == sqe_state::none && !c.canceling) {
      consider(now + std::chrono::microseconds{1'000});
      if (c.connect_deadline) { consider(*c.connect_deadline); }
      if (c.exchange_deadline) { consider(*c.exchange_deadline); }
      continue;
    }
    if (!has_active_sqe || c.canceling) { continue; }
    if (c.connect_deadline) { consider(*c.connect_deadline); }
    if (c.exchange_deadline) { consider(*c.exchange_deadline); }
    if (c.stall_on) { consider(c.stall_start + c.x.stall_time); }
  }
  if (_ring_faulted && any_slot_in_kernel()) { consider(now + std::chrono::microseconds{10'000}); }
  if (!earliest) { return std::chrono::microseconds{-1}; }
  if (*earliest <= now) { return std::chrono::microseconds{0}; }
  auto const rem_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(*earliest - now).count();
  return std::chrono::microseconds{(rem_ns + 999) / 1000};
}

int uring_transport::timeout_ms() const noexcept
{
  auto const us = timeout_us();
  if (us.count() < 0) { return -1; }
  if (us.count() == 0) { return 0; }
  auto const ms = (us.count() + 999) / 1000;
  return static_cast<int>(std::clamp<std::int64_t>(ms, 0, INT_MAX));
}

bool uring_transport::busy(std::size_t slot) const noexcept
{
  if (slot >= _slots.size()) { return false; }
  auto const& c = *_slots[slot];
  return c.has_request || c.ph == connection::phase::dns || c.primary_state != sqe_state::none ||
         c.cancel_state != sqe_state::none;
}

bool uring_transport::established(std::size_t slot) const noexcept
{
  if (slot >= _slots.size()) { return false; }
  return _slots[slot]->established;
}

bool uring_transport::connection_aging(std::size_t slot, clock_type::time_point now) const noexcept
{
  if (slot >= _slots.size()) { return false; }
  auto const& c = *_slots[slot];
  if (!c.established || _opts.conn_max_age.count() <= 0) { return false; }
  return (now - c.idle_since) >= (_opts.conn_max_age / 2);
}

uring_transport::mtu_cooldown_entry* uring_transport::find_or_alloc_mtu_entry(
  std::string_view origin, clock_type::time_point now) noexcept
{
  mtu_cooldown_entry* reuse = nullptr;
  for (auto& entry : _mtu_cooldown) {
    if (!entry.origin.empty() && entry.origin == origin) { return &entry; }
    if (reuse == nullptr &&
        (entry.origin.empty() || (!entry.jumbo_confirmed && now >= entry.until))) {
      reuse = &entry;
    }
  }
  try {
    auto& slot =
      reuse != nullptr ? *reuse : _mtu_cooldown[_mtu_cooldown_next++ % k_mtu_cooldown_entries];
    slot.origin.assign(origin);
    slot.until                 = {};
    slot.jumbo_confirmed       = false;
    slot.consecutive_fallbacks = 0;
    return &slot;
  } catch (...) {
    return nullptr;
  }
}

bool uring_transport::mtu_in_cooldown(std::string_view origin,
                                      clock_type::time_point now) const noexcept
{
  for (auto const& entry : _mtu_cooldown) {
    if (!entry.origin.empty() && entry.origin == origin) { return now < entry.until; }
  }
  return false;
}

void uring_transport::note_mtu_fallback(std::string_view origin,
                                        clock_type::time_point now) noexcept
{
  auto* const entry = find_or_alloc_mtu_entry(origin, now);
  if (entry == nullptr) { return; }
  if (!entry->jumbo_confirmed) {
    entry->until                 = now + k_mtu_fallback_cooldown;
    entry->consecutive_fallbacks = 0;
    return;
  }
  if (++entry->consecutive_fallbacks >= k_jumbo_reenter_fallbacks) {
    entry->jumbo_confirmed       = false;
    entry->consecutive_fallbacks = 0;
    entry->until                 = now + k_mtu_fallback_cooldown;
  }
}

void uring_transport::note_mtu_jumbo(std::string_view origin, clock_type::time_point now) noexcept
{
  auto* const entry = find_or_alloc_mtu_entry(origin, now);
  if (entry == nullptr) { return; }
  entry->until                 = {};
  entry->jumbo_confirmed       = true;
  entry->consecutive_fallbacks = 0;
}

void uring_transport::close_idle(std::size_t slot) noexcept
{
  if (slot >= _slots.size()) { return; }
  auto& c = *_slots[slot];
  if (!busy(slot)) {
    close(slot);
    c.ph  = connection::phase::idle;
    c.cur = op::none;
    return;
  }
  // A warmup slot waiting in phase::dns has no request and no active SQE: cancel it cleanly.
  if (!c.has_request && c.ph == connection::phase::dns && c.primary_state == sqe_state::none &&
      c.cancel_state == sqe_state::none) {
    close(slot);
    c.ph  = connection::phase::idle;
    c.cur = op::none;
    c.connect_deadline.reset();
    c.canceling       = false;
    c.abort_requested = false;
    c.cancel_ec.clear();
  }
}

clock_type::time_point uring_transport::idle_since(std::size_t slot) const noexcept
{
  if (slot >= _slots.size()) { return {}; }
  return _slots[slot]->idle_since;
}

std::size_t uring_transport::established_count() const noexcept
{
  return static_cast<std::size_t>(
    std::count_if(_slots.begin(), _slots.end(), [](auto const& c) { return c->established; }));
}

void uring_transport::submit(std::size_t index, exchange x)
{
  auto& c = *_slots.at(index);
  if (busy(index)) { throw std::logic_error("uring_transport: occupied slot"); }
  ++_ctr.requests;
  c.has_request             = true;
  c.x                       = std::move(x);
  c.res                     = exchange_result{};
  c.meta                    = http::response_meta{};
  c.reused                  = false;
  c.no_reuse                = false;
  c.canceling               = false;
  c.abort_requested         = false;
  c.completed_before_cancel = false;
  c.cancel_ec.clear();
  c.primary_error.clear();

  if (_ring_faulted) {
    finish(index, _ring_fault_ec);
    return;
  }

  auto const now = clock_type::now();
  c.exchange_deadline.reset();
  if (c.x.timeout.count() > 0) { c.exchange_deadline = now + c.x.timeout; }
  try {
    c.remote = parse_url(c.x.url);
  } catch (std::bad_alloc const&) {
    finish(index, std::make_error_code(std::errc::not_enough_memory));
    return;
  } catch (std::invalid_argument const&) {
    finish(index, make_error_code(errc::invalid_argument));
    return;
  }
  try {
    begin(index);
  } catch (std::bad_alloc const&) {
    if (c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none && c.has_request) {
      finish(index, std::make_error_code(std::errc::not_enough_memory));
    }
  }
}

void uring_transport::warmup(std::string const& url)
{
  if (_ring_faulted) { return; }
  auto const remote = parse_url(url);
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    auto& c = *_slots[i];
    if (busy(i) || c.established) { continue; }
    c.remote                  = remote;
    c.x                       = exchange{};
    c.canceling               = false;
    c.abort_requested         = false;
    c.completed_before_cancel = false;
    c.cancel_ec.clear();
    c.primary_error.clear();
    c.exchange_deadline.reset();
    try {
      begin(i);
    } catch (...) {
      if (c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none) {
        close(i);
        c.ph  = connection::phase::idle;
        c.cur = op::none;
        c.connect_deadline.reset();
      }
    }
    if (_ring_faulted) { break; }
  }
  if (!_opts.defer_flush && !_ring_faulted) { flush(); }
}

void uring_transport::abort(std::size_t slot, std::error_code cancel_ec) noexcept
{
  if (slot >= _slots.size() || !busy(slot)) { return; }
  auto& c           = *_slots[slot];
  c.abort_requested = true;
  if (!c.cancel_ec) {
    c.cancel_ec = cancel_ec ? cancel_ec : std::make_error_code(std::errc::operation_canceled);
  }
  // If the primary SQE is only STAGED (not yet submitted to the kernel), revoke it immediately so
  // neither `flush()` nor `wait()` can ever submit it and no ghost wait or ASYNC_CANCEL is needed.
  if (c.primary_state == sqe_state::staged) { revoke_staged(staged_entry::kind::primary, slot); }
  if (c.primary_state == sqe_state::in_kernel) {
    start_cancel(slot, c.cancel_ec);
    return;
  }
  if (c.cancel_state == sqe_state::staged) { revoke_staged(staged_entry::kind::cancel, slot); }
  if (c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none) {
    if (c.has_request) {
      c.canceling = true;
      try {
        finalize_canceled(slot);
      } catch (...) {
        close(slot);
        c.has_request = false;
        c.ph          = connection::phase::idle;
        c.cur         = op::none;
      }
    } else {
      // Warmup slot with no request (including phase::dns): return immediately to idle.
      close(slot);
      c.ph  = connection::phase::idle;
      c.cur = op::none;
      c.connect_deadline.reset();
      c.canceling       = false;
      c.abort_requested = false;
      c.cancel_ec.clear();
    }
  }
}

void uring_transport::abort_all(std::error_code cancel_ec) noexcept
{
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    abort(i, cancel_ec);
  }
}

void uring_transport::flush() noexcept
{
  if (_ring_faulted || !_ring_live) { return; }
  while (_sqpoll ? (_staged_head < _staged.size()) : (io_uring_sq_ready(&_ring) != 0)) {
    std::size_t const pending = _staged.size() - _staged_head;
    if (_sqpoll) {
      // Once io_uring_submit publishes *sq->ktail, the SQPOLL kthread may read every staged SQE
      // concurrently even if wakeup/io_uring_enter subsequently fails.
      promote_staged(pending);
    }
    int rc = 0;
    for (;;) {
      unsigned const head_before    = *_ring.sq.khead;
      std::size_t const cur_pending = _sqpoll ? pending : (_staged.size() - _staged_head);
      rc = _submit_hook != nullptr ? _submit_hook(&_ring, cur_pending, _sqpoll)
                                   : io_uring_submit(&_ring);
      if (!_sqpoll) {
        unsigned const accepted =
          rc > 0 ? static_cast<unsigned>(rc) : (*_ring.sq.khead - head_before);
        promote_staged(accepted);
      }
      if (rc != -EINTR) { break; }
      if (!_sqpoll && io_uring_sq_ready(&_ring) == 0) { return; }
    }
    if (rc == -EAGAIN || rc == -EBUSY) { break; }
    if (rc < 0) {
      enter_ring_fault(sys_error(-rc));
      return;
    }
    if (_sqpoll) { break; }
    if (rc == 0) {
      enter_ring_fault(make_error_code(errc::ring_error));
      return;
    }
    if (_submit_hook != nullptr && io_uring_sq_ready(&_ring) != 0) { break; }
  }
}

void uring_transport::wait(std::chrono::microseconds timeout) noexcept
{
  if (!_ring_live) { return; }

  // Under fault isolation, NEVER call io_uring_submit again: zero-submit CQE waiting only.
  if (_ring_faulted) {
    if (timeout.count() == 0) { return; }
    io_uring_cqe* cqe = nullptr;
    if ((_ring.features & IORING_FEAT_EXT_ARG) != 0) {
      __kernel_timespec ts{};
      __kernel_timespec* tsp = nullptr;
      if (timeout.count() > 0) {
        ts.tv_sec  = static_cast<long long>(timeout.count() / 1'000'000);
        ts.tv_nsec = static_cast<long long>((timeout.count() % 1'000'000) * 1'000);
        tsp        = &ts;
      }
      int const rc = io_uring_wait_cqe_timeout(&_ring, &cqe, tsp);
      if ((rc != 0 || cqe == nullptr) && any_slot_in_kernel()) {
        nudge_in_kernel();
        // A permanently failing enter does not spend the requested timeout.
        if (rc != -ETIME && timeout.count() > 0) { std::this_thread::sleep_for(timeout); }
      }
    } else if (timeout.count() > 0) {
      if (any_slot_in_kernel()) { nudge_in_kernel(); }
      std::this_thread::sleep_for(timeout);
    }
    return;
  }

  if (timeout.count() == 0) {
    flush();
    return;
  }

  __kernel_timespec ts{};
  __kernel_timespec* tsp = nullptr;
  if (timeout.count() > 0) {
    ts.tv_sec  = static_cast<long long>(timeout.count() / 1'000'000);
    ts.tv_nsec = static_cast<long long>((timeout.count() % 1'000'000) * 1'000);
    tsp        = &ts;
  }

  io_uring_cqe* cqe = nullptr;
  if (_submit_hook != nullptr || (_ring.features & IORING_FEAT_EXT_ARG) == 0) {
    flush();
    // On kernels without IORING_FEAT_EXT_ARG, io_uring_wait_cqe_timeout() injects an internal
    // timeout SQE and calls io_uring_submit(); never invoke it while staged slot SQEs remain
    // unsubmitted (e.g., after transient -EAGAIN/-EBUSY), or they would enter the kernel without
    // transitioning staged -> in_kernel.
    if (_ring_faulted || _staged_head < _staged.size()) { return; }
    int const rc = io_uring_wait_cqe_timeout(&_ring, &cqe, tsp);
    if (rc < 0 && rc != -ETIME && rc != -EINTR && rc != -EAGAIN && rc != -EBUSY) {
      enter_ring_fault(sys_error(-rc));
    }
    return;
  }

  // Single-syscall submit + microsecond wait (IORING_FEAT_EXT_ARG never injects a timeout SQE).
  std::size_t const pending = _staged.size() - _staged_head;
  if (_sqpoll) { promote_staged(pending); }
  unsigned const head_before = *_ring.sq.khead;
  int const rc               = io_uring_submit_and_wait_timeout(&_ring, &cqe, 1, tsp, nullptr);
  if (!_sqpoll) {
    unsigned const accepted = *_ring.sq.khead - head_before;
    promote_staged(accepted);
  }
  if (rc < 0 && rc != -ETIME && rc != -EINTR && rc != -EAGAIN && rc != -EBUSY) {
    enter_ring_fault(sys_error(-rc));
  }
}

void uring_transport::arm_watch_fd_sqe() noexcept
{
  if (_watch_fd < 0 || _ring_faulted || _stopping || _watch_failed) { return; }
  if (_watch_state != sqe_state::none) { return; }
  auto* entry = acquire_sqe(staged_entry::kind::watch, 0, tag_watch);
  if (entry != nullptr) { io_uring_prep_poll_multishot(entry, _watch_fd, POLLIN); }
}

void uring_transport::watch_fd(int fd)
{
  if (fd < 0) {
    throw std::system_error(EBADF, std::system_category(), "uring_transport: invalid watch_fd");
  }
  if (_ring_faulted || !_ring_live) {
    throw std::system_error(_ring_fault_ec ? _ring_fault_ec : make_error_code(errc::ring_error),
                            "uring_transport: ring unavailable for watch_fd");
  }
  if (_watch_state == sqe_state::in_kernel) {
    throw std::system_error(
      EBUSY, std::generic_category(), "uring_transport: watch_fd already armed");
  }
  if (_watch_state == sqe_state::staged) { revoke_staged(staged_entry::kind::watch, 0); }
  _watch_fd     = fd;
  _watch_failed = false;
  _watch_error.clear();
  arm_watch_fd_sqe();
  if (_watch_state != sqe_state::staged) {
    throw std::system_error(_ring_fault_ec ? _ring_fault_ec : make_error_code(errc::ring_error),
                            "uring_transport: failed to stage watch_fd multishot poll");
  }
  flush();
  if (_ring_faulted) {
    throw std::system_error(_ring_fault_ec,
                            "uring_transport: failed to submit watch_fd multishot poll");
  }
  if (_watch_state != sqe_state::in_kernel) {
    if (_watch_state == sqe_state::staged) { revoke_staged(staged_entry::kind::watch, 0); }
    _watch_fd = -1;
    throw std::system_error(
      EAGAIN, std::system_category(), "uring_transport: watch_fd multishot poll not submitted");
  }
  probe_watch_fd_or_throw();
}

void uring_transport::probe_watch_fd_or_throw()
{
  if (_sqpoll) {
    unsigned const target_tail = *_ring.sq.ktail;
    auto const deadline        = clock_type::now() + std::chrono::milliseconds{50};
    while (static_cast<std::int32_t>(__atomic_load_n(_ring.sq.khead, __ATOMIC_ACQUIRE) -
                                     target_tail) < 0) {
      if (clock_type::now() >= deadline) { break; }
      std::this_thread::sleep_for(std::chrono::microseconds{50});
    }
  }
  int rc = 0;
  do {
    rc = io_uring_get_events(&_ring);
  } while (rc == -EINTR);
  if (rc < 0) {
    throw std::system_error(
      -rc, std::system_category(), "uring_transport: watch_fd io_uring_get_events failed");
  }

  io_uring_cqe* cqe = nullptr;
  while (io_uring_peek_cqe(&_ring, &cqe) == 0 && cqe != nullptr) {
    auto const id     = io_uring_cqe_get_data64(cqe);
    auto const result = cqe->res;
    auto const flags  = cqe->flags;
    io_uring_cqe_seen(&_ring, cqe);
    if (tag_kind(id) == kind_watch) {
      if ((flags & IORING_CQE_F_MORE) == 0) { _watch_state = sqe_state::none; }
      if (result < 0) {
        _watch_fd = -1;
        throw std::system_error(
          -result, std::system_category(), "uring_transport: watch_fd multishot poll unsupported");
      }
      _watch_fired = true;
      if (_watch_state == sqe_state::none) {
        arm_watch_fd_sqe();
        flush();
        if (_ring_faulted) {
          throw std::system_error(_ring_fault_ec, "uring_transport: watch_fd re-arm failed");
        }
        if (_watch_state != sqe_state::in_kernel) {
          if (_watch_state == sqe_state::staged) { revoke_staged(staged_entry::kind::watch, 0); }
          _watch_fd = -1;
          throw std::system_error(
            EAGAIN, std::system_category(), "uring_transport: watch_fd re-arm not submitted");
        }
      }
      break;
    }
    handle_cqe(id, result, flags);
  }
}

bool uring_transport::take_watch_events() noexcept { return std::exchange(_watch_fired, false); }

// ================================================================================================
// CQE handling, cancellation, and deadlines
// ================================================================================================

void uring_transport::handle_watch_cqe(int result, std::uint32_t flags) noexcept
{
  if ((flags & IORING_CQE_F_MORE) == 0) { _watch_state = sqe_state::none; }
  if (result >= 0) {
    _watch_fired = true;
    if (_watch_state == sqe_state::none && _watch_fd >= 0 && !_ring_faulted && !_stopping &&
        !_watch_failed) {
      arm_watch_fd_sqe();
    }
    return;
  }
  if (result == -ECANCELED && _stopping) { return; }
  if (result == -EAGAIN || result == -EINTR) {
    if (_watch_state == sqe_state::none && _watch_fd >= 0 && !_ring_faulted && !_stopping &&
        !_watch_failed) {
      arm_watch_fd_sqe();
    }
    return;
  }
  // Permanent negative watch_fd error (e.g. -EBADF, -EINVAL, -EPERM): stop re-arming and enter
  // fault isolation so poll() never busy-spins.
  _watch_fd     = -1;
  _watch_failed = true;
  _watch_error  = sys_error(-result);
  enter_ring_fault(_watch_error);
}

void uring_transport::start_cancel(std::size_t index, std::error_code cancel_ec) noexcept
{
  auto& c = *_slots[index];
  if (!c.cancel_ec) {
    c.cancel_ec = cancel_ec ? cancel_ec : std::make_error_code(std::errc::operation_canceled);
  }
  c.canceling       = true;
  c.abort_requested = true;

  if (c.primary_state == sqe_state::staged) { revoke_staged(staged_entry::kind::primary, index); }
  if (c.primary_state == sqe_state::none) {
    if (c.cancel_state == sqe_state::staged) { revoke_staged(staged_entry::kind::cancel, index); }
    if (c.cancel_state == sqe_state::none) {
      try {
        finalize_canceled(index);
      } catch (...) {
        close(index);
        c.has_request = false;
        c.ph          = connection::phase::idle;
        c.cur         = op::none;
      }
    }
    return;
  }
  // Primary SQE is IN_KERNEL: issue an async cancel SQE if healthy and not already issued.
  if (c.cancel_state == sqe_state::none) {
    if (!_ring_faulted) {
      auto* entry =
        acquire_sqe(staged_entry::kind::cancel, index, make_slot_tag(kind_cancel, index, c.gen));
      if (entry != nullptr) {
        io_uring_prep_cancel64(entry, make_slot_tag(kind_primary, index, c.gen), 0);
        return;
      }
    }
    nudge_in_kernel();
  }
}

void uring_transport::finalize_canceled(std::size_t index)
{
  auto& c = *_slots[index];
  KVIKIO_NET_ASSERT(c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none);
  c.no_reuse = true;
  std::error_code final_ec{};
  if (c.primary_error) {
    // Independent I/O error always takes precedence over cancellation regardless of CQE order.
    final_ec = c.primary_error;
  } else if (c.completed_before_cancel ||
             (c.ph == connection::phase::body && c.bmode == connection::body_mode::error_body)) {
    // A complete error head is terminal. Draining its body only enables connection reuse.
    final_ec.clear();
  } else {
    final_ec = c.cancel_ec ? c.cancel_ec : std::make_error_code(std::errc::operation_canceled);
  }
  finish(index, final_ec);
}

void uring_transport::apply_payload_no_submit(std::size_t index, std::size_t bytes)
{
  auto& c       = *_slots[index];
  c.control_run = 0;
  c.progress += bytes;
  c.bytes_carried += bytes;
  c.res.response_started = true;

  if (c.ph == connection::phase::body && c.direct) {
    _ctr.recv_direct_bytes += bytes;
    c.sink.commit(bytes);
    c.parser.consume_direct(bytes);
    c.res.body_bytes += bytes;
    if (c.parser.done()) {
      c.body_done               = true;
      c.res.body_complete       = true;
      c.completed_before_cancel = true;
    }
    return;
  }

  _ctr.recv_scratch_bytes += bytes;
  c.slen += bytes;

  if (c.ph == connection::phase::head) {
    std::error_code ec;
    auto const st = c.parse_response_head(ec);
    if (st == http::parse_status::error) {
      c.primary_error = ec ? ec : make_error_code(errc::http_bad_message);
      return;
    }
    if (st == http::parse_status::need_more) {
      if (c.sbeg == 0 && c.slen == c.scratch.size()) {
        c.no_reuse      = true;
        c.primary_error = make_error_code(errc::http_header_too_large);
      }
      return;  // Incomplete under cancel: do NOT stage another recv or continue_body.
    }
    c.head_done = true;
    if (c.body_held) {
      c.body_held = false;
      c.no_reuse  = true;
    }
    auto const status  = c.meta.status;
    bool const accept  = c.x.accept_status == 0 ? status / 100 == 2 : status == c.x.accept_status;
    auto const framing = c.meta.body;
    if (framing != http::framing::none && c.unsupported_framing(accept)) {
      c.no_reuse      = true;
      c.primary_error = make_error_code(errc::http_unsupported_framing);
      return;
    }
    if (c.head_rejects_body(accept)) {
      c.no_reuse                = true;
      c.completed_before_cancel = true;
      return;
    }
    if (framing == http::framing::none || c.parser.done()) {
      c.bmode     = connection::body_mode::none;
      c.body_done = true;
      if (accept) { c.res.body_complete = true; }
      c.completed_before_cancel = true;
      return;
    }
    if (accept) {
      c.bmode = c.x.target == body_target::sink     ? connection::body_mode::sink
                : c.x.target == body_target::buffer ? connection::body_mode::buffer
                                                    : connection::body_mode::discard;
      if (c.bmode == connection::body_mode::sink) {
        if (framing != http::framing::length) {
          c.no_reuse      = true;
          c.primary_error = make_error_code(errc::http_unsupported_framing);
          return;
        }
        c.sink = http::iovec_sink{c.x.sink};
        if (c.sink.init(c.meta.content_length)) {
          c.no_reuse                = true;
          c.completed_before_cancel = true;
          return;
        }
      }
    } else {
      if (framing != http::framing::length ||
          c.meta.content_length.value_or(0) > max_drained_body) {
        c.no_reuse                = true;
        c.completed_before_cancel = true;
        return;
      }
      c.bmode = connection::body_mode::error_body;
    }
    c.ph = connection::phase::body;
  }

  // Body bytes already in scratch (never stage another receive under cancel).
  char const* data        = c.scratch.data() + c.sbeg;
  std::size_t const avail = c.slen - c.sbeg;
  auto keep               = [&](char const* p, std::size_t n) {
    if (c.bmode == connection::body_mode::sink) {
      c.sink.copy_in({p, n});
      c.res.body_bytes += n;
      return;
    }
    if (c.bmode == connection::body_mode::discard) { return; }
    std::size_t const limit =
      c.bmode == connection::body_mode::error_body ? max_drained_body : c.x.buffer_limit;
    auto const room = limit > c.res.body.size() ? limit - c.res.body.size() : 0;
    auto const take = std::min(room, n);
    c.res.body.insert(c.res.body.end(), p, p + take);
    if (c.bmode != connection::body_mode::error_body) {
      c.res.body_bytes += take;
      if (take < n) { c.res.truncated = true; }
    }
  };

  std::size_t used = avail;
  switch (c.meta.body) {
    case http::framing::length: {
      auto const take =
        static_cast<std::size_t>(std::min<std::uint64_t>(avail, c.parser.body_remaining()));
      keep(data, take);
      c.parser.consume_direct(take);
      if (take < avail) { c.no_reuse = true; }
      if (c.parser.done()) { c.body_done = true; }
      used = avail;
      break;
    }
    case http::framing::chunked: {
      std::error_code ec;
      auto const st = c.chunked.feed(
        std::span<char const>{data, avail},
        used,
        [&](std::span<char const> d) { keep(d.data(), d.size()); },
        ec);
      if (st == http::parse_status::error) {
        c.no_reuse      = true;
        c.primary_error = ec ? ec : make_error_code(errc::http_bad_message);
        return;
      }
      if (st == http::parse_status::ok) {
        c.body_done = true;
        used        = avail;
      } else if (used == 0 && c.sbeg == 0 && c.slen == c.scratch.size()) {
        c.no_reuse      = true;
        c.primary_error = make_error_code(errc::http_bad_message);
        return;
      }
      break;
    }
    case http::framing::until_eof: break;
    case http::framing::none: c.body_done = true; break;
  }
  c.sbeg += used;
  if (c.res.truncated) {
    c.no_reuse                = true;
    c.completed_before_cancel = true;
    return;
  }
  if (c.body_done && c.bmode != connection::body_mode::error_body) {
    c.res.body_complete       = true;
    c.completed_before_cancel = true;
  }
}

void uring_transport::handle_canceled_primary_cqe(std::size_t index,
                                                  int result,
                                                  std::uint32_t flags)
{
  (void)flags;
  auto& c = *_slots[index];

  // If a cancel SQE was only STAGED (not yet in kernel), revoke it right away.
  if (c.cancel_state == sqe_state::staged) { revoke_staged(staged_entry::kind::cancel, index); }

  auto record_recv_err = [&](int err) noexcept {
    if (c.ph == connection::phase::body && c.bmode == connection::body_mode::error_body) {
      c.completed_before_cancel = true;
      return;
    }
    if (err == EBADMSG || err == EPROTO || err == EKEYEXPIRED) {
      c.primary_error = make_error_code(c.kind == connection::conn_kind::user && err == EBADMSG
                                          ? errc::tls_bad_record_mac
                                          : errc::tls_protocol_error);
      return;
    }
    c.primary_error = sys_error(err);
  };

  auto record_eof = [&]() noexcept {
    if (c.ph == connection::phase::body) {
      if (c.bmode == connection::body_mode::error_body) {
        c.completed_before_cancel = true;
      } else {
        c.primary_error = make_error_code(errc::http_length_mismatch);
      }
      return;
    }
    // A reused idle peer's FIN before any response byte is not an independent I/O error.
    if (!c.reused || c.res.response_started) { c.primary_error = make_error_code(errc::io_error); }
  };

  switch (c.cur) {
    case op::connect:
      if (result < 0 && result != -ECANCELED && result != -EINTR) {
        ++_ctr.connect_failures;
        c.primary_error = sys_error(-result);
      }
      // On result == 0: TCP connected, HTTP not sent; NEVER advance to handshake/send under abort.
      break;
    case op::handshake:
    case op::writable:
      if (result < 0 && result != -ECANCELED && result != -EINTR && result != -EAGAIN) {
        c.primary_error = sys_error(-result);
      }
      break;
    case op::send: {
      int n = result;
      if (c.kind == connection::conn_kind::user && c.stream != nullptr) {
        n = c.stream->on_send(result);
      }
      if (n < 0 && n != -ECANCELED && n != -EINTR && n != -EAGAIN) {
        c.primary_error = sys_error(-n);
      } else if (n == 0) {
        record_eof();
      }
      // On n > 0: sent bytes, response not received; NEVER advance to next send/recv under abort.
      break;
    }
    case op::drain:
      if (result < 0 && result != -ECANCELED && result != -EINTR && result != -EAGAIN) {
        record_recv_err(-result);
      }
      break;
    case op::recv:
      ++_ctr.recvs;
      if (c.kind == connection::conn_kind::user && c.stream != nullptr) {
        if (result == -ECANCELED || result == -EINTR) { break; }
        auto const r = c.stream->on_recv(result, 0, c.rx_iov);
        switch (r.kind) {
          case rx_kind::data: try { apply_payload_no_submit(index, r.bytes);
            } catch (std::bad_alloc const&) {
              c.primary_error = std::make_error_code(std::errc::not_enough_memory);
            } catch (...) {
              c.primary_error = make_error_code(errc::http_bad_message);
            }
            break;
          case rx_kind::eof: record_eof(); break;
          case rx_kind::control:
          case rx_kind::error: record_recv_err(r.err != 0 ? r.err : EPROTO); break;
          case rx_kind::again: break;
        }
        break;
      }
      if (result > 0) {
        try {
          apply_payload_no_submit(index, static_cast<std::size_t>(result));
        } catch (std::bad_alloc const&) {
          c.primary_error = std::make_error_code(std::errc::not_enough_memory);
        } catch (...) {
          c.primary_error = make_error_code(errc::http_bad_message);
        }
      } else if (result == 0) {
        record_eof();
      } else if (result == -ECANCELED || result == -EINTR || result == -EAGAIN) {
        // Cancellation or transient wakeup: keep primary_error unset.
      } else if (result == -EIO && c.kind == connection::conn_kind::ktls) {
        // Control record pending on kTLS under cancel: do not stage op::drain.
      } else {
        record_recv_err(-result);
      }
      break;
    case op::none: break;
  }

  if (c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none) {
    finalize_canceled(index);
  }
}

void uring_transport::handle_cqe(std::uint64_t id, int result, std::uint32_t flags)
{
  auto const k = tag_kind(id);
  if (k == kind_nop) { return; }
  if (k == kind_watch) {
    handle_watch_cqe(result, flags);
    return;
  }

  auto const index = tag_slot(id);
  if (index >= _slots.size()) { return; }
  auto& c = *_slots[index];
  if (tag_gen(id) != (c.gen & tag_gen_mask)) { return; }

  if (k == kind_cancel) {
    if (c.cancel_state != sqe_state::in_kernel) { return; }
    c.cancel_state = sqe_state::none;
    if ((c.canceling || c.abort_requested) && c.primary_state == sqe_state::none) {
      finalize_canceled(index);
    }
    return;
  }

  // Primary CQE.
  if (c.primary_state != sqe_state::in_kernel) { return; }
  c.primary_state = sqe_state::none;
  // kTLS delivers application data without passing through on_control_record().
  if (c.cur == op::recv && result > 0 && c.rekey != nullptr &&
      tls::ktls::handshake_pending(c.rekey)) {
    result = -EPROTO;
  }

  if (c.canceling || c.abort_requested) {
    handle_canceled_primary_cqe(index, result, flags);
    return;
  }

  try {
    advance(index, result, flags);
  } catch (std::bad_alloc const&) {
    if (c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none) {
      if (c.has_request) {
        finish(index, std::make_error_code(std::errc::not_enough_memory));
      } else {
        close(index);
        c.ph  = connection::phase::idle;
        c.cur = op::none;
        c.connect_deadline.reset();
      }
    }
  } catch (std::exception const&) {
    if (c.primary_state == sqe_state::none && c.cancel_state == sqe_state::none) {
      if (c.has_request) {
        finish(index, make_error_code(errc::http_bad_message));
      } else {
        close(index);
        c.ph  = connection::phase::idle;
        c.cur = op::none;
        c.connect_deadline.reset();
      }
    }
  }
}

void uring_transport::check_deadlines()
{
  auto const now = clock_type::now();
  for (std::size_t i = 0; i < _slots.size(); ++i) {
    auto& c = *_slots[i];
    if (c.abort_requested && !c.canceling &&
        (c.has_request || c.primary_state != sqe_state::none)) {
      start_cancel(i,
                   c.cancel_ec ? c.cancel_ec : std::make_error_code(std::errc::operation_canceled));
      continue;
    }
    if (c.ph == connection::phase::dns && c.primary_state == sqe_state::none && !c.canceling) {
      bool const conn_expired = c.connect_deadline && now >= *c.connect_deadline;
      bool const exch_expired = c.exchange_deadline && now >= *c.exchange_deadline;
      if (_ring_faulted) {
        finish(i, _ring_fault_ec);
      } else if (exch_expired && (!conn_expired || *c.exchange_deadline < *c.connect_deadline)) {
        ++_ctr.timeouts;
        finish(i, make_error_code(errc::request_timeout));
      } else if (conn_expired) {
        ++_ctr.timeouts;
        finish(i, make_error_code(errc::connect_timeout));
      } else {
        start_connect(i);
      }
      continue;
    }
    if (c.primary_state == sqe_state::none || c.canceling) { continue; }
    bool const conn_expired = c.connect_deadline && now >= *c.connect_deadline;
    bool const exch_expired = c.exchange_deadline && now >= *c.exchange_deadline;
    if (exch_expired && (!conn_expired || *c.exchange_deadline < *c.connect_deadline)) {
      ++_ctr.timeouts;
      start_cancel(i, make_error_code(errc::request_timeout));
      continue;
    }
    if (conn_expired) {
      ++_ctr.timeouts;
      start_cancel(i, make_error_code(errc::connect_timeout));
      continue;
    }
    if (c.stall_on && now - c.stall_start >= c.x.stall_time) {
      auto const seconds = static_cast<std::uint64_t>(c.x.stall_time.count());
      if ((c.progress - c.stall_base) / seconds < c.x.stall_bytes_per_s) {
        ++_ctr.timeouts;
        ++_ctr.stalls;
        start_cancel(i, make_error_code(errc::request_timeout));
      } else {
        c.stall_start = now;
        c.stall_base  = c.progress;
      }
    }
  }
}

std::vector<uring_transport::completion>& uring_transport::poll()
{
  if (_ring_live) {
    io_uring_cqe* cqe = nullptr;
    for (std::size_t count = 0;
         count < _opts.queue_depth && io_uring_peek_cqe(&_ring, &cqe) == 0 && cqe != nullptr;
         ++count) {
      auto const id     = io_uring_cqe_get_data64(cqe);
      auto const result = cqe->res;
      auto const flags  = cqe->flags;
      io_uring_cqe_seen(&_ring, cqe);
      handle_cqe(id, result, flags);
    }
    check_deadlines();
    if (!_opts.defer_flush && !_ring_faulted) { flush(); }
  }
  _returned.swap(_completed);
  _completed.clear();
  return _returned;
}

// ================================================================================================
// Connection state machine
// ================================================================================================

void uring_transport::close(std::size_t index) noexcept
{
  auto& c = *_slots[index];
  if (c.stream != nullptr) {
    tls_stream::destroy(c.stream);
    c.stream = nullptr;
  }
  if (c.rekey != nullptr) {
    tls_support::release_rekey(c.rekey);
    c.rekey = nullptr;
  }
  c.session.reset();
  if (c.fd >= 0) {
    ++_ctr.closed;
    if (_opts.close_with_rst) {
      linger const lg{1, 0};
      (void)::setsockopt(c.fd, SOL_SOCKET, SO_LINGER, &lg, sizeof(lg));
    }
    ::close(c.fd);
    c.fd = -1;
  }
  c.kind          = connection::conn_kind::none;
  c.established   = false;
  c.reply         = ktls_reply{};
  c.bytes_carried = 0;
  c.drain_buf.clear();
  c.drain_buf.shrink_to_fit();
}

bool uring_transport::healthy_idle(std::size_t index)
{
  auto& c        = *_slots[index];
  auto const now = clock_type::now();
  if (_opts.conn_max_age.count() > 0 && now - c.idle_since > _opts.conn_max_age) {
    ++_ctr.idle_closes;
    return false;
  }
  constexpr int max_drain_rounds = 64;
  for (int round = 0; round < max_drain_rounds; ++round) {
    pollfd pfd{c.fd, POLLIN | POLLPRI | POLLRDHUP, 0};
    int const r = ::poll(&pfd, 1, 0);
    if (r == 0) { return true; }
    if (r < 0 || (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLPRI | POLLRDHUP)) != 0) {
      ++_ctr.dead_closes;
      return false;
    }
    if (c.kind == connection::conn_kind::user && c.stream != nullptr) {
      if (!c.stream->drain_idle_socket()) {
        ++_ctr.dead_closes;
        return false;
      }
      continue;
    }
    if (c.kind == connection::conn_kind::ktls) {
      if (c.drain_buf.empty()) { c.drain_buf.resize(drain_bytes); }
      iovec iov{c.drain_buf.data(), c.drain_buf.size()};
      msghdr msg{};
      ktls_cmsg_buffer cm{};
      msg.msg_iov        = &iov;
      msg.msg_iovlen     = 1;
      msg.msg_control    = cm.bytes;
      msg.msg_controllen = sizeof(cm.bytes);
      auto const n       = ::recvmsg(c.fd, &msg, MSG_DONTWAIT);
      auto const got     = interpret_ktls_recv(n < 0 ? -errno : static_cast<int>(n), msg);
      if (got.kind == rx_kind::again) { continue; }
      if (got.kind != rx_kind::control || (msg.msg_flags & MSG_EOR) == 0) {
        ++_ctr.dead_closes;
        return false;
      }
      std::error_code ec;
      auto const action =
        tls::ktls::on_control_record(c.fd, c.rekey, got.type, {c.drain_buf.data(), got.bytes}, ec);
      ++_ctr.control_records;
      if (action == tls::ktls::control_action::reply_owed) {
        if (c.reply.flush(c.fd, c.rekey, &tls::ktls::flush_reply) == ktls_reply::step::failed) {
          ++_ctr.dead_closes;
          return false;
        }
      } else if (action != tls::ktls::control_action::consumed) {
        ++_ctr.dead_closes;
        return false;
      }
      continue;
    }
    ++_ctr.dead_closes;
    return false;
  }
  ++_ctr.dead_closes;
  return false;
}

void uring_transport::begin(std::size_t index)
{
  auto& c           = *_slots[index];
  auto const origin = c.remote.origin();
  if (c.established && (c.origin != origin || c.x.fresh_connection)) { close(index); }
  if (c.established && !healthy_idle(index)) { close(index); }
  if (c.established) {
    c.reused = true;
    ++_ctr.reused;
    start_exchange(index);
    return;
  }
  close(index);
  c.origin        = origin;
  c.connect_tries = 0;
  c.mtu_rejects   = 0;
  c.dns_handle    = dns_resolver::invalid;
  c.connect_deadline.reset();
  if (_opts.connect_timeout.count() > 0) {
    c.connect_deadline = clock_type::now() + _opts.connect_timeout;
  }
  c.literal = parse_ip_literal(c.remote.host, c.remote.port, c.addr, c.addr_len);
  start_connect(index);
}

void uring_transport::start_connect(std::size_t index)
{
  auto& c = *_slots[index];
  if (!c.literal) {
    if (_services.dns == nullptr) {
      finish(index, make_error_code(errc::dns_failed));
      return;
    }
    if (c.dns_handle == dns_resolver::invalid) {
      std::error_code intern_ec;
      c.dns_handle = _services.dns->intern(c.remote.host, c.remote.port, intern_ec);
      if (c.dns_handle == dns_resolver::invalid) {
        finish(index, intern_ec ? intern_ec : make_error_code(errc::dns_failed));
        return;
      }
    }
    switch (_services.dns->pick(c.dns_handle, c.addr, c.addr_len, mono_ns())) {
      case dns_resolver::status::ok: break;
      case dns_resolver::status::pending: c.ph = connection::phase::dns; return;
      case dns_resolver::status::failed: finish(index, make_error_code(errc::dns_failed)); return;
    }
  }
  open_socket(index);
}

void uring_transport::open_socket(std::size_t index)
{
  auto& c = *_slots[index];
  c.fd    = ::socket(c.addr.ss_family, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
  if (c.fd < 0) {
    ++_ctr.connect_failures;
    finish(index, make_error_code(errc::connect_failed));
    return;
  }
  int one = 1;
  (void)::setsockopt(c.fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  (void)::setsockopt(c.fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
  (void)::setsockopt(c.fd, IPPROTO_TCP, TCP_KEEPIDLE, &_opts.keepalive_idle_s, sizeof(int));
  (void)::setsockopt(c.fd, IPPROTO_TCP, TCP_KEEPINTVL, &_opts.keepalive_interval_s, sizeof(int));
  if (_opts.keepalive_count > 0) {
    (void)::setsockopt(c.fd, IPPROTO_TCP, TCP_KEEPCNT, &_opts.keepalive_count, sizeof(int));
  }
  if (_opts.so_rcvbuf > 0) {
    (void)::setsockopt(c.fd, SOL_SOCKET, SO_RCVBUF, &_opts.so_rcvbuf, sizeof(int));
  }
  if (_opts.so_sndbuf > 0) {
    (void)::setsockopt(c.fd, SOL_SOCKET, SO_SNDBUF, &_opts.so_sndbuf, sizeof(int));
  }
  if (_opts.busy_poll_us > 0) {
    (void)::setsockopt(c.fd, SOL_SOCKET, SO_BUSY_POLL, &_opts.busy_poll_us, sizeof(int));
  }
  if (_opts.tcp_user_timeout_ms > 0) {
    (void)::setsockopt(
      c.fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &_opts.tcp_user_timeout_ms, sizeof(unsigned));
  }
  ++_ctr.connects;
  c.kind = connection::conn_kind::plain;
  auto* entry =
    acquire_sqe(staged_entry::kind::primary, index, make_slot_tag(kind_primary, index, c.gen));
  if (entry == nullptr) {
    if (c.has_request) {
      finish(index, _ring_fault_ec);
    } else {
      close(index);
      c.ph  = connection::phase::idle;
      c.cur = op::none;
      c.connect_deadline.reset();
    }
    return;
  }
  io_uring_prep_connect(entry, c.fd, reinterpret_cast<sockaddr*>(&c.addr), c.addr_len);
  c.cur = op::connect;
  c.ph  = connection::phase::connecting;
}

void uring_transport::on_connected(std::size_t index)
{
  auto& c            = *_slots[index];
  mtu_probe_fn fn    = g_mtu_probe.load(std::memory_order_relaxed);
  mtu_sample const s = fn != nullptr ? fn(c.fd) : mtu_probe(c.fd);
  if (s.ok && s.mss > 0) {
    auto const mss = static_cast<std::uint64_t>(s.mss);
    _ctr.mss_min   = _ctr.mss_min == 0 ? mss : std::min(_ctr.mss_min, mss);
    _ctr.mss_max   = std::max(_ctr.mss_max, mss);
    if (_opts.min_mtu > 0) {
      auto const now       = clock_type::now();
      auto const threshold = effective_min_mtu_threshold(_opts.min_mtu);
      if (effective_mtu(s) < threshold) {
        if (mtu_in_cooldown(c.origin, now)) {
          ++_ctr.mtu_fallbacks;
        } else if (c.mtu_rejects < _opts.mtu_reject_max_attempts) {
          ++c.mtu_rejects;
          ++_ctr.mtu_rejects;
          close(index);
          start_connect(index);
          return;
        } else {
          ++_ctr.mtu_fallbacks;
          note_mtu_fallback(c.origin, now);
        }
      } else {
        note_mtu_jumbo(c.origin, now);
      }
    }
  }
  if (!c.remote.tls) {
    established_now(index);
    return;
  }
  if (!_services.tls) {
    finish(index, make_error_code(errc::not_supported));
    return;
  }
  std::error_code ec;
  c.session =
    _services.tls->new_session(c.fd, tls::server_identity{c.remote.host, c.remote.port}, ec);
  if (!c.session) {
    finish(index,
           ec ? tls_support::handshake_error(ec) : make_error_code(errc::tls_handshake_failed));
    return;
  }
  c.ph = connection::phase::handshaking;
  handshake(index);
}

void uring_transport::handshake(std::size_t index)
{
  auto& c = *_slots[index];
  std::error_code ec;
  auto const st = tls_support::handshake(*c.session, ec);
  if (st == tls::handshake_status::done) {
    ++_ctr.handshakes;
    auto r = tls_support::finish(
      c.fd, *c.session, *_services.tls, _opts.user_space, c.remote.host, c.remote.port);
    if (r.path == tls_path::ktls) {
      c.kind  = connection::conn_kind::ktls;
      c.rekey = r.rekey;
      ++_ctr.ktls_sessions;
    } else if (r.path == tls_path::user_space) {
      c.kind   = connection::conn_kind::user;
      c.stream = r.stream;
      ++_ctr.userspace_tls_sessions;
      if (r.fallback) { ++_ctr.ktls_fallbacks; }
    } else {
      if (r.stream != nullptr) { tls_stream::destroy(r.stream); }
      finish(index, r.ec ? r.ec : make_error_code(errc::tls_handshake_failed));
      return;
    }
    established_now(index);
    return;
  }
  if (st == tls::handshake_status::failed) {
    finish(index, tls_support::handshake_error(ec));
    return;
  }
  auto* entry =
    acquire_sqe(staged_entry::kind::primary, index, make_slot_tag(kind_primary, index, c.gen));
  if (entry == nullptr) {
    if (c.has_request) {
      finish(index, _ring_fault_ec);
    } else {
      close(index);
      c.ph  = connection::phase::idle;
      c.cur = op::none;
      c.connect_deadline.reset();
    }
    return;
  }
  io_uring_prep_poll_add(entry, c.fd, st == tls::handshake_status::want_read ? POLLIN : POLLOUT);
  c.cur = op::handshake;
}

void uring_transport::established_now(std::size_t index)
{
  auto& c       = *_slots[index];
  c.established = true;
  c.idle_since  = clock_type::now();
  c.connect_deadline.reset();
  if (c.has_request) {
    start_exchange(index);
  } else {
    c.ph = connection::phase::idle;
  }
}

void uring_transport::start_exchange(std::size_t index)
{
  auto& c = *_slots[index];
  c.connect_deadline.reset();
  c.ph          = connection::phase::sending;
  c.progress    = 0;
  c.stall_on    = c.x.stall_bytes_per_s > 0 && c.x.stall_time.count() > 0;
  c.stall_start = clock_type::now();
  c.stall_base  = 0;
  c.head_done   = false;
  c.body_done   = false;
  c.control_run = 0;
  c.bmode       = connection::body_mode::none;
  c.meta        = http::response_meta{};
  http::parse_options popts{};
  popts.header_limit =
    static_cast<std::uint32_t>(std::min<std::size_t>(64 * KiB, _opts.receive_buffer_bytes));
  popts.head_request  = c.x.method == http::method::head;
  popts.expected_etag = c.x.expected_etag;
  c.parser.reset(popts, c.x.suffix_bytes != 0U);
  c.chunked.reset();
  c.sbeg = 0;
  c.slen = 0;
  if (c.scratch.size() != _opts.receive_buffer_bytes) {
    c.scratch.resize(_opts.receive_buffer_bytes);
  }

  if (c.head.size() != head_bytes) { c.head.resize(head_bytes); }
  http::request_head h{std::span<char>{c.head.data(), c.head.size()}};
  std::string_view host = c.remote.authority;
  for (auto const& [name, value] : c.x.headers) {
    if (is_host_field(name)) { host = trim_ows(value); }
  }
  h.start(c.x.method, c.remote.target).host(host);
  for (auto const& [name, value] : c.x.headers) {
    if (!is_host_field(name)) { h.field(name, value); }
  }
  if (c.x.range) {
    h.range(c.x.range->first, c.x.range->second);
  } else if (c.x.suffix_bytes > 0) {
    h.field("Range", "bytes=-" + std::to_string(c.x.suffix_bytes));
  }
  if (!c.x.if_match.empty()) { h.field("If-Match", c.x.if_match); }
  if (c.x.has_body) {
    h.content_length(c.x.body_length);
    if (!c.account_body(c.x.body) || (!c.x.body_next && c.x.body_length != 0)) {
      finish(index, make_error_code(errc::invalid_argument));
      return;
    }
    if (c.x.expect_continue) { h.expect_100_continue(); }
  }
  auto const text = h.finish();
  if (h.overflow() || text.empty()) {
    finish(index, make_error_code(errc::invalid_argument));
    return;
  }
  c.tx.clear();
  c.tx_idx = 0;
  c.tx.push_back(iovec{const_cast<char*>(text.data()), text.size()});
  c.body_held = c.x.has_body && c.x.expect_continue;
  if (c.x.has_body && !c.body_held) { c.tx.insert(c.tx.end(), c.x.body.begin(), c.x.body.end()); }
  send(index);
}

void uring_transport::send(std::size_t index)
{
  auto& c = *_slots[index];
  if (c.kind == connection::conn_kind::ktls && c.reply.owed) {
    switch (c.reply.flush(c.fd, c.rekey, &tls::ktls::flush_reply)) {
      case ktls_reply::step::done: break;
      case ktls_reply::step::wait_writable: {
        auto* entry = acquire_sqe(
          staged_entry::kind::primary, index, make_slot_tag(kind_primary, index, c.gen));
        if (entry == nullptr) {
          if (c.has_request) { finish(index, _ring_fault_ec); }
          return;
        }
        io_uring_prep_poll_add(entry, c.fd, POLLOUT);
        c.cur = op::writable;
        return;
      }
      case ktls_reply::step::failed:
        finish(index, make_error_code(errc::tls_protocol_error));
        return;
    }
  }

  while (c.tx_idx < c.tx.size() && c.tx[c.tx_idx].iov_len == 0) {
    ++c.tx_idx;
  }
  if (c.tx_idx == c.tx.size() && !c.body_held && c.x.has_body && c.x.body_next) {
    std::span<iovec const> next;
    try {
      next = c.x.body_next();
    } catch (std::bad_alloc const&) {
      throw;
    } catch (...) {
      finish(index, make_error_code(errc::unhandled_exception));
      return;
    }
    auto const before = c.x.body_length;
    if (!c.account_body(next) || (next.empty() ? before != 0 : before == c.x.body_length)) {
      finish(index, make_error_code(errc::invalid_argument));
      return;
    }
    c.tx.assign(next.begin(), next.end());
    c.tx_idx = 0;
    while (c.tx_idx < c.tx.size() && c.tx[c.tx_idx].iov_len == 0) {
      ++c.tx_idx;
    }
  }
  if (c.tx_idx == c.tx.size()) {
    c.ph = connection::phase::head;
    receive(index);
    return;
  }
  auto const window = std::span<iovec const>{c.tx.data() + c.tx_idx,
                                             std::min(c.tx.size() - c.tx_idx, max_send_iovecs)};
  auto* entry =
    acquire_sqe(staged_entry::kind::primary, index, make_slot_tag(kind_primary, index, c.gen));
  if (entry == nullptr) {
    if (c.has_request) { finish(index, _ring_fault_ec); }
    return;
  }
  if (c.kind == connection::conn_kind::user) {
    c.stream->prep_send(entry, window);
  } else if (window.size() == 1) {
    io_uring_prep_send(entry, c.fd, window[0].iov_base, window[0].iov_len, send_msg_flags);
  } else {
    c.txmsg            = msghdr{};
    c.txmsg.msg_iov    = const_cast<iovec*>(window.data());
    c.txmsg.msg_iovlen = window.size();
    io_uring_prep_sendmsg(entry, c.fd, &c.txmsg, static_cast<unsigned>(send_msg_flags));
  }
  c.cur = op::send;
  ++_ctr.sends;
}

void uring_transport::on_sent(std::size_t index, std::size_t bytes)
{
  auto& c = *_slots[index];
  _ctr.bytes_sent += bytes;
  c.bytes_carried += bytes;
  while (bytes > 0 && c.tx_idx < c.tx.size()) {
    auto& v      = c.tx[c.tx_idx];
    auto const n = std::min(bytes, v.iov_len);
    v.iov_base   = static_cast<char*>(v.iov_base) + n;
    v.iov_len -= n;
    bytes -= n;
    if (v.iov_len == 0) { ++c.tx_idx; }
  }
  send(index);
}

void uring_transport::continue_body(std::size_t index)
{
  auto& c     = *_slots[index];
  c.body_held = false;
  c.tx.clear();
  c.tx_idx = 0;
  c.tx.insert(c.tx.end(), c.x.body.begin(), c.x.body.end());
  c.ph = connection::phase::sending;
  send(index);
}

void uring_transport::receive(std::size_t index)
{
  auto& c = *_slots[index];
  c.rx_iov.clear();
  bool const direct = c.ph == connection::phase::body && c.bmode == connection::body_mode::sink &&
                      c.parser.body_remaining() > 0;
  if (direct) {
    auto const cap = std::min<std::uint64_t>(c.parser.body_remaining(), _opts.receive_buffer_bytes);
    c.rx_iov.resize(_opts.max_recv_iovecs);
    auto const w = c.sink.window(c.rx_iov, cap);
    c.rx_iov.resize(w.size());
  }
  c.direct = !c.rx_iov.empty();
  if (!c.direct) {
    if (c.sbeg == c.slen) {
      c.sbeg = 0;
      c.slen = 0;
    } else if (c.sbeg > 0) {
      std::memmove(c.scratch.data(), c.scratch.data() + c.sbeg, c.slen - c.sbeg);
      c.slen -= c.sbeg;
      c.sbeg = 0;
    }
    c.rx_iov.push_back(iovec{c.scratch.data() + c.slen, c.scratch.size() - c.slen});
  }
  auto* entry =
    acquire_sqe(staged_entry::kind::primary, index, make_slot_tag(kind_primary, index, c.gen));
  if (entry == nullptr) {
    if (c.has_request) { finish(index, _ring_fault_ec); }
    return;
  }
  c.cur = op::recv;
  switch (c.kind) {
    case connection::conn_kind::user:
      if (c.direct) {
        c.stream->prep_recv(entry, c.rx_iov);
      } else {
        c.stream->prep_recv_header(
          entry,
          std::span<char>{static_cast<char*>(c.rx_iov[0].iov_base), c.rx_iov[0].iov_len},
          c.ph == connection::phase::head && c.slen == 0);
      }
      return;
    case connection::conn_kind::ktls:
    case connection::conn_kind::plain:
    case connection::conn_kind::none: break;
  }
  int const flags = c.direct && _opts.recv_waitall ? MSG_WAITALL : 0;
  if (c.rx_iov.size() == 1) {
    io_uring_prep_recv(entry, c.fd, c.rx_iov[0].iov_base, c.rx_iov[0].iov_len, flags);
  } else {
    c.rxmsg            = msghdr{};
    c.rxmsg.msg_iov    = c.rx_iov.data();
    c.rxmsg.msg_iovlen = c.rx_iov.size();
    io_uring_prep_recvmsg(entry, c.fd, &c.rxmsg, static_cast<unsigned>(flags));
  }
  // Software kTLS decrypts in the receiving task: IOSQE_ASYNC moves that work to io-wq for both
  // head (scratch buffer carrying the first receive_buffer_bytes of body) and body receives.
  if (c.kind == connection::conn_kind::ktls && _opts.ktls_recv_async) {
    entry->flags |= IOSQE_ASYNC;
  }
}

void uring_transport::advance(std::size_t index, int res, std::uint32_t flags)
{
  auto& c = *_slots[index];
  switch (c.cur) {
    case op::connect:
      if (res < 0) {
        ++_ctr.connect_failures;
        if (!c.literal && _services.dns != nullptr) {
          _services.dns->bench(c.dns_handle, c.addr, std::chrono::seconds{30}, mono_ns());
        }
        close(index);
        ++c.connect_tries;
        std::size_t const tries =
          c.literal || _services.dns == nullptr
            ? 1
            : std::max<std::size_t>(1, _services.dns->address_count(c.dns_handle));
        if (c.connect_tries < tries) {
          start_connect(index);
        } else {
          finish(index, make_error_code(errc::connect_failed));
        }
        return;
      }
      on_connected(index);
      return;
    case op::handshake:
      if (res < 0) {
        finish(index, sys_error(-res));
        return;
      }
      handshake(index);
      return;
    case op::send: {
      int n = res;
      if (c.kind == connection::conn_kind::user) { n = c.stream->on_send(res); }
      if (n == -EAGAIN || n == -EINTR) {
        send(index);
        return;
      }
      if (n <= 0) {
        finish(index, n == 0 ? make_error_code(errc::io_error) : sys_error(-n));
        return;
      }
      on_sent(index, static_cast<std::size_t>(n));
      return;
    }
    case op::recv:
      (void)flags;
      on_receive(index, res);
      return;
    case op::drain: on_drain(index, res); return;
    case op::writable:
      if (res < 0) {
        finish(index, sys_error(-res));
        return;
      }
      send(index);
      return;
    case op::none: break;
  }
  finish(index, make_error_code(errc::io_error));
}

void uring_transport::on_receive(std::size_t index, int res)
{
  auto& c = *_slots[index];
  ++_ctr.recvs;
  if (c.kind == connection::conn_kind::user) {
    auto const r = c.stream->on_recv(res, 0, c.rx_iov);
    switch (r.kind) {
      case rx_kind::data: on_payload(index, r.bytes); return;
      case rx_kind::again: receive(index); return;
      case rx_kind::eof: on_eof(index); return;
      case rx_kind::control:
      case rx_kind::error: on_recv_error(index, r.err != 0 ? r.err : EPROTO); return;
    }
    return;
  }
  if (res > 0) {
    on_payload(index, static_cast<std::size_t>(res));
    return;
  }
  if (res == 0) {
    on_eof(index);
    return;
  }
  if (res == -EAGAIN || res == -EINTR) {
    receive(index);
    return;
  }
  if (res == -EIO && c.kind == connection::conn_kind::ktls) {
    if (c.drain_buf.empty()) { c.drain_buf.resize(drain_bytes); }
    c.rx_iov.assign(1, iovec{c.drain_buf.data(), c.drain_buf.size()});
    c.cmsg                 = ktls_cmsg_buffer{};
    c.rxmsg                = msghdr{};
    c.rxmsg.msg_iov        = c.rx_iov.data();
    c.rxmsg.msg_iovlen     = 1;
    c.rxmsg.msg_control    = c.cmsg.bytes;
    c.rxmsg.msg_controllen = sizeof(c.cmsg.bytes);
    auto* entry =
      acquire_sqe(staged_entry::kind::primary, index, make_slot_tag(kind_primary, index, c.gen));
    if (entry == nullptr) {
      if (c.has_request) { finish(index, _ring_fault_ec); }
      return;
    }
    io_uring_prep_recvmsg(entry, c.fd, &c.rxmsg, 0);
    if (_opts.ktls_recv_async) { entry->flags |= IOSQE_ASYNC; }
    c.cur = op::drain;
    return;
  }
  on_recv_error(index, -res);
}

void uring_transport::on_drain(std::size_t index, int res)
{
  auto& c        = *_slots[index];
  auto const got = interpret_ktls_recv(res, c.rxmsg);
  if (got.kind == rx_kind::again) {
    receive(index);
    return;
  }
  if (got.kind != rx_kind::control || (c.rxmsg.msg_flags & MSG_EOR) == 0) {
    on_recv_error(index, got.kind == rx_kind::error ? got.err : EPROTO);
    return;
  }
  ++_ctr.control_records;
  if (++c.control_run > max_control_run) {
    on_recv_error(index, EPROTO);
    return;
  }
  std::error_code ec;
  auto const action =
    tls::ktls::on_control_record(c.fd, c.rekey, got.type, {c.drain_buf.data(), got.bytes}, ec);
  switch (action) {
    case tls::ktls::control_action::consumed: receive(index); return;
    case tls::ktls::control_action::reply_owed:
      if (c.reply.flush(c.fd, c.rekey, &tls::ktls::flush_reply) == ktls_reply::step::failed) {
        on_recv_error(index, EPROTO);
      } else {
        receive(index);
      }
      return;
    case tls::ktls::control_action::closed: on_eof(index); return;
    case tls::ktls::control_action::failed: on_recv_error(index, EPROTO); return;
  }
}

void uring_transport::on_recv_error(std::size_t index, int err)
{
  auto& c    = *_slots[index];
  c.no_reuse = true;
  if (c.ph == connection::phase::body && c.bmode == connection::body_mode::error_body) {
    finish(index, {});
    return;
  }
  if (err == EBADMSG || err == EPROTO || err == EKEYEXPIRED) {
    finish(index,
           make_error_code(c.kind == connection::conn_kind::user && err == EBADMSG
                             ? errc::tls_bad_record_mac
                             : errc::tls_protocol_error));
    return;
  }
  finish(index, sys_error(err));
}

void uring_transport::on_eof(std::size_t index)
{
  auto& c    = *_slots[index];
  c.no_reuse = true;
  if (c.ph == connection::phase::body) {
    finish(index,
           c.bmode == connection::body_mode::error_body
             ? std::error_code{}
             : make_error_code(errc::http_length_mismatch));
    return;
  }
  finish(index, make_error_code(errc::io_error));
}

void uring_transport::on_payload(std::size_t index, std::size_t bytes)
{
  auto& c       = *_slots[index];
  c.control_run = 0;
  c.progress += bytes;
  c.bytes_carried += bytes;
  c.res.response_started = true;
  if (c.ph == connection::phase::head) {
    _ctr.recv_scratch_bytes += bytes;
    c.slen += bytes;
    parse_head(index);
    return;
  }
  if (c.direct) {
    _ctr.recv_direct_bytes += bytes;
    c.sink.commit(bytes);
    c.parser.consume_direct(bytes);
    c.res.body_bytes += bytes;
    if (c.parser.done()) {
      c.body_done         = true;
      c.res.body_complete = true;
      finish(index, {});
      return;
    }
    receive(index);
    return;
  }
  _ctr.recv_scratch_bytes += bytes;
  c.slen += bytes;
  deliver_body(index);
}

void uring_transport::parse_head(std::size_t index)
{
  auto& c = *_slots[index];
  std::error_code ec;
  auto const st = c.parse_response_head(ec);
  if (st == http::parse_status::error) {
    finish(index, ec ? ec : make_error_code(errc::http_bad_message));
    return;
  }
  if (st == http::parse_status::need_more) {
    if (c.body_held && c.parser.continue_received()) {
      continue_body(index);
      return;
    }
    if (c.sbeg == 0 && c.slen == c.scratch.size()) {
      c.no_reuse = true;
      finish(index, make_error_code(errc::http_header_too_large));
      return;
    }
    receive(index);
    return;
  }
  c.head_done = true;
  if (c.body_held) {
    c.body_held = false;
    c.no_reuse  = true;
  }
  auto const status  = c.meta.status;
  bool const accept  = c.x.accept_status == 0 ? status / 100 == 2 : status == c.x.accept_status;
  auto const framing = c.meta.body;
  if (framing != http::framing::none && c.unsupported_framing(accept)) {
    c.no_reuse = true;
    finish(index, make_error_code(errc::http_unsupported_framing));
    return;
  }
  if (c.head_rejects_body(accept)) {
    c.no_reuse = true;
    finish(index, {});
    return;
  }
  if (framing == http::framing::none || c.parser.done()) {
    c.bmode     = connection::body_mode::none;
    c.body_done = true;
    if (accept) { c.res.body_complete = true; }
    if (c.sbeg != c.slen) { c.no_reuse = true; }
    finish(index, {});
    return;
  }
  if (accept) {
    c.bmode = c.x.target == body_target::sink     ? connection::body_mode::sink
              : c.x.target == body_target::buffer ? connection::body_mode::buffer
                                                  : connection::body_mode::discard;
    if (c.bmode == connection::body_mode::sink) {
      if (framing != http::framing::length) {
        c.no_reuse = true;
        finish(index, make_error_code(errc::http_unsupported_framing));
        return;
      }
      c.sink = http::iovec_sink{c.x.sink};
      if (c.sink.init(c.meta.content_length)) {
        c.no_reuse = true;
        finish(index, {});
        return;
      }
    }
  } else {
    if (framing != http::framing::length || c.meta.content_length.value_or(0) > max_drained_body) {
      c.no_reuse = true;
      finish(index, {});
      return;
    }
    c.bmode = connection::body_mode::error_body;
  }
  c.ph = connection::phase::body;
  deliver_body(index);
}

void uring_transport::deliver_body(std::size_t index)
{
  auto& c                 = *_slots[index];
  char const* data        = c.scratch.data() + c.sbeg;
  std::size_t const bytes = c.slen - c.sbeg;
  auto keep               = [&](char const* p, std::size_t n) {
    if (c.bmode == connection::body_mode::sink) {
      c.sink.copy_in({p, n});
      c.res.body_bytes += n;
      return;
    }
    if (c.bmode == connection::body_mode::discard) { return; }
    std::size_t const limit =
      c.bmode == connection::body_mode::error_body ? max_drained_body : c.x.buffer_limit;
    auto const room = limit > c.res.body.size() ? limit - c.res.body.size() : 0;
    auto const take = std::min(room, n);
    c.res.body.insert(c.res.body.end(), p, p + take);
    if (c.bmode != connection::body_mode::error_body) {
      c.res.body_bytes += take;
      if (take < n) { c.res.truncated = true; }
    }
  };
  std::size_t used = bytes;
  switch (c.meta.body) {
    case http::framing::length: {
      auto const take =
        static_cast<std::size_t>(std::min<std::uint64_t>(bytes, c.parser.body_remaining()));
      keep(data, take);
      c.parser.consume_direct(take);
      if (take < bytes) { c.no_reuse = true; }
      if (c.parser.done()) { c.body_done = true; }
      used = bytes;
      break;
    }
    case http::framing::chunked: {
      std::error_code ec;
      auto const st = c.chunked.feed(
        std::span<char const>{data, bytes},
        used,
        [&](std::span<char const> d) { keep(d.data(), d.size()); },
        ec);
      if (st == http::parse_status::error) {
        c.no_reuse = true;
        finish(index, ec ? ec : make_error_code(errc::http_bad_message));
        return;
      }
      if (st == http::parse_status::ok) {
        c.body_done = true;
        if (used < bytes) { c.no_reuse = true; }
        used = bytes;
      } else if (used == 0 && c.sbeg == 0 && c.slen == c.scratch.size()) {
        c.no_reuse = true;
        finish(index, make_error_code(errc::http_bad_message));
        return;
      }
      break;
    }
    case http::framing::until_eof: break;
    case http::framing::none: c.body_done = true; break;
  }
  c.sbeg += used;
  if (c.res.truncated) {
    c.no_reuse = true;
    finish(index, {});
    return;
  }
  if (c.body_done) {
    if (c.bmode != connection::body_mode::error_body) { c.res.body_complete = true; }
    finish(index, {});
    return;
  }
  receive(index);
}

bool uring_transport::reusable(std::size_t index)
{
  auto& c = *_slots[index];
  if (!c.established || c.no_reuse || !c.head_done || !c.body_done || !c.meta.keep_alive) {
    return false;
  }
  if (_opts.max_connection_bytes != 0 && c.bytes_carried >= _opts.max_connection_bytes) {
    return false;
  }
  if (c.kind == connection::conn_kind::user) {
    return c.stream != nullptr && (c.stream->clean_for_reuse() || c.stream->drain_for_reuse());
  }
  return true;
}

void uring_transport::finish(std::size_t index, std::error_code ec)
{
  auto& c = *_slots[index];
  if (c.primary_state != sqe_state::none || c.cancel_state != sqe_state::none) {
    throw std::logic_error("uring_transport: completing slot with SQE still active");
  }
  bool const socket_failure =
    ec == make_error_code(errc::io_error) ||
    (ec.category() == std::system_category() &&
     (ec.value() == ECONNRESET || ec.value() == ECONNABORTED || ec.value() == ENOTCONN ||
      ec.value() == EPIPE || ec.value() == ETIMEDOUT || ec.value() == ESHUTDOWN ||
      ec.value() == ENETRESET));
  std::error_code stale_cause{};
  if (socket_failure && !c.canceling && !_ring_faulted && c.reused && !c.res.response_started) {
    ++_ctr.stale_failures;
    stale_cause = ec;
    ec          = make_error_code(errc::stale_connection);
  }
  if (ec) { ++_ctr.errors; }
  if (ec || !reusable(index)) { close(index); }
  c.gen        = static_cast<std::uint32_t>((c.gen + 1U) & tag_gen_mask);
  c.idle_since = clock_type::now();
  c.connect_deadline.reset();
  c.exchange_deadline.reset();
  c.stall_on                = false;
  c.canceling               = false;
  c.abort_requested         = false;
  c.completed_before_cancel = false;
  c.cancel_ec.clear();
  c.primary_error.clear();
  c.ph                       = connection::phase::idle;
  c.cur                      = op::none;
  bool const had_req         = std::exchange(c.has_request, false);
  auto out_res               = std::move(c.res);
  auto out_meta              = c.meta;
  auto const out_parse_error = c.parser.last_error();
  c.parser.reset();
  c.res  = exchange_result{};
  c.meta = http::response_meta{};
  c.x    = exchange{};
  c.tx.clear();
  c.rx_iov.clear();
  c.sink = http::iovec_sink{};
  if (had_req) {
    out_res.ec          = ec;
    out_res.stale_cause = stale_cause;
    out_res.parse_error = out_parse_error;
    out_res.meta        = out_meta;
    out_res.reused      = c.reused;
    _completed.push_back(completion{index, std::move(out_res)});
  }
}

}  // namespace kvikio::experimental::detail::net
