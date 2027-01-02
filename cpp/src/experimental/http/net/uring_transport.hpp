/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file uring_transport.hpp
 * @brief Worker-confined io_uring HTTP/1.1 transport wired to KvikIO's TLS layer and zero-
 *        allocation HTTP codec.
 *
 * Key invariants:
 * - Ring setup directly invokes `io_uring_queue_init_params(...)` and probes the ring (and
 *   `watch_fd` multishot poll when configured at construction); any unsupported ring flag or
 *   startup failure propagates the raw kernel errno as `std::system_error` with full rollback.
 * - Three-state SQE tracking (`none`, `staged`, `in_kernel`) per slot primary SQE, cancel SQE,
 *   and `watch_fd`: unsubmitted `staged` entries are revoked in place with zero ghost waits;
 *   non-SQPOLL partial submits promote only the kernel-accepted prefix (via `sq.khead` delta);
 *   SQPOLL promotes all published SQEs to `in_kernel` before fault isolation; fault drain never
 *   issues a second `io_uring_submit`.
 * - Dual-CQE reaping under cancellation: a slot is never completed, closed, or reused until all
 *   in-kernel primary and cancel CQEs are reaped; independent I/O errors take precedence over
 *   cancellation regardless of CQE arrival order; an aborted slot never advances to subsequent
 *   protocol stages (e.g. never sends HTTP after a canceled CONNECT returns 0).
 * - Microsecond-precision `wait(std::chrono::microseconds)` and `timeout_us()`.
 * - Permanent negative `watch_fd` multishot poll errors disable re-arming and enter fault
 *   isolation rather than spinning.
 */

#include <liburing.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/uio.h>

#ifdef BLOCK_SIZE
#undef BLOCK_SIZE
#endif

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "experimental/http/codec/chunked_decoder.hpp"
#include "experimental/http/codec/iovec_sink.hpp"
#include "experimental/http/codec/message.hpp"
#include "experimental/http/codec/response_parser.hpp"
#include "experimental/http/net/common.hpp"
#include "experimental/http/net/dns_resolver.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/net/streams.hpp"
#include "experimental/http/tls/ktls.hpp"
#include "experimental/http/tls/tls.hpp"

namespace kvikio::experimental::detail::net {

/// Lifecycle state of one SQE slot (primary, cancel, or watch_fd).
enum class sqe_state : std::uint8_t {
  none,       ///< no SQE staged or in kernel
  staged,     ///< acquired in userspace SQ ring; not yet proven accepted by kernel
  in_kernel,  ///< accepted by kernel (or published to SQPOLL); must reap CQE before reuse
};

/// Parsed absolute `http://` or `https://` URL for `uring_transport`.
struct url_parts {
  bool tls{true};
  bool is_ipv6{false};
  std::string host;  ///< without IPv6 brackets (canonical lowercase / inet_ntop form)
  std::uint16_t port{443};
  /// Verbatim URL authority (`Host` header default so presigned URLs keep exact spelling).
  std::string authority;
  std::string target;  ///< path and optional `?query`, never empty

  /// Connection pool origin key preserving IPv6 brackets (`https://[::1]:8443`).
  [[nodiscard]] std::string origin() const;
};

/// Strict RFC 3986 `http(s)://` URL parser.
/// @throws std::invalid_argument on userinfo, empty host/port, out-of-range port, malformed IPv6,
///         or any ASCII control character (`0x00-0x1F`, `0x7F`).
[[nodiscard]] url_parts parse_url(std::string_view url);

/// Connected socket MSS / TCP option sample for MTU filtering.
struct mtu_sample {
  bool ok{false};
  int mss{0};
  bool timestamps{false};
  bool ipv6{false};
};

/// Effective path MTU from `mtu_sample`: MSS + 40 (IPv4) / 60 (IPv6) + 12 if TCP timestamps.
[[nodiscard]] constexpr std::size_t effective_mtu(mtu_sample const& s) noexcept
{
  if (!s.ok || s.mss <= 0) { return 0; }
  return static_cast<std::size_t>(s.mss) + (s.ipv6 ? 60U : 40U) + (s.timestamps ? 12U : 0U);
}

/// Effective MTU comparison floor accounting for Linux 4-byte `TCP_MAXSEG` alignment on jumbo NICs
/// (e.g. AWS ENA MTU 9001 negotiates MSS 8948 + 40 + 12 = 9000). Preserves thresholds near
/// standard 1500 B Ethernet so `min_mtu = 1501` still rejects 1500 B frames.
[[nodiscard]] constexpr std::size_t effective_min_mtu_threshold(std::size_t min_mtu) noexcept
{
  constexpr std::size_t k_standard_ethernet_mtu = 1500U;
  auto const aligned                            = min_mtu & ~std::size_t{3U};
  return aligned > k_standard_ethernet_mtu ? aligned : min_mtu;
}

/// Probe `TCP_MAXSEG` and `TCP_INFO` of connected socket @p fd.
[[nodiscard]] mtu_sample mtu_probe(int fd) noexcept;

/// TESTING ONLY: override `mtu_probe` process-wide (`nullptr` restores real socket probe).
using mtu_probe_fn = mtu_sample (*)(int fd) noexcept;
void set_mtu_probe_for_testing(mtu_probe_fn fn) noexcept;

/// Owed TLS 1.3 KeyUpdate reply state for a kTLS connection (RFC 8446 §4.6.3).
struct ktls_reply {
  using flush_fn = std::error_code (*)(int fd, tls::ktls::rekey_state* state) noexcept;
  enum class step : std::uint8_t {
    done,
    wait_writable,
    failed,
  };

  bool owed{false};

  step flush(int fd, tls::ktls::rekey_state* state, flush_fn fn) noexcept
  {
    owed          = true;
    auto const ec = fn(fd, state);
    if (!ec) {
      owed = false;
      return step::done;
    }
    if (ec == std::errc::operation_would_block || ec == std::errc::resource_unavailable_try_again) {
      return step::wait_writable;
    }
    return step::failed;
  }
};

/// Static configuration of one `uring_transport`.
struct transport_options {
  std::size_t max_connections{64};
  std::size_t queue_depth{1024};
  std::size_t receive_buffer_bytes{256 * KiB};
  std::size_t max_recv_iovecs{64};
  bool recv_waitall{false};
  bool sqpoll{false};
  bool single_issuer{false};
  bool defer_taskrun{false};
  bool register_ring_fd{true};
  unsigned iowq_max_unbound{0};
  unsigned iowq_max_bound{0};
  std::vector<int> iowq_cpus;
  /// `URING` wait mode: leave SQEs staged for `wait()` to flush in one syscall.
  bool defer_flush{false};
  /// Optional wake fd (`eventfd`) to arm and probe via `IORING_POLL_ADD_MULTI` in constructor.
  int watch_fd{-1};

  int keepalive_idle_s{60};
  int keepalive_interval_s{60};
  int keepalive_count{0};
  int so_rcvbuf{0};
  int so_sndbuf{0};
  int busy_poll_us{0};
  unsigned tcp_user_timeout_ms{0};
  bool close_with_rst{true};
  std::size_t min_mtu{0};
  unsigned mtu_reject_max_attempts{8};
  std::chrono::milliseconds connect_timeout{3000};
  std::chrono::milliseconds conn_max_age{20'000};  ///< idle cutoff; 0 = disabled
  std::uint64_t max_connection_bytes{0};           ///< retire connection after N bytes; 0 = off
  bool ktls_recv_async{false};
  stream_options user_space{};
};

/// Pre-initialized context-wide services passed into `uring_transport` (no lazy init).
struct transport_services {
  dns_resolver* dns{nullptr};
  std::shared_ptr<tls::provider const> tls;
};

/// Destination mode for an accepted response body.
enum class body_target : std::uint8_t {
  sink,     ///< direct into caller iovecs (Content-Length framed bodies only)
  buffer,   ///< into `exchange_result::body`, up to `buffer_limit` bytes
  discard,  ///< drain and drop while keeping the connection alive
};

/// One HTTP/1.1 request exchange.
struct exchange {
  http::method method{http::method::get};
  std::string url;
  std::vector<std::pair<std::string, std::string>> headers;
  std::optional<std::pair<std::uint64_t, std::uint64_t>> range;
  /// Optional expected object total size for early head-phase range/version rejection.
  std::optional<std::uint64_t> expected_total_size;
  std::uint64_t suffix_bytes{0};
  std::string if_match;
  /// Optional expected ETag for zero-allocation in-place comparison during response parsing.
  std::string expected_etag;
  /// Capture the full untruncated `ETag` into `exchange_result::full_etag`.
  bool capture_full_etag{false};

  bool has_body{false};
  std::uint64_t body_length{0};
  std::vector<iovec> body;
  std::function<std::span<iovec const>()> body_next;
  bool expect_continue{false};

  body_target target{body_target::discard};
  std::span<iovec const> sink;
  std::size_t buffer_limit{0};
  std::uint16_t accept_status{0};
  bool require_length{false};

  bool fresh_connection{false};
  std::chrono::milliseconds timeout{0};
  std::uint64_t stall_bytes_per_s{0};
  std::chrono::seconds stall_time{0};
};

/// Outcome of one completed exchange.
struct exchange_result {
  std::error_code ec;
  /// Original socket error before `finish()` reclassified a pre-first-byte failure on a reused
  /// connection as `errc::stale_connection` (empty otherwise).
  std::error_code stale_cause;
  http::parse_error parse_error{http::parse_error::none};
  http::response_meta meta{};
  std::string full_etag;
  std::uint64_t body_bytes{0};
  bool body_complete{false};
  bool truncated{false};
  bool reused{false};
  bool response_started{false};
  std::vector<char> body;
};

/// Cumulative transport counters.
struct transport_counters {
  std::uint64_t requests{0};
  std::uint64_t connects{0};
  std::uint64_t connect_failures{0};
  std::uint64_t handshakes{0};
  std::uint64_t ktls_sessions{0};
  std::uint64_t userspace_tls_sessions{0};
  std::uint64_t ktls_fallbacks{0};
  std::uint64_t reused{0};
  std::uint64_t closed{0};
  std::uint64_t idle_closes{0};
  std::uint64_t dead_closes{0};
  std::uint64_t stale_failures{0};
  std::uint64_t sends{0};
  std::uint64_t recvs{0};
  std::uint64_t bytes_sent{0};
  std::uint64_t recv_direct_bytes{0};
  std::uint64_t recv_scratch_bytes{0};
  std::uint64_t timeouts{0};
  std::uint64_t stalls{0};
  std::uint64_t errors{0};
  std::uint64_t control_records{0};
  std::uint64_t mtu_rejects{0};
  std::uint64_t mtu_fallbacks{0};
  std::uint64_t mss_min{0};
  std::uint64_t mss_max{0};
};

class uring_transport {
 public:
  struct completion {
    std::size_t slot;
    exchange_result result;
  };

  /// TESTING ONLY: intercept ring submissions (`flush` / `wait`).
  using submit_hook_fn = int (*)(io_uring* ring,
                                 std::size_t pending_staged,
                                 bool is_sqpoll) noexcept;

  struct slot_tags {
    std::uint64_t primary{0};
    std::uint64_t cancel{0};
  };

  /// Construct the io_uring ring (and probe `opts.watch_fd` if `>= 0`).
  /// @throws std::invalid_argument if `max_connections == 0`, `receive_buffer_bytes == 0`, or
  ///         `max_connections` / `queue_depth` overflows.
  /// @throws std::system_error with exact kernel errno on ring init, probe, or `watch_fd` failure.
  uring_transport(transport_options opts, transport_services services);
  ~uring_transport();

  uring_transport(uring_transport const&)            = delete;
  uring_transport& operator=(uring_transport const&) = delete;

  [[nodiscard]] std::size_t slots() const noexcept { return _slots.size(); }
  [[nodiscard]] int completion_fd() const noexcept { return _ring.ring_fd; }
  /// Microseconds until the earliest deadline / stall check (`-1us` = none, `0us` = act now).
  [[nodiscard]] std::chrono::microseconds timeout_us() const noexcept;
  /// Milliseconds until the earliest deadline / stall check (`-1` = none, `0` = act now).
  [[nodiscard]] int timeout_ms() const noexcept;

  /// Start @p x on idle slot @p slot.
  void submit(std::size_t slot, exchange x);
  /// True while @p slot holds an active exchange or any staged/in-kernel SQE.
  [[nodiscard]] bool busy(std::size_t slot) const noexcept;
  /// True while @p slot holds an established keep-alive connection.
  [[nodiscard]] bool established(std::size_t slot) const noexcept;
  /// True when @p slot holds an established connection that has been idle at least half of
  /// `conn_max_age` (candidate for proactive refresh during `warmup()`).
  [[nodiscard]] bool connection_aging(std::size_t slot,
                                      std::chrono::steady_clock::time_point now) const noexcept;
  /// Connect (TCP + TLS) idle unconnected slots to the origin of @p url.
  void warmup(std::string const& url);
  /// Close the idle connection of @p slot immediately (no-op while busy).
  void close_idle(std::size_t slot) noexcept;
  /// Request cancellation of @p slot's in-flight exchange (default: `operation_canceled`).
  /// Immediately revokes a `staged` primary SQE; for `in_kernel` SQEs, stages an async cancel
  /// and waits until all in-kernel CQEs are reaped, preserving independent I/O errors over cancel.
  void abort(
    std::size_t slot,
    std::error_code cancel_ec = std::make_error_code(std::errc::operation_canceled)) noexcept;
  /// Abort every busy slot.
  void abort_all(
    std::error_code cancel_ec = std::make_error_code(std::errc::operation_canceled)) noexcept;
  [[nodiscard]] std::chrono::steady_clock::time_point idle_since(std::size_t slot) const noexcept;

  /// Submit staged SQEs to the kernel. Enters T1 fault isolation on fatal submit error.
  void flush() noexcept;
  /// Reap CQEs, advance connections, enforce deadlines, and flush (unless `defer_flush` or
  /// faulted). Returned vector remains valid until the next `poll()`.
  std::vector<completion>& poll();

  /// Submit staged SQEs (when healthy) and wait up to @p timeout (`< 0` = forever, `0` = no wait)
  /// with full microsecond precision. Under fault isolation performs zero-submit CQE waiting only.
  void wait(std::chrono::microseconds timeout) noexcept;
  /// Arm, submit, and probe multishot `POLLIN` on @p fd.
  /// @throws std::system_error on failure (e.g. `EBADF`, unsupported `IORING_POLL_ADD_MULTI`).
  void watch_fd(int fd);
  /// Whether a watched fd became readable since the last call.
  [[nodiscard]] bool take_watch_events() noexcept;

  /// Fault isolation status (T1).
  [[nodiscard]] bool ring_faulted() const noexcept { return _ring_faulted; }
  [[nodiscard]] std::error_code ring_fault_error() const noexcept { return _ring_fault_ec; }
  [[nodiscard]] bool watch_failed() const noexcept { return _watch_failed; }
  [[nodiscard]] std::error_code watch_error() const noexcept { return _watch_error; }

  /// SQE 3-state observability.
  [[nodiscard]] std::size_t staged_count() const noexcept;
  [[nodiscard]] std::size_t in_kernel_count() const noexcept;
  [[nodiscard]] sqe_state primary_sqe_state(std::size_t slot) const noexcept;
  [[nodiscard]] sqe_state cancel_sqe_state(std::size_t slot) const noexcept;

  /// Cancel and reap every in-kernel operation, close every connection, and exit the ring.
  void shutdown() noexcept;

  [[nodiscard]] std::size_t established_count() const noexcept;
  [[nodiscard]] transport_counters const& counters() const noexcept { return _ctr; }

  /// TESTING ONLY hooks.
  void set_submit_hook_for_testing(submit_hook_fn fn) noexcept { _submit_hook = fn; }
  [[nodiscard]] slot_tags slot_tags_for_testing(std::size_t slot) const noexcept;
  [[nodiscard]] std::uint64_t watch_tag_for_testing() const noexcept;
  void dispatch_cqe_for_testing(std::uint64_t user_data, int res, std::uint32_t flags);

 private:
  struct connection;
  enum class op : std::uint8_t;

  struct staged_entry {
    enum class kind : std::uint8_t { primary, cancel, watch };
    kind k{kind::primary};
    std::size_t slot{0};
    io_uring_sqe* sqe{nullptr};
    bool revoked{false};
  };

  io_uring_sqe* acquire_sqe(staged_entry::kind k, std::size_t slot, std::uint64_t id) noexcept;
  void revoke_staged(staged_entry::kind k, std::size_t slot) noexcept;
  void revoke_all_staged() noexcept;
  void promote_staged(std::size_t count) noexcept;
  void enter_ring_fault(std::error_code ec) noexcept;
  void nudge_in_kernel() noexcept;
  void arm_watch_fd_sqe() noexcept;
  void probe_watch_fd_or_throw();
  void handle_cqe(std::uint64_t id, int result, std::uint32_t flags);
  void handle_watch_cqe(int result, std::uint32_t flags) noexcept;
  void handle_canceled_primary_cqe(std::size_t index, int result, std::uint32_t flags);
  void apply_payload_no_submit(std::size_t index, std::size_t bytes);
  void finalize_canceled(std::size_t index);
  void start_cancel(std::size_t index, std::error_code cancel_ec) noexcept;

  void begin(std::size_t index);
  void start_connect(std::size_t index);
  void open_socket(std::size_t index);
  void on_connected(std::size_t index);
  void handshake(std::size_t index);
  void established_now(std::size_t index);
  void start_exchange(std::size_t index);
  void send(std::size_t index);
  void on_sent(std::size_t index, std::size_t bytes);
  void receive(std::size_t index);
  void on_receive(std::size_t index, int res);
  void on_drain(std::size_t index, int res);
  void on_payload(std::size_t index, std::size_t bytes);
  void on_eof(std::size_t index);
  void on_recv_error(std::size_t index, int err);
  void parse_head(std::size_t index);
  void deliver_body(std::size_t index);
  void continue_body(std::size_t index);
  void advance(std::size_t index, int res, std::uint32_t flags);
  bool reusable(std::size_t index);
  bool healthy_idle(std::size_t index);
  void close(std::size_t index) noexcept;
  void finish(std::size_t index, std::error_code ec);
  void check_deadlines();
  [[nodiscard]] bool any_slot_in_kernel() const noexcept;

  struct mtu_cooldown_entry {
    std::string origin;
    std::chrono::steady_clock::time_point until{};
    bool jumbo_confirmed{false};
    unsigned consecutive_fallbacks{0};
  };
  static constexpr std::size_t k_mtu_cooldown_entries = 16U;
  static constexpr std::chrono::seconds k_mtu_fallback_cooldown{60};
  static constexpr unsigned k_jumbo_reenter_fallbacks = 16U;
  [[nodiscard]] mtu_cooldown_entry* find_or_alloc_mtu_entry(
    std::string_view origin, std::chrono::steady_clock::time_point now) noexcept;
  [[nodiscard]] bool mtu_in_cooldown(std::string_view origin,
                                     std::chrono::steady_clock::time_point now) const noexcept;
  void note_mtu_fallback(std::string_view origin,
                         std::chrono::steady_clock::time_point now) noexcept;
  void note_mtu_jumbo(std::string_view origin, std::chrono::steady_clock::time_point now) noexcept;

  transport_options _opts;
  transport_services _services;
  io_uring _ring{};
  bool _ring_live{false};
  bool _sqpoll{false};
  bool _stopping{false};
  bool _ring_faulted{false};
  std::error_code _ring_fault_ec{};
  int _watch_fd{-1};
  sqe_state _watch_state{sqe_state::none};
  bool _watch_fired{false};
  bool _watch_failed{false};
  std::error_code _watch_error{};
  std::vector<staged_entry> _staged;
  std::size_t _staged_head{0};
  std::vector<std::unique_ptr<connection>> _slots;
  std::vector<completion> _completed;
  std::vector<completion> _returned;
  transport_counters _ctr;
  submit_hook_fn _submit_hook{nullptr};
  std::array<mtu_cooldown_entry, k_mtu_cooldown_entries> _mtu_cooldown{};
  std::size_t _mtu_cooldown_next{0};
};

}  // namespace kvikio::experimental::detail::net
