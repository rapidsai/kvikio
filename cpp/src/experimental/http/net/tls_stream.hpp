/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file tls_stream.hpp
 * @brief User-space TLS I/O shell (`tls_stream`, tier 1 / tier 2) and the transport's post-
 *        handshake TLS seam (`tls_support`).
 */

#include <liburing.h>
#include <sys/socket.h>
#include <sys/uio.h>

#ifdef BLOCK_SIZE
#undef BLOCK_SIZE
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>
#include <system_error>

#include "experimental/http/net/cipher_ring.hpp"
#include "experimental/http/net/common.hpp"
#include "experimental/http/net/streams.hpp"
#include "experimental/http/tls/ktls.hpp"
#include "experimental/http/tls/tls.hpp"

namespace kvikio::experimental::detail::net {

/// Per-connection counters of the user-space TLS stream.
struct tls_stream_counters {
  std::uint64_t recvs{0};                ///< ciphertext RECV CQEs
  std::uint64_t recv_bytes{0};           ///< ciphertext bytes received
  std::uint64_t waitall_recvs{0};        ///< tier 2: bounded MSG_WAITALL receives issued
  std::uint64_t nops{0};                 ///< receives served from buffered state (NOP rule)
  std::uint64_t again{0};                ///< receive CQEs that placed nothing (more needed)
  std::uint64_t sends{0};                ///< ciphertext SEND CQEs
  std::uint64_t send_bytes{0};           ///< ciphertext bytes sent
  std::uint64_t short_sends{0};          ///< SEND CQEs shorter than the ciphertext queued
  std::uint64_t flushes{0};              ///< receive SQEs turned into a FIFO SEND (output owed)
  std::uint64_t flush_waits{0};          ///< NOPs waiting for the pool's SEND before a flush
  std::uint64_t compactions{0};          ///< tier 1: partial records moved to the ring's front
  std::uint64_t idle_drains{0};          ///< idle-connection receives (tickets)
  std::uint64_t key_updates{0};          ///< KeyUpdates received that requested a reply
  std::uint64_t key_update_requests{0};  ///< replies requested from the sealer
  std::uint64_t plaintext_rx{0};         ///< plaintext bytes delivered into receive windows
  std::uint64_t plaintext_tx{0};         ///< plaintext bytes reported as sent
};

/// User-space TLS I/O shell (tier 1 / tier 2) owning a ciphertext receive ring and send FIFO.
class tls_stream {
 public:
  static constexpr std::size_t ring_bytes         = 256 * KiB;
  static constexpr std::size_t tx_bytes           = 64 * KiB;
  static constexpr unsigned tx_batch_records      = 3;
  static constexpr std::size_t tx_batch_plaintext = tx_batch_records * tls::max_record_plaintext;
  static constexpr std::size_t waitall_min        = 32 * KiB;

  [[nodiscard]] static tls_stream* create(int fd,
                                          tls::session& session,
                                          std::unique_ptr<tls::record_opener> opener,
                                          stream_options opts,
                                          std::error_code& ec) noexcept;
  static void destroy(tls_stream* s) noexcept;

  tls_stream(tls_stream const&)            = delete;
  tls_stream& operator=(tls_stream const&) = delete;

  /// TESTING ONLY: force receive tier (-1: follow `stream_options`, 0: tier 1, 1: tier 2).
  static void force_rx_tier_for_testing(int tier) noexcept;
  [[nodiscard]] static int forced_rx_tier() noexcept;

  [[nodiscard]] int fd() const noexcept { return _fd; }
  [[nodiscard]] std::uint64_t bytes_rx() const noexcept { return _ctr.plaintext_rx; }
  [[nodiscard]] tls_stream_counters const& counters() const noexcept { return _ctr; }
  [[nodiscard]] std::size_t buffered_ciphertext() const noexcept { return _rx.size(); }
  [[nodiscard]] std::size_t queued_ciphertext() const noexcept { return _tx.size(); }
  [[nodiscard]] bool record_layer() const noexcept { return _tier2; }

  void prep_send(io_uring_sqe* sqe, std::span<iovec const> tx) noexcept;
  [[nodiscard]] int on_send(int res) noexcept;
  void prep_recv_header(io_uring_sqe* sqe, std::span<char> hb, bool poll_first) noexcept;
  void prep_recv(io_uring_sqe* sqe, std::span<iovec const> rx) noexcept;
  [[nodiscard]] rx_result on_recv(int res, unsigned flags, std::span<iovec const> rx) noexcept;

  [[nodiscard]] bool clean_for_reuse() const noexcept;
  [[nodiscard]] bool drain_for_reuse() noexcept;
  [[nodiscard]] bool peer_closed() const noexcept { return _closed || _peer_eof; }
  [[nodiscard]] bool drain_idle_socket() noexcept;

 private:
  enum class rx_op : std::uint8_t { none, recv, nop, flush };

  tls_stream() noexcept;
  ~tls_stream() = default;

  [[nodiscard]] tls::ciphertext_view buffered() const noexcept;
  void prep_rx(io_uring_sqe* sqe, bool header, bool poll_first) noexcept;
  [[nodiscard]] bool progress_possible() const noexcept;
  [[nodiscard]] rx_result decrypt(std::span<iovec const> rx) noexcept;
  [[nodiscard]] bool request_key_update_reply() noexcept;
  [[nodiscard]] bool consume_control_records() noexcept;
  void prep_ring_recv(io_uring_sqe* sqe) noexcept;
  void seal(std::span<iovec const> tx) noexcept;
  void seal_control() noexcept;
  void tx_sent(std::size_t n) noexcept;

  int _fd{-1};
  tls::record_opener* _opener{nullptr};
  tls::record_sealer* _sealer{nullptr};
  std::unique_ptr<tls::record_opener> _own_opener{};
  bool _tier2{false};
  bool _waitall{false};
  bool _header_phase{false};
  bool _peer_eof{false};
  bool _closed{false};
  bool _broken{false};
  bool _flush_pending{false};
  rx_op _rx_op{rx_op::none};
  int _rx_err{0};
  int _tx_err{0};
  std::uint32_t _tx_inflight{0};
  std::uint32_t _tx_owed{0};
  std::uint64_t _tx_enq{0};
  std::uint64_t _tx_sent_total{0};
  std::uint64_t _tx_mark{0};
  tls_stream_counters _ctr{};
  std::uint64_t _rx_window{0};
  msghdr _rx_msg{};
  std::array<iovec, 2> _rx_iov{};
  cipher_ring<ring_bytes> _rx;
  cipher_ring<tx_bytes> _tx;
};

/// How a finished TLS handshake continues (`tls_support::finish`).
enum class tls_path : std::uint8_t {
  fail,
  ktls,
  user_space,
};

/// Post-handshake TLS seam: non-blocking handshake step, kTLS installation, and fallback selection.
struct tls_support {
  using stream = tls_stream;

  struct setup_result {
    tls_path path{tls_path::fail};
    tls::session_info info{};
    bool ktls_rx{false};
    bool ktls_tx{false};
    bool no_pad{false};
    bool user_space{false};
    bool fallback{false};
    bool record_layer{false};
    tls_stream* stream{nullptr};
    tls::ktls::rekey_state* rekey{nullptr};
    std::error_code ec{};
  };

  using install_fn = tls::ktls::install_result (*)(int fd,
                                                   tls::traffic_keys const& rx,
                                                   tls::traffic_keys const& tx,
                                                   bool expect_no_pad) noexcept;

  static void set_ktls_install_for_testing(install_fn fn) noexcept;

  [[nodiscard]] static tls::handshake_status handshake(tls::session& s,
                                                       std::error_code& ec) noexcept;
  [[nodiscard]] static std::error_code handshake_error(std::error_code ec) noexcept;
  [[nodiscard]] static setup_result finish(int fd,
                                           tls::session& s,
                                           tls::provider const& p,
                                           stream_options const& opts,
                                           std::string_view host,
                                           std::uint16_t port) noexcept;
  static void release_rekey(tls::ktls::rekey_state* state) noexcept;
};

}  // namespace kvikio::experimental::detail::net
