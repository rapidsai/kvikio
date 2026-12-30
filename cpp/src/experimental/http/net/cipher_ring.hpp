/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file cipher_ring.hpp
 * @brief Fixed-capacity byte FIFO for user-space TLS ciphertext (receive and send).
 *
 * No heap allocation and no modulo arithmetic.
 *
 * Receive side:
 * - Tier 2 (built-in record layer): `recv_iov` exposes 1 or 2 free spans for `RECV`/`RECVMSG`
 *   and `segments` / `peek` read across the wrap with zero compaction.
 * - Tier 1 (OpenSSL `SSL_read` / `SSL_write`): runs in linear mode (`compact` + `write_span`
 *   before receive, `readable` to feed the BIO) so never wraps.
 *
 * Send side: linear mode (`append` / `write_span` + `produce`, `readable` to send, `consume`,
 * `compact`).
 */

#include <sys/uio.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>

#include "experimental/http/net/common.hpp"

namespace kvikio::experimental::detail::net {

template <std::size_t N>
class cipher_ring {
 public:
  static_assert(N > 0, "cipher_ring capacity must be > 0");
  static constexpr std::size_t capacity = N;

  void clear() noexcept
  {
    _head  = 0;
    _tail  = 0;
    _wtail = 0;
    _wrap  = false;
  }

  /// Bytes stored (waiting to be read / decrypted / sent).
  [[nodiscard]] std::size_t size() const noexcept
  {
    return (_tail - _head) + (_wrap ? _wtail : 0U);
  }

  [[nodiscard]] bool empty() const noexcept { return size() == 0; }
  [[nodiscard]] std::size_t free_space() const noexcept { return N - size(); }
  [[nodiscard]] bool wrapped() const noexcept { return _wrap; }

  /// Free spans for `RECV` / `RECVMSG` (0, 1 or 2 iovecs). Valid until the next mutation.
  [[nodiscard]] std::size_t recv_iov(iovec (&out)[2]) noexcept
  {
    if (!_wrap) {
      std::size_t k = 0;
      if (_tail < N) { out[k++] = iovec{_buf.data() + _tail, N - _tail}; }
      if (_head > 0) { out[k++] = iovec{_buf.data(), _head}; }
      return k;
    }
    if (_wtail < _head) {
      out[0] = iovec{_buf.data() + _wtail, _head - _wtail};
      return 1;
    }
    return 0;
  }

  /// Account for @p n bytes written into the spans from `recv_iov` or `write_span`.
  void produce(std::size_t n) noexcept
  {
    KVIKIO_NET_ASSERT(n <= free_space());
    if (n == 0) { return; }
    if (!_wrap) {
      std::size_t const k = std::min(n, N - _tail);
      _tail += k;
      n -= k;
      if (n > 0) {
        _wrap  = true;
        _wtail = n;
      }
      return;
    }
    _wtail += n;
  }

  struct segments_view {
    std::span<std::byte const> a;
    std::span<std::byte const> b;
  };

  /// Readable spans in FIFO order (0, 1 or 2 spans). Valid until the next mutation.
  [[nodiscard]] segments_view segments() const noexcept
  {
    segments_view out{};
    if (_tail > _head) { out.a = {_buf.data() + _head, _tail - _head}; }
    if (_wrap && _wtail > 0) {
      if (out.a.empty()) {
        out.a = {_buf.data(), _wtail};
      } else {
        out.b = {_buf.data(), _wtail};
      }
    }
    return out;
  }

  /// Readable spans into an array (0, 1 or 2 spans). Valid until the next mutation.
  [[nodiscard]] std::size_t segments(std::span<std::byte const> (&out)[2]) const noexcept
  {
    std::size_t k = 0;
    if (_tail > _head) { out[k++] = {_buf.data() + _head, _tail - _head}; }
    if (_wrap && _wtail > 0) { out[k++] = {_buf.data(), _wtail}; }
    return k;
  }

  /// Copy @p n bytes starting at logical offset @p off into @p dst without consuming.
  [[nodiscard]] bool peek(std::size_t off, std::byte* dst, std::size_t n) const noexcept
  {
    if (off > size() || n > size() - off) { return false; }
    if (n == 0) { return true; }
    std::size_t const first = _tail - _head;
    if (off < first) {
      std::size_t const k = std::min(n, first - off);
      std::memcpy(dst, _buf.data() + _head + off, k);
      dst += k;
      n -= k;
      off = 0;
    } else {
      off -= first;
    }
    if (n > 0) { std::memcpy(dst, _buf.data() + off, n); }
    return true;
  }

  /// Drop @p n bytes from the head.
  void consume(std::size_t n) noexcept
  {
    KVIKIO_NET_ASSERT(n <= size());
    if (n == 0) { return; }
    _head += n;
    if (_head < _tail) { return; }
    if (_wrap) {
      _head  = _head - _tail;
      _tail  = _wtail;
      _wtail = 0;
      _wrap  = false;
      if (_head < _tail) { return; }
    }
    _head = 0;
    _tail = 0;
  }

  /// Copy up to @p dst.size() bytes from the head and consume them.
  [[nodiscard]] std::size_t read(std::span<std::byte> dst) noexcept
  {
    std::size_t const n = std::min(dst.size(), size());
    if (n == 0) { return 0; }
    [[maybe_unused]] bool const ok = peek(0, dst.data(), n);
    KVIKIO_NET_ASSERT(ok);
    consume(n);
    return n;
  }

  /// Copy @p src to the tail (returns false if insufficient space).
  [[nodiscard]] bool append(std::span<std::byte const> src) noexcept
  {
    if (src.size() > free_space()) { return false; }
    if (src.empty()) { return true; }
    iovec iov[2];
    std::size_t const k = recv_iov(iov);
    std::size_t off     = 0;
    for (std::size_t i = 0; i < k && off < src.size(); ++i) {
      std::size_t const chunk = std::min(src.size() - off, iov[i].iov_len);
      std::memcpy(iov[i].iov_base, src.data() + off, chunk);
      off += chunk;
    }
    produce(src.size());
    return true;
  }

  /// Contiguous bytes at the head (all bytes in linear mode; first segment if wrapped).
  [[nodiscard]] std::span<std::byte const> readable() const noexcept
  {
    return {_buf.data() + _head, _tail - _head};
  }

  /// Linear-mode contiguous tail space (call `compact()` first when `_head > 0`).
  [[nodiscard]] std::size_t tail_space() const noexcept
  {
    KVIKIO_NET_ASSERT(!_wrap);
    return N - _tail;
  }

  /// Linear-mode writable tail span.
  [[nodiscard]] std::span<std::byte> write_span() noexcept
  {
    KVIKIO_NET_ASSERT(!_wrap);
    return {_buf.data() + _tail, N - _tail};
  }

  /// Linear-mode compaction: move readable bytes to index 0. Returns bytes moved.
  std::size_t compact() noexcept
  {
    KVIKIO_NET_ASSERT(!_wrap);
    if (_head == 0) { return 0; }
    std::size_t const n = _tail - _head;
    if (n > 0) { std::memmove(_buf.data(), _buf.data() + _head, n); }
    _head = 0;
    _tail = n;
    return n;
  }

 private:
  std::array<std::byte, N> _buf{};
  std::size_t _head{0};
  std::size_t _tail{0};
  std::size_t _wtail{0};
  bool _wrap{false};
};

}  // namespace kvikio::experimental::detail::net
