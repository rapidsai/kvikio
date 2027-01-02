/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file streams.hpp
 * @brief Receive-result vocabulary shared by `uring_transport` and `tls_stream`, stream options,
 *        and kTLS `TLS_GET_RECORD_TYPE` control-message interpretation.
 */

#include <linux/tls.h>
#include <sys/socket.h>
#include <sys/uio.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>

#include "experimental/http/net/common.hpp"
#include "experimental/http/tls/ktls.hpp"
#include "experimental/http/tls/tls.hpp"

#ifndef SOL_TLS
#define SOL_TLS 282
#endif

namespace kvikio::experimental::detail::net {

/// What one receive CQE means for the caller.
enum class rx_kind : std::uint8_t {
  data,     ///< `bytes` of payload landed in the caller's window (may be short)
  eof,      ///< orderly end of stream (res == 0, or TLS close_notify)
  control,  ///< kTLS: a non-application-data record arrived
  again,    ///< nothing placed, re-issue the receive (EAGAIN/EINTR, or more ciphertext needed)
  error,    ///< `err` holds the positive errno
};

struct rx_result {
  std::size_t bytes{0};
  rx_kind kind{rx_kind::error};
  int err{0};
};

/// Per-connection user-space TLS receive options.
struct stream_options {
  /// Bounded `MSG_WAITALL` body receives (tier 2).
  bool waitall{false};
  /// Receive through the built-in record layer (tier 2) when supported by the cipher suite.
  bool rx_record_layer{true};
};

/// `MSG_NOSIGNAL` on every send (`SIGPIPE` is never altered process-wide).
inline constexpr int send_msg_flags = MSG_NOSIGNAL;

/// Aligned control-message buffer for one `TLS_GET_RECORD_TYPE` byte.
struct ktls_cmsg_buffer {
  alignas(alignof(cmsghdr)) unsigned char bytes[CMSG_SPACE(sizeof(unsigned char))]{};
};

/// Result of interpreting a kTLS `recvmsg` with a `TLS_GET_RECORD_TYPE` control buffer.
struct ktls_recv {
  rx_kind kind{rx_kind::error};
  std::size_t bytes{0};
  std::uint8_t type{0};  ///< TLS record content type (23 = application data); 0 = no cmsg
  int err{0};
};

/// Interpret one kTLS `recvmsg` CQE (`res` = CQE result or `-errno`).
[[nodiscard]] inline ktls_recv interpret_ktls_recv(int res, msghdr const& msg) noexcept
{
  ktls_recv out{};
  if (res < 0) {
    if (res == -EAGAIN || res == -EWOULDBLOCK || res == -EINTR) {
      out.kind = rx_kind::again;
      return out;
    }
    out.kind = rx_kind::error;
    out.err  = -res;
    return out;
  }
  if ((msg.msg_flags & MSG_CTRUNC) != 0) {
    out.kind = rx_kind::error;
    out.err  = EPROTO;
    return out;
  }
  auto* mutable_msg = const_cast<msghdr*>(&msg);
  for (cmsghdr const* c = CMSG_FIRSTHDR(mutable_msg); c != nullptr;
       c                = CMSG_NXTHDR(mutable_msg, const_cast<cmsghdr*>(c))) {
    if (c->cmsg_level == SOL_TLS && c->cmsg_type == TLS_GET_RECORD_TYPE &&
        c->cmsg_len >= CMSG_LEN(sizeof(unsigned char))) {
      out.type = *CMSG_DATA(c);
      break;
    }
  }
  out.bytes = static_cast<std::size_t>(res);
  if (out.type != 0 && out.type != tls::ktls::record_data) {
    out.kind = rx_kind::control;
    return out;
  }
  out.kind = res == 0 ? rx_kind::eof : rx_kind::data;
  return out;
}

}  // namespace kvikio::experimental::detail::net
