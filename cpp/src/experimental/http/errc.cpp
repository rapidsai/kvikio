/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/errc.hpp"

#include <cerrno>
#include <string>

namespace kvikio::experimental::detail::http {
namespace {

class http_error_category final : public std::error_category {
 public:
  [[nodiscard]] char const* name() const noexcept override { return "kvikio.http"; }

  [[nodiscard]] std::string message(int value) const override
  {
    switch (static_cast<errc>(value)) {
      case errc::ok: return "success";
      case errc::operation_canceled: return "operation canceled";
      case errc::context_stopped: return "io_context stopped";
      case errc::invalid_argument: return "invalid argument";
      case errc::eof: return "range starts at or after end of object";
      case errc::short_read: return "short read";
      case errc::io_error: return "I/O error";
      case errc::unaligned: return "alignment requirement violated";
      case errc::not_registered: return "buffer not registered";
      case errc::memlock_exceeded: return "io_uring registration failed: memlock limit exceeded";
      case errc::ring_error: return "fatal io_uring error";
      case errc::staging_quarantined: return "staging buffer quarantined after CUDA failure";
      case errc::dns_failed: return "DNS resolution failed";
      case errc::connect_failed: return "connect failed";
      case errc::connect_timeout: return "connect timed out";
      case errc::tls_handshake_failed: return "TLS handshake failed";
      case errc::tls_verify_failed: return "TLS certificate verification failed";
      case errc::tls_protocol_error: return "TLS protocol error";
      case errc::tls_bad_record_mac: return "TLS record authentication failed";
      case errc::ktls_unavailable: return "kernel TLS unavailable";
      case errc::stale_connection: return "reused connection closed before response";
      case errc::http_bad_message: return "malformed HTTP message";
      case errc::http_header_too_large: return "HTTP header too large";
      case errc::http_length_mismatch: return "HTTP body length mismatch";
      case errc::content_range_mismatch: return "Content-Range does not match the request";
      case errc::range_ignored: return "server ignored Range";
      case errc::object_changed: return "object changed (precondition failed)";
      case errc::request_timeout: return "request timed out";
      case errc::retries_exhausted: return "retries exhausted";
      case errc::throttled: return "throttled by server";
      case errc::credentials_unavailable: return "no credentials available";
      case errc::not_supported: return "not supported";
      case errc::unhandled_exception: return "callback threw an unhandled exception";
      case errc::http_unsupported_framing:
        return "chunked or close-delimited GET body (not supported; Content-Length required)";
      case errc::dns_table_full: return "DNS host table full (fixed capacity exceeded)";
    }
    return "unknown kvikio.http error " + std::to_string(value);
  }
};

char const* http_reason(int status) noexcept
{
  switch (status) {
    case 100: return "Continue";
    case 200: return "OK";
    case 201: return "Created";
    case 204: return "No Content";
    case 206: return "Partial Content";
    case 301: return "Moved Permanently";
    case 304: return "Not Modified";
    case 307: return "Temporary Redirect";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 412: return "Precondition Failed";
    case 416: return "Range Not Satisfiable";
    case 429: return "Too Many Requests";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    case 504: return "Gateway Timeout";
    default: return "";
  }
}

class http_status_error_category final : public std::error_category {
 public:
  [[nodiscard]] char const* name() const noexcept override { return "http_status"; }

  [[nodiscard]] std::string message(int value) const override
  {
    auto msg           = "HTTP " + std::to_string(value);
    auto const* reason = http_reason(value);
    if (*reason != '\0') { (msg += ' ') += reason; }
    return msg;
  }
};

}  // namespace

std::error_category const& http_category() noexcept
{
  static http_error_category const category;
  return category;
}

std::error_category const& http_status_category() noexcept
{
  static http_status_error_category const category;
  return category;
}

bool is_retriable(std::error_code ec) noexcept
{
  if (!ec) { return false; }
  if (ec.category() == http_category()) {
    switch (static_cast<errc>(ec.value())) {
      case errc::dns_failed:
      case errc::connect_failed:
      case errc::connect_timeout:
      case errc::tls_handshake_failed:
      case errc::tls_protocol_error:
      case errc::tls_bad_record_mac:
      case errc::stale_connection:
      case errc::http_length_mismatch:
      case errc::request_timeout:
      case errc::io_error: return true;
      default: return false;
    }
  }
  if (ec.category() == http_status_category()) {
    return ec.value() >= 0 && is_retriable_status(static_cast<unsigned>(ec.value()));
  }
  if (ec.category() == std::system_category() || ec.category() == std::generic_category()) {
    switch (ec.value()) {
      case EINVAL:
      case EBADF:
      case ENOMEM:
      case EFAULT:
      case ECANCELED:
      case EOPNOTSUPP: return false;
      default: return true;
    }
  }
  return false;
}

}  // namespace kvikio::experimental::detail::http
