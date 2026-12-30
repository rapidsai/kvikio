/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/uri_parser.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kvikio::experimental::detail::http {

namespace {

[[nodiscard]] constexpr char ascii_lower(char c) noexcept
{
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool is_ascii_alpha(char c) noexcept
{
  return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

[[nodiscard]] constexpr bool is_ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }

[[nodiscard]] constexpr bool is_ascii_ctl(char c) noexcept
{
  auto const b = static_cast<unsigned char>(c);
  return b <= 0x1FU || b == 0x7FU;
}

[[nodiscard]] bool contains_ascii_ctl(std::string_view sv) noexcept
{
  for (char const c : sv) {
    if (is_ascii_ctl(c)) { return true; }
  }
  return false;
}

[[nodiscard]] constexpr bool is_illegal_request_target_char(char c) noexcept
{
  auto const b = static_cast<unsigned char>(c);
  return b <= 0x20U || b >= 0x7FU;
}

[[nodiscard]] bool contains_illegal_request_target_char(std::string_view sv) noexcept
{
  for (char const c : sv) {
    if (is_illegal_request_target_char(c)) { return true; }
  }
  return false;
}

[[nodiscard]] constexpr bool is_scheme_char(char c) noexcept
{
  return is_ascii_alpha(c) || is_ascii_digit(c) || c == '+' || c == '-' || c == '.' || c == '_';
}

[[nodiscard]] constexpr bool is_hostname_char(char c) noexcept
{
  return is_ascii_alpha(c) || is_ascii_digit(c) || c == '.' || c == '-' || c == '_';
}

[[nodiscard]] bool iequals(std::string_view lhs, std::string_view rhs) noexcept
{
  if (lhs.size() != rhs.size()) { return false; }
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (ascii_lower(lhs[i]) != ascii_lower(rhs[i])) { return false; }
  }
  return true;
}

[[nodiscard]] bool istarts_with(std::string_view text, std::string_view prefix) noexcept
{
  if (text.size() < prefix.size()) { return false; }
  return iequals(text.substr(0, prefix.size()), prefix);
}

[[nodiscard]] std::uint16_t parse_port_strict(std::string_view port_sv)
{
  if (port_sv.empty()) { throw std::invalid_argument("kvikio: URI authority has an empty port"); }
  std::uint32_t value = 0;
  for (char const c : port_sv) {
    if (!is_ascii_digit(c)) {
      throw std::invalid_argument("kvikio: URI authority port contains non-decimal characters");
    }
    value = value * 10U + static_cast<std::uint32_t>(c - '0');
    if (value > 65535U) {
      throw std::invalid_argument("kvikio: URI authority port is out of range (1..65535)");
    }
  }
  if (value == 0U) {
    throw std::invalid_argument("kvikio: URI authority port is out of range (1..65535)");
  }
  return static_cast<std::uint16_t>(value);
}

[[nodiscard]] bool is_url_hard_delimiter(char c) noexcept
{
  // Even quote and angle characters can occur inside the request targets we accept.
  return c == ' ' || is_ascii_ctl(c);
}

[[nodiscard]] constexpr bool is_url_trailing_punct(char c) noexcept
{
  switch (c) {
    case '"':
    case '<':
    case '>':
    case '\'':
    case ')':
    case ']':
    case ',':
    case ';': return true;
    default: return false;
  }
}

}  // namespace

uri_scheme_kind classify_uri(std::string_view path) noexcept
{
  auto const sep = path.find("://");
  if (sep == std::string_view::npos || sep == 0) { return uri_scheme_kind::local; }
  auto const scheme = path.substr(0, sep);
  if (!is_ascii_alpha(scheme.front())) { return uri_scheme_kind::local; }
  for (std::size_t i = 1; i < scheme.size(); ++i) {
    if (!is_scheme_char(scheme[i])) { return uri_scheme_kind::local; }
  }
  if (iequals(scheme, "file")) { return uri_scheme_kind::local; }
  if (iequals(scheme, "s3")) { return uri_scheme_kind::s3; }
  if (iequals(scheme, "http")) { return uri_scheme_kind::http; }
  if (iequals(scheme, "https")) { return uri_scheme_kind::https; }
  return uri_scheme_kind::unsupported;
}

std::string parsed_authority::canonical_host_header(std::uint16_t default_port) const
{
  std::string out;
  out.reserve(host.size() + (is_ipv6 ? 2U : 0U) + 6U);
  if (is_ipv6) { out.push_back('['); }
  out += host;
  if (is_ipv6) { out.push_back(']'); }
  if (port != default_port) {
    out.push_back(':');
    out += std::to_string(port);
  }
  return out;
}

parsed_authority parse_authority(std::string_view authority, std::uint16_t default_port)
{
  if (authority.empty()) { throw std::invalid_argument("kvikio: URI authority must not be empty"); }
  for (char const c : authority) {
    if (is_ascii_ctl(c) || c == ' ' || c == '\\') {
      throw std::invalid_argument(
        "kvikio: URI authority contains control or illegal whitespace characters");
    }
    if (c == '@') {
      throw std::invalid_argument("kvikio: URI authority must not contain user-info ('@')");
    }
  }

  parsed_authority out{};
  out.port = default_port;

  if (authority.front() == '[') {
    auto const close = authority.find(']');
    if (close == std::string_view::npos) {
      throw std::invalid_argument("kvikio: URI authority has an unclosed IPv6 literal");
    }
    auto const ipv6_inner = authority.substr(1, close - 1);
    if (ipv6_inner.empty()) {
      throw std::invalid_argument("kvikio: URI authority has an empty IPv6 literal");
    }
    if (ipv6_inner.find('[') != std::string_view::npos ||
        ipv6_inner.find(']') != std::string_view::npos) {
      throw std::invalid_argument("kvikio: URI authority has a malformed IPv6 literal");
    }

    // Strict RFC 4291 validation and RFC 5952 lowercase canonicalization.
    std::string const ipv6_z{ipv6_inner};
    ::in6_addr addr{};
    if (::inet_pton(AF_INET6, ipv6_z.c_str(), &addr) != 1) {
      throw std::invalid_argument("kvikio: URI authority has an invalid IPv6 literal");
    }
    std::array<char, INET6_ADDRSTRLEN> canonical{};
    if (::inet_ntop(AF_INET6, &addr, canonical.data(), canonical.size()) == nullptr) {
      throw std::invalid_argument("kvikio: failed to canonicalize IPv6 literal");
    }

    out.host    = canonical.data();
    out.is_ipv6 = true;

    auto const trailing = authority.substr(close + 1);
    if (!trailing.empty()) {
      if (trailing.front() != ':') {
        throw std::invalid_argument(
          "kvikio: unexpected characters after IPv6 literal in URI authority");
      }
      out.port              = parse_port_strict(trailing.substr(1));
      out.has_explicit_port = true;
    }
    return out;
  }

  if (authority.find('[') != std::string_view::npos ||
      authority.find(']') != std::string_view::npos) {
    throw std::invalid_argument("kvikio: unexpected bracket in URI authority");
  }

  std::string_view host_sv = authority;
  auto const colon         = authority.find(':');
  if (colon != std::string_view::npos) {
    if (authority.find(':', colon + 1) != std::string_view::npos) {
      throw std::invalid_argument(
        "kvikio: URI authority contains multiple colons (IPv6 literals must be bracketed)");
    }
    host_sv               = authority.substr(0, colon);
    out.port              = parse_port_strict(authority.substr(colon + 1));
    out.has_explicit_port = true;
  }

  if (host_sv.empty()) { throw std::invalid_argument("kvikio: URI authority has an empty host"); }
  if (host_sv.front() == '.' || host_sv.find("..") != std::string_view::npos) {
    throw std::invalid_argument("kvikio: URI authority host contains empty label");
  }
  out.host.reserve(host_sv.size());
  for (char const c : host_sv) {
    if (!is_hostname_char(c)) {
      throw std::invalid_argument("kvikio: URI authority host contains invalid characters");
    }
    out.host.push_back(ascii_lower(c));
  }
  return out;
}

ObjectRef parse_s3_uri(std::string_view uri)
{
  if (!istarts_with(uri, "s3://")) { throw std::invalid_argument("kvikio: expected an s3:// URI"); }
  auto const rest  = uri.substr(5);
  auto const slash = rest.find('/');
  if (slash == std::string_view::npos) {
    throw std::invalid_argument("kvikio: s3:// URI is missing an object key");
  }
  auto const bucket = rest.substr(0, slash);
  auto const key    = rest.substr(slash + 1);  // strip at most one '/' separator
  if (bucket.empty()) { throw std::invalid_argument("kvikio: s3:// URI is missing a bucket name"); }
  if (contains_ascii_ctl(bucket)) {
    throw std::invalid_argument("kvikio: s3:// bucket name contains control characters");
  }
  if (key.empty()) { throw std::invalid_argument("kvikio: s3:// URI is missing an object key"); }
  return ObjectRef{std::string{bucket}, std::string{key}};
}

std::string parse_s3_bucket(std::string_view uri)
{
  if (!istarts_with(uri, "s3://")) { throw std::invalid_argument("kvikio: expected an s3:// URI"); }
  auto const rest   = uri.substr(5);
  auto const slash  = rest.find('/');
  auto const bucket = slash == std::string_view::npos ? rest : rest.substr(0, slash);
  if (bucket.empty()) { throw std::invalid_argument("kvikio: s3:// URI is missing a bucket name"); }
  if (contains_ascii_ctl(bucket)) {
    throw std::invalid_argument("kvikio: s3:// bucket name contains control characters");
  }
  return std::string{bucket};
}

std::string parsed_http_url::origin() const
{
  std::string out;
  out.reserve(scheme.size() + 3U + host.size() + (is_ipv6 ? 2U : 0U) + 6U);
  out += scheme;
  out += "://";
  if (is_ipv6) { out.push_back('['); }
  out += host;
  if (is_ipv6) { out.push_back(']'); }
  out.push_back(':');
  out += std::to_string(port);
  return out;
}

std::string parsed_http_url::target() const
{
  if (!has_query) { return raw_path; }
  std::string out;
  out.reserve(raw_path.size() + 1U + raw_query.size());
  out += raw_path;
  out.push_back('?');
  out += raw_query;
  return out;
}

std::string parsed_http_url::canonical_host_header() const
{
  std::uint16_t const default_port = tls ? 443U : 80U;
  std::string out;
  out.reserve(host.size() + (is_ipv6 ? 2U : 0U) + 6U);
  if (is_ipv6) { out.push_back('['); }
  out += host;
  if (is_ipv6) { out.push_back(']'); }
  if (port != default_port) {
    out.push_back(':');
    out += std::to_string(port);
  }
  return out;
}

parsed_http_url parse_http_url(std::string_view url)
{
  if (url.empty()) { throw std::invalid_argument("kvikio: HTTP URL must not be empty"); }
  if (contains_ascii_ctl(url)) {
    throw std::invalid_argument("kvikio: HTTP URL contains ASCII control characters");
  }

  parsed_http_url out{};
  std::string_view rest;
  if (istarts_with(url, "https://")) {
    out.tls    = true;
    out.scheme = "https";
    rest       = url.substr(8);
  } else if (istarts_with(url, "http://")) {
    out.tls    = false;
    out.scheme = "http";
    rest       = url.substr(7);
  } else {
    throw std::invalid_argument("kvikio: URL must use the http:// or https:// scheme");
  }

  // Strip `#fragment` before splitting authority/path/query (RFC 3986 §3).
  if (auto const hash = rest.find('#'); hash != std::string_view::npos) {
    rest = rest.substr(0, hash);
  }

  auto const delim = rest.find_first_of("/?");
  std::string_view authority_sv;
  std::string_view path_sv = "/";
  std::string_view query_sv;
  bool has_query = false;

  if (delim == std::string_view::npos) {
    authority_sv = rest;
  } else if (rest[delim] == '?') {
    authority_sv = rest.substr(0, delim);
    query_sv     = rest.substr(delim + 1);
    has_query    = true;
  } else {
    authority_sv      = rest.substr(0, delim);
    auto const path_q = rest.substr(delim);
    auto const q_pos  = path_q.find('?');
    if (q_pos == std::string_view::npos) {
      path_sv = path_q;
    } else {
      path_sv   = path_q.substr(0, q_pos);
      query_sv  = path_q.substr(q_pos + 1);
      has_query = true;
    }
  }

  if (contains_illegal_request_target_char(path_sv) ||
      contains_illegal_request_target_char(query_sv)) {
    throw std::invalid_argument(
      "kvikio: HTTP URL request-target must contain only printable ASCII characters (0x21..0x7E)");
  }

  std::uint16_t const default_port = out.tls ? 443U : 80U;
  auto parsed_auth                 = parse_authority(authority_sv, default_port);

  out.host              = std::move(parsed_auth.host);
  out.is_ipv6           = parsed_auth.is_ipv6;
  out.port              = parsed_auth.port;
  out.has_explicit_port = parsed_auth.has_explicit_port;
  out.authority         = std::string{authority_sv};
  out.raw_path          = std::string{path_sv};
  out.raw_query         = std::string{query_sv};
  out.has_query         = has_query;
  return out;
}

std::string redact_url_for_log(std::string_view url)
{
  std::size_t prefix_len = 0;
  if (istarts_with(url, "https://")) {
    prefix_len = 8;
  } else if (istarts_with(url, "http://")) {
    prefix_len = 7;
  } else {
    // Non-HTTP(S) paths (including `s3://` where `?` is a literal key byte) are never stripped.
    return std::string{url};
  }
  auto const cut = url.find_first_of("?#", prefix_len);
  if (cut == std::string_view::npos) { return std::string{url}; }
  return std::string{url.substr(0, cut)};
}

std::string redact_urls_in_text(std::string_view text)
{
  std::string out;
  out.reserve(text.size());

  std::size_t i = 0;
  while (i < text.size()) {
    std::size_t prefix_len = 0;
    bool const at_boundary = (i == 0) || !is_scheme_char(text[i - 1]);
    if (at_boundary) {
      auto const tail = text.substr(i);
      if (istarts_with(tail, "https://")) {
        prefix_len = 8;
      } else if (istarts_with(tail, "http://")) {
        prefix_len = 7;
      }
    }

    if (prefix_len == 0) {
      out.push_back(text[i]);
      ++i;
      continue;
    }

    // Copy the scheme:// prefix verbatim.
    out.append(text.substr(i, prefix_len));
    i += prefix_len;

    // If the authority starts with a bracketed IPv6 literal `[...]`, copy through its closing `]`
    // before scanning the rest of the authority and path.
    if (i < text.size() && text[i] == '[') {
      auto const close = text.find(']', i + 1U);
      if (close != std::string_view::npos) {
        bool valid_ipv6_span = true;
        for (std::size_t k = i + 1U; k < close; ++k) {
          if (is_url_hard_delimiter(text[k]) || text[k] == '?' || text[k] == '#' ||
              text[k] == '/') {
            valid_ipv6_span = false;
            break;
          }
        }
        if (valid_ipv6_span) {
          out.append(text.substr(i, close - i + 1U));
          i = close + 1U;
        }
      }
    }

    // Copy the remaining authority and path until `?`, `#`, or a hard delimiter.
    while (i < text.size() && !is_url_hard_delimiter(text[i]) && text[i] != '?' && text[i] != '#') {
      out.push_back(text[i]);
      ++i;
    }
    if (i < text.size() && (text[i] == '?' || text[i] == '#')) {
      // Skip the query/fragment portion up to the next hard delimiter, then backtrack any trailing
      // wrapper/sentence punctuation at the very end of the skipped token so
      // internal RFC 3986 sub-delimiters stay redacted.
      std::size_t const q_start = i;
      ++i;
      while (i < text.size() && !is_url_hard_delimiter(text[i])) {
        ++i;
      }
      while (i > q_start + 1U && is_url_trailing_punct(text[i - 1U])) {
        --i;
      }
    }
  }
  return out;
}

}  // namespace kvikio::experimental::detail::http
