/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/header_validation.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kvikio::experimental::detail::http {

namespace {

[[nodiscard]] constexpr char ascii_lower_char(char c) noexcept
{
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

[[nodiscard]] constexpr bool is_tchar(char c) noexcept
{
  if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) { return true; }
  switch (c) {
    case '!':
    case '#':
    case '$':
    case '%':
    case '&':
    case '\'':
    case '*':
    case '+':
    case '-':
    case '.':
    case '^':
    case '_':
    case '`':
    case '|':
    case '~': return true;
    default: return false;
  }
}

void append_merged(std::vector<HttpHeader>& dest, std::span<HttpHeader const> src)
{
  for (auto const& h : src) {
    bool replaced = false;
    for (auto& existing : dest) {
      if (ascii_iequals(existing.name, h.name)) {
        existing = h;
        replaced = true;
        break;
      }
    }
    if (!replaced) { dest.push_back(h); }
  }
}

[[nodiscard]] std::optional<std::string> normalize_host_header_value(std::string_view value,
                                                                     bool tls,
                                                                     std::string* error_out)
{
  std::uint16_t const default_port = tls ? 443U : 80U;
  try {
    auto const parsed = parse_authority(value, default_port);
    return parsed.canonical_host_header(default_port);
  } catch (std::invalid_argument const& e) {
    if (error_out != nullptr) { *error_out = e.what(); }
    return std::nullopt;
  }
}

}  // namespace

std::string ascii_to_lower(std::string_view text)
{
  std::string out;
  out.reserve(text.size());
  for (char const c : text) {
    out.push_back(ascii_lower_char(c));
  }
  return out;
}

bool ascii_iequals(std::string_view lhs, std::string_view rhs) noexcept
{
  if (lhs.size() != rhs.size()) { return false; }
  for (std::size_t i = 0; i < lhs.size(); ++i) {
    if (ascii_lower_char(lhs[i]) != ascii_lower_char(rhs[i])) { return false; }
  }
  return true;
}

bool ascii_istarts_with(std::string_view text, std::string_view prefix) noexcept
{
  if (text.size() < prefix.size()) { return false; }
  return ascii_iequals(text.substr(0, prefix.size()), prefix);
}

bool is_valid_header_name(std::string_view name) noexcept
{
  if (name.empty()) { return false; }
  for (char const c : name) {
    if (!is_tchar(c)) { return false; }
  }
  return true;
}

bool is_valid_header_value(std::string_view value) noexcept
{
  for (char const c : value) {
    auto const b = static_cast<unsigned char>(c);
    if (b == 0x7FU || (b < 0x20U && b != static_cast<unsigned char>('\t'))) { return false; }
  }
  return true;
}

bool is_controlled_header(std::string_view name) noexcept
{
  static constexpr std::array<std::string_view, 10> controlled = {
    "range",
    "if-match",
    "if-none-match",
    "if-range",
    "content-length",
    "transfer-encoding",
    "connection",
    "expect",
    "te",
    "upgrade",
  };
  for (auto const forbidden : controlled) {
    if (ascii_iequals(name, forbidden)) { return true; }
  }
  return false;
}

bool is_s3_forbidden_static_header(std::string_view name) noexcept
{
  if (ascii_iequals(name, "host") || ascii_iequals(name, "authorization") ||
      ascii_iequals(name, "cookie") || ascii_iequals(name, "proxy-authorization")) {
    return true;
  }
  return ascii_istarts_with(name, "x-amz-");
}

std::optional<std::string> check_headers_syntax_and_controlled(std::span<HttpHeader const> headers)
{
  for (auto const& h : headers) {
    if (!is_valid_header_name(h.name)) {
      return std::string{"kvikio: invalid HTTP header name (must be a non-empty RFC 9110 token)"};
    }
    if (!is_valid_header_value(h.value)) {
      return "kvikio: invalid HTTP header value for '" + h.name +
             "' (contains CR, LF, NUL, or control characters)";
    }
    if (is_controlled_header(h.name)) {
      return "kvikio: transport-controlled HTTP header '" + h.name + "' is forbidden";
    }
    if (ascii_iequals(h.name, "host")) {
      std::string host_err;
      if (!normalize_host_header_value(h.value, /*tls=*/false, &host_err).has_value()) {
        return "kvikio: invalid HTTP Host header value (" + host_err + ")";
      }
    }
  }
  return std::nullopt;
}

std::optional<std::string> check_s3_static_headers(std::span<HttpHeader const> headers)
{
  if (auto err = check_headers_syntax_and_controlled(headers); err.has_value()) { return err; }
  for (auto const& h : headers) {
    if (is_s3_forbidden_static_header(h.name)) {
      return "kvikio: static HTTP header '" + h.name + "' is forbidden on s3:// requests";
    }
  }
  return std::nullopt;
}

void validate_static_headers(std::span<HttpHeader const> headers)
{
  if (auto err = check_headers_syntax_and_controlled(headers); err.has_value()) {
    throw std::invalid_argument(std::move(*err));
  }
}

void validate_s3_static_headers(std::span<HttpHeader const> headers)
{
  if (auto err = check_s3_static_headers(headers); err.has_value()) {
    throw std::invalid_argument(std::move(*err));
  }
}

void validate_dynamic_headers(std::span<HttpHeader const> headers)
{
  if (auto err = check_headers_syntax_and_controlled(headers); err.has_value()) {
    throw CredentialError(*err);
  }
}

std::vector<HttpHeader> merge_headers(std::span<HttpHeader const> base,
                                      std::span<HttpHeader const> overlay)
{
  std::vector<HttpHeader> out;
  out.reserve(base.size() + overlay.size());
  append_merged(out, base);
  append_merged(out, overlay);
  return out;
}

std::vector<HttpHeader> merge_three_level_headers(std::span<HttpHeader const> default_headers,
                                                  std::span<HttpHeader const> object_headers,
                                                  std::span<HttpHeader const> dynamic_headers)
{
  std::vector<HttpHeader> out;
  out.reserve(default_headers.size() + object_headers.size() + dynamic_headers.size());
  append_merged(out, default_headers);
  append_merged(out, object_headers);
  append_merged(out, dynamic_headers);
  return out;
}

std::vector<HttpHeader> canonicalize_static_headers(std::span<HttpHeader const> default_headers,
                                                    std::span<HttpHeader const> object_headers)
{
  validate_static_headers(default_headers);
  validate_static_headers(object_headers);

  auto merged = merge_headers(default_headers, object_headers);
  for (auto& h : merged) {
    h.name = ascii_to_lower(h.name);
  }
  std::sort(merged.begin(), merged.end(), [](HttpHeader const& lhs, HttpHeader const& rhs) {
    return lhs.name < rhs.name;
  });
  return merged;
}

direct_http_binding make_direct_http_binding(std::string_view open_url,
                                             std::span<HttpHeader const> default_headers,
                                             std::span<HttpHeader const> object_headers)
{
  validate_static_headers(default_headers);
  validate_static_headers(object_headers);

  auto parsed = parse_http_url(open_url);
  auto merged = merge_headers(default_headers, object_headers);

  std::string effective_host = parsed.canonical_host_header();
  for (auto const& h : merged) {
    if (ascii_iequals(h.name, "host")) {
      std::string err;
      auto normalized = normalize_host_header_value(h.value, parsed.tls, &err);
      if (!normalized.has_value()) {
        throw std::invalid_argument("kvikio: invalid static Host header (" + err + ")");
      }
      effective_host = std::move(*normalized);
    }
  }

  direct_http_binding binding{};
  binding.tls                   = parsed.tls;
  binding.scheme                = std::move(parsed.scheme);
  binding.host                  = std::move(parsed.host);
  binding.is_ipv6               = parsed.is_ipv6;
  binding.port                  = parsed.port;
  binding.raw_path              = std::move(parsed.raw_path);
  binding.effective_host_header = std::move(effective_host);
  return binding;
}

validated_http_request validate_authorized_direct_request(
  direct_http_binding const& binding,
  std::span<HttpHeader const> static_headers,
  AuthorizedRequest const& authorized)
{
  parsed_http_url parsed{};
  try {
    parsed = parse_http_url(authorized.url);
  } catch (std::invalid_argument const& e) {
    throw CredentialError(std::string{"kvikio: authorize_url() returned an invalid URL: "} +
                          e.what());
  }

  if (parsed.scheme != binding.scheme) {
    throw CredentialError("kvikio: authorize_url() attempted a scheme change (bound '" +
                          binding.scheme + "', got '" + parsed.scheme + "')");
  }
  if (parsed.host != binding.host || parsed.port != binding.port ||
      parsed.is_ipv6 != binding.is_ipv6) {
    throw CredentialError("kvikio: authorize_url() attempted a cross-origin redirect");
  }
  if (parsed.raw_path != binding.raw_path) {
    throw CredentialError("kvikio: authorize_url() attempted path drift");
  }

  validate_dynamic_headers(authorized.headers);

  // Check every dynamic Host header individually so a mismatched Host cannot hide behind a later
  // duplicate header.
  for (auto const& h : authorized.headers) {
    if (ascii_iequals(h.name, "host")) {
      std::string err;
      auto normalized = normalize_host_header_value(h.value, binding.tls, &err);
      if (!normalized.has_value()) {
        throw CredentialError("kvikio: authorize_url() returned an invalid Host header (" + err +
                              ")");
      }
      if (*normalized != binding.effective_host_header) {
        throw CredentialError(
          "kvikio: authorize_url() attempted to tamper with the bound effective Host header");
      }
    }
  }

  auto merged = merge_headers(static_headers, authorized.headers);

  // Re-verify the effective Host on the merged header list.
  for (auto const& h : merged) {
    if (ascii_iequals(h.name, "host")) {
      std::string err;
      auto normalized = normalize_host_header_value(h.value, binding.tls, &err);
      if (!normalized.has_value() || *normalized != binding.effective_host_header) {
        throw CredentialError(
          "kvikio: merged direct HTTP request Host header does not match bound effective Host");
      }
    }
  }

  return validated_http_request{std::move(parsed), std::move(merged)};
}

std::optional<validated_http_request> try_validate_authorized_s3_request(
  std::span<HttpHeader const> static_headers,
  AuthorizedRequest const& authorized,
  std::string* error_out)
{
  if (auto err = check_s3_static_headers(static_headers); err.has_value()) {
    if (error_out != nullptr) { *error_out = redact_urls_in_text(*err); }
    return std::nullopt;
  }

  parsed_http_url parsed{};
  try {
    parsed = parse_http_url(authorized.url);
  } catch (std::invalid_argument const& e) {
    if (error_out != nullptr) {
      *error_out =
        redact_urls_in_text(std::string{"kvikio: authorizer returned an invalid URL: "} + e.what());
    }
    return std::nullopt;
  }

  if (auto err = check_headers_syntax_and_controlled(authorized.headers); err.has_value()) {
    if (error_out != nullptr) { *error_out = redact_urls_in_text(*err); }
    return std::nullopt;
  }

  auto merged = merge_headers(static_headers, authorized.headers);
  return validated_http_request{std::move(parsed), std::move(merged)};
}

validated_http_request validate_authorized_s3_request(std::span<HttpHeader const> static_headers,
                                                      AuthorizedRequest const& authorized)
{
  std::string err;
  auto validated = try_validate_authorized_s3_request(static_headers, authorized, &err);
  if (!validated.has_value()) { throw CredentialError(err); }
  return std::move(*validated);
}

}  // namespace kvikio::experimental::detail::http
