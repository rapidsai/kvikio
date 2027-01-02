/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "experimental/http/header_validation.hpp"
#include "experimental/http/s3/list_parser.hpp"
#include "experimental/http/s3/object_store_lister.hpp"
#include "experimental/http/s3/sigv4.hpp"
#include "experimental/http/uri_parser.hpp"

#include <kvikio/experimental/http_options.hpp>

namespace {

namespace kx = kvikio::experimental;
namespace dh = kvikio::experimental::detail::http;
namespace s3 = kvikio::experimental::detail::http::s3;
using namespace std::chrono_literals;

s3::sigv4_signer_config aws_example_creds()
{
  s3::sigv4_signer_config cfg{};
  cfg.access_key = "AKIAIOSFODNN7EXAMPLE";
  cfg.secret_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY";
  cfg.region     = "us-east-1";
  cfg.service    = "s3";
  return cfg;
}

kx::S3Credentials sample_s3_creds(std::string session_token = {})
{
  return kx::S3Credentials{
    "AKIAIOSFODNN7EXAMPLE", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", std::move(session_token)};
}

std::optional<std::string_view> find_header(std::vector<kx::HttpHeader> const& headers,
                                            std::string_view name)
{
  for (auto const& h : headers) {
    if (dh::ascii_iequals(h.name, name)) { return h.value; }
  }
  return std::nullopt;
}

std::size_t count_header(std::vector<kx::HttpHeader> const& headers, std::string_view name)
{
  std::size_t count = 0;
  for (auto const& h : headers) {
    if (dh::ascii_iequals(h.name, name)) { ++count; }
  }
  return count;
}

bool is_lower_hex_64(std::string_view value)
{
  return value.size() == 64U && std::all_of(value.begin(), value.end(), [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

std::string query_value(std::string_view url, std::string_view key)
{
  auto const q = url.find('?');
  if (q == std::string_view::npos) { return {}; }
  auto const query        = url.substr(q + 1U);
  std::string const param = std::string{key} + "=";
  std::size_t pos         = 0;
  while (pos < query.size()) {
    auto const amp = query.find('&', pos);
    auto const end = amp == std::string_view::npos ? query.size() : amp;
    auto const seg = query.substr(pos, end - pos);
    if (seg.size() >= param.size() && seg.substr(0, param.size()) == param) {
      return std::string{seg.substr(param.size())};
    }
    if (amp == std::string_view::npos) { break; }
    pos = amp + 1U;
  }
  return {};
}

std::vector<std::string> query_keys(std::string_view url)
{
  auto const q = url.find('?');
  if (q == std::string_view::npos) { return {}; }
  auto const query = url.substr(q + 1U);
  std::vector<std::string> keys;
  std::size_t pos = 0;
  while (pos < query.size()) {
    auto const amp = query.find('&', pos);
    auto const end = amp == std::string_view::npos ? query.size() : amp;
    auto const seg = query.substr(pos, end - pos);
    auto const eq  = seg.find('=');
    keys.emplace_back(eq == std::string_view::npos ? seg : seg.substr(0, eq));
    if (amp == std::string_view::npos) { break; }
    pos = amp + 1U;
  }
  return keys;
}

std::string make_list_xml(std::vector<kx::ListEntry> const& entries,
                          bool truncated,
                          std::optional<std::string_view> next_token = std::nullopt,
                          std::optional<std::size_t> key_count       = std::nullopt)
{
  std::string xml = "<?xml version=\"1.0\" encoding=\"UTF-8\"?><ListBucketResult><IsTruncated>";
  xml += truncated ? "true" : "false";
  xml += "</IsTruncated>";
  if (key_count.has_value()) { xml += "<KeyCount>" + std::to_string(*key_count) + "</KeyCount>"; }
  if (next_token.has_value()) {
    xml += "<NextContinuationToken>" + std::string{*next_token} + "</NextContinuationToken>";
  }
  for (auto const& e : entries) {
    xml += "<Contents><Key>" + e.key + "</Key><Size>" + std::to_string(e.size) + "</Size>";
    if (!e.etag.empty()) { xml += "<ETag>" + e.etag + "</ETag>"; }
    xml += "</Contents>";
  }
  xml += "</ListBucketResult>";
  return xml;
}

// =================================================================================================
// URI parsing & redaction

TEST(HttpUriParserTest, scheme_classification)
{
  EXPECT_EQ(dh::classify_uri(""), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("://bucket/key"), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("123://bucket/key"), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("/var/data/file.parquet"), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("relative/path.parquet"), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("file:///tmp/a.bin"), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("FILE:/tmp/a.bin"), dh::uri_scheme_kind::local);
  EXPECT_EQ(dh::classify_uri("s3://bucket/key"), dh::uri_scheme_kind::s3);
  EXPECT_EQ(dh::classify_uri("S3://bucket/key"), dh::uri_scheme_kind::s3);
  EXPECT_EQ(dh::classify_uri("http://example.com/a"), dh::uri_scheme_kind::http);
  EXPECT_EQ(dh::classify_uri("HTTP://example.com/a"), dh::uri_scheme_kind::http);
  EXPECT_EQ(dh::classify_uri("https://example.com/a"), dh::uri_scheme_kind::https);
  EXPECT_EQ(dh::classify_uri("Https://example.com/a"), dh::uri_scheme_kind::https);
  EXPECT_EQ(dh::classify_uri("gs://bucket/key"), dh::uri_scheme_kind::unsupported);
  EXPECT_EQ(dh::classify_uri("az://container/blob"), dh::uri_scheme_kind::unsupported);
  EXPECT_EQ(dh::classify_uri("hdfs://nn/path"), dh::uri_scheme_kind::unsupported);
  EXPECT_EQ(dh::classify_uri("rdma_s3://bucket/key"), dh::uri_scheme_kind::unsupported);
}

TEST(HttpUriParserTest, s3_uri_preserves_literal_key_bytes)
{
  auto const simple = dh::parse_s3_uri("s3://my-bucket/dir/part-0.parquet");
  EXPECT_EQ(simple.bucket, "my-bucket");
  EXPECT_EQ(simple.key, "dir/part-0.parquet");

  auto const literal = dh::parse_s3_uri("S3://bkt/year=2026/a%20b?v=1&x=2#frag");
  EXPECT_EQ(literal.bucket, "bkt");
  EXPECT_EQ(literal.key, "year=2026/a%20b?v=1&x=2#frag");

  // Malformed percent sequences, encoded slashes, and literal spaces stay untouched.
  for (std::string_view const key : {"key%ZZ",
                                     "key%A",
                                     "100%x.p",
                                     "a%2Fb.p",
                                     "year=2026/part 0.parquet",
                                     "key?=value",
                                     "a//b"}) {
    auto const parsed = dh::parse_s3_uri("s3://bkt/" + std::string{key});
    EXPECT_EQ(parsed.bucket, "bkt") << key;
    EXPECT_EQ(parsed.key, key) << key;
  }

  auto const double_slash = dh::parse_s3_uri("s3://bkt//leading/slash");
  EXPECT_EQ(double_slash.bucket, "bkt");
  EXPECT_EQ(double_slash.key, "/leading/slash");

  auto const triple_slash = dh::parse_s3_uri("s3://bkt///key");
  EXPECT_EQ(triple_slash.bucket, "bkt");
  EXPECT_EQ(triple_slash.key, "//key");

  EXPECT_EQ(dh::parse_s3_bucket("s3://bkt"), "bkt");
  EXPECT_EQ(dh::parse_s3_bucket("s3://bkt/"), "bkt");
  EXPECT_EQ(dh::parse_s3_bucket("S3://bkt/a/b"), "bkt");

  EXPECT_THROW((void)dh::parse_s3_uri("s3://bkt"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_uri("s3://bkt/"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_uri("s3:///key"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_uri("s3://"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_uri("https://bkt/key"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_uri(std::string_view{"s3://b\x01/key", 11}),
               std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_bucket("s3://"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_bucket("http://bkt"), std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_bucket(std::string_view{"s3://b\x01/key", 11}),
               std::invalid_argument);
  EXPECT_THROW((void)dh::parse_s3_bucket(std::string_view{"s3://b\x7f", 7}), std::invalid_argument);
}

TEST(HttpUriParserTest, http_url_preserves_raw_path_query_strips_fragment_and_handles_ipv6)
{
  {
    auto const u = dh::parse_http_url("HTTPS://Example.COM/a%2Fb/c?x=1%202&y=3#section");
    EXPECT_TRUE(u.tls);
    EXPECT_EQ(u.scheme, "https");
    EXPECT_EQ(u.host, "example.com");
    EXPECT_FALSE(u.is_ipv6);
    EXPECT_EQ(u.port, 443U);
    EXPECT_FALSE(u.has_explicit_port);
    EXPECT_EQ(u.raw_path, "/a%2Fb/c");
    EXPECT_EQ(u.raw_query, "x=1%202&y=3");
    EXPECT_TRUE(u.has_query);
    EXPECT_EQ(u.origin(), "https://example.com:443");
    EXPECT_EQ(u.target(), "/a%2Fb/c?x=1%202&y=3");
    EXPECT_EQ(u.canonical_host_header(), "example.com");
  }
  {
    auto const u = dh::parse_http_url("http://127.0.0.1:9000/p?");
    EXPECT_FALSE(u.tls);
    EXPECT_EQ(u.port, 9000U);
    EXPECT_TRUE(u.has_explicit_port);
    EXPECT_EQ(u.raw_path, "/p");
    EXPECT_EQ(u.raw_query, "");
    EXPECT_TRUE(u.has_query);
    EXPECT_EQ(u.target(), "/p?");
    EXPECT_EQ(u.origin(), "http://127.0.0.1:9000");
    EXPECT_EQ(u.canonical_host_header(), "127.0.0.1:9000");
  }
  {
    auto const u = dh::parse_http_url("https://example.com?token=abc#frag");
    EXPECT_EQ(u.raw_path, "/");
    EXPECT_EQ(u.raw_query, "token=abc");
    EXPECT_TRUE(u.has_query);
    EXPECT_EQ(u.target(), "/?token=abc");
  }
  {
    auto const u = dh::parse_http_url("https://example.com#frag");
    EXPECT_EQ(u.raw_path, "/");
    EXPECT_FALSE(u.has_query);
    EXPECT_EQ(u.target(), "/");
  }
  {
    auto const u = dh::parse_http_url("https://[::1]/obj");
    EXPECT_TRUE(u.is_ipv6);
    EXPECT_EQ(u.host, "::1");
    EXPECT_EQ(u.port, 443U);
    EXPECT_EQ(u.origin(), "https://[::1]:443");
    EXPECT_EQ(u.canonical_host_header(), "[::1]");
  }
  {
    auto const u = dh::parse_http_url("https://[2001:0DB8:0000:0000::1]:8443/obj");
    EXPECT_TRUE(u.is_ipv6);
    EXPECT_EQ(u.host, "2001:db8::1");
    EXPECT_EQ(u.port, 8443U);
    EXPECT_EQ(u.origin(), "https://[2001:db8::1]:8443");
    EXPECT_EQ(u.canonical_host_header(), "[2001:db8::1]:8443");
  }
}

TEST(HttpUriParserTest, http_url_strict_rfc3986_authority_and_ctl_rejections)
{
  std::vector<std::string> const bad_urls = {
    "",
    "s3://bucket/key",
    "ftp://example.com/a",
    "http://user:pass@example.com/a?secret=leak",
    "https://@example.com/a",
    "http:///a",
    "http://./a",
    "http://../a",
    "http://a..b/a",
    "http://:80/a",
    "http://example.com:/a",
    "https://[::1]:/a",
    "http://example.com:0/a",
    "http://example.com:65536/a",
    "http://example.com:999999999999/a",
    "http://example.com:+80/a",
    "http://example.com:-1/a",
    "http://example.com:80abc/a",
    "http://[::1/a",
    "http://[]/a",
    "http://[::1]junk/a",
    "http://[not::valid::ipv6]/a",
    "http://[1:2:3:4:5:6:7:8:9]/a",
    "http://::1/a",
    "http://ex ample.com/a",
    "http://example.com/a b",
    "http://example.com/a?k=v 2",
    "http://evil.com\\@good.com/a",
    "http://example.com/a\r\nX-Injected: 1",
    "http://example.com/a\t",
    "http://example.com/a\x7f",
    "http://example.com/a#frag\r\n",
    "https://example.com/a\x80",
    "https://example.com/\xC3\xA9.parquet",
    "https://example.com/a?k=\x80",
    "https://example.com/a?k=\xFF",
  };

  for (auto const& url : bad_urls) {
    try {
      (void)dh::parse_http_url(url);
      FAIL() << "Expected std::invalid_argument for URL: " << url;
    } catch (std::invalid_argument const& e) {
      std::string_view const msg{e.what()};
      EXPECT_EQ(msg.find("secret=leak"), std::string_view::npos);
      EXPECT_EQ(msg.find("user:pass"), std::string_view::npos);
    }
  }

  // Embedded NUL byte
  std::string const nul_url{"https://example.com/a\0b", 23};
  EXPECT_THROW((void)dh::parse_http_url(nul_url), std::invalid_argument);
}

TEST(HttpUriParserTest, redact_url_strips_http_query_and_preserves_s3)
{
  EXPECT_EQ(dh::redact_url_for_log("https://host/a/b?X-Amz-Signature=abc&k=v#frag"),
            "https://host/a/b");
  EXPECT_EQ(dh::redact_url_for_log("HTTP://HOST:8080/a?secret=1"), "HTTP://HOST:8080/a");
  EXPECT_EQ(dh::redact_url_for_log("https://host?secret=1"), "https://host");
  EXPECT_EQ(dh::redact_url_for_log("https://host/no-query"), "https://host/no-query");
  EXPECT_EQ(dh::redact_url_for_log("s3://bucket/key?v=1#frag"), "s3://bucket/key?v=1#frag");
  EXPECT_EQ(dh::redact_url_for_log("/local/file?x=1"), "/local/file?x=1");

  EXPECT_EQ(dh::redact_urls_in_text(
              "failed on https://h/p?sig=1, http://h2/q?tok=2#f and s3://b/k?v=1 (done)"),
            "failed on https://h/p, http://h2/q and s3://b/k?v=1 (done)");

  // IPv6 literals in prose, standalone, and bracket-wrapped.
  EXPECT_EQ(dh::redact_urls_in_text("https://[::1]:9000/bucket/key?X-Amz-Signature=SECRET"),
            "https://[::1]:9000/bucket/key");
  EXPECT_EQ(
    dh::redact_urls_in_text("failed on https://[::1]:9000/bucket/key?X-Amz-Signature=SECRET (403)"),
    "failed on https://[::1]:9000/bucket/key (403)");
  EXPECT_EQ(dh::redact_urls_in_text("[https://[::1]:9000/bucket/key?X-Amz-Signature=SECRET]"),
            "[https://[::1]:9000/bucket/key]");

  // Internal RFC 3986 sub-delims `,`, `;`, `)` inside queries are fully redacted while trailing
  // prose/wrapper punctuation at the very end of the URL token is preserved.
  EXPECT_EQ(dh::redact_urls_in_text("https://host/k?foo=a,b;c)d&sig=SECRET"), "https://host/k");
  EXPECT_EQ(dh::redact_urls_in_text("(https://host/k?foo=a,b&sig=SECRET),"), "(https://host/k),");
  EXPECT_EQ(dh::redact_urls_in_text("(https://host/k?foo=a)b&sig=SECRET)"), "(https://host/k)");
  EXPECT_EQ(dh::redact_urls_in_text("see https://host/k?foo=a;b&sig=SECRET; done"),
            "see https://host/k; done");

  EXPECT_EQ(dh::redact_urls_in_text("failed 'https://host/o'brien?sig=SECRET', retry"),
            "failed 'https://host/o'brien', retry");
  EXPECT_EQ(dh::redact_urls_in_text("https://host/k?foo=a'b&sig=SECRET"), "https://host/k");

  // Fragment-only URLs (including IPv6).
  EXPECT_EQ(dh::redact_urls_in_text("see https://host/p#frag done"), "see https://host/p done");
  EXPECT_EQ(dh::redact_urls_in_text("https://[::1]:8443/p#frag"), "https://[::1]:8443/p");

  // Malformed unclosed '[' still redacts query safely.
  EXPECT_EQ(dh::redact_urls_in_text("https://[::1/path?sig=SECRET"), "https://[::1/path");
  EXPECT_EQ(dh::redact_urls_in_text("[https://[::1/path?sig=SECRET]"), "[https://[::1/path]");
  EXPECT_EQ(dh::redact_urls_in_text("https://[::1?sig=SECRET]"), "https://[::1]");

  // Scheme boundary: prefixed schemes must not be mistaken for http(s)://.
  EXPECT_EQ(dh::redact_urls_in_text("myhttps://host/p?sig=1"), "myhttps://host/p?sig=1");
  EXPECT_EQ(dh::redact_urls_in_text("x_http://host/p?sig=1"), "x_http://host/p?sig=1");
}

// =================================================================================================
// Header validation, 3-level merge, canonicalization & direct http(s):// binding

TEST(HttpHeaderValidationTest, controlled_headers_banned_on_all_paths)
{
  std::array<std::string_view, 10> const controlled = {
    "Range",
    "If-Match",
    "If-None-Match",
    "If-Range",
    "Content-Length",
    "Transfer-Encoding",
    "Connection",
    "Expect",
    "TE",
    "Upgrade",
  };

  auto const binding = dh::make_direct_http_binding("https://example.com/data.bin", {}, {});

  for (auto const name : controlled) {
    std::string mixed{name};
    for (std::size_t i = 0; i < mixed.size(); i += 2) {
      if (mixed[i] >= 'a' && mixed[i] <= 'z') {
        mixed[i] = static_cast<char>(mixed[i] - 'a' + 'A');
      }
    }
    for (std::string const& variant : {mixed, dh::ascii_to_lower(name)}) {
      std::vector<kx::HttpHeader> const hdrs{kx::HttpHeader{variant, "val"}};

      EXPECT_TRUE(dh::is_controlled_header(variant)) << variant;
      EXPECT_THROW(dh::validate_static_headers(hdrs), std::invalid_argument) << variant;
      EXPECT_THROW(dh::validate_s3_static_headers(hdrs), std::invalid_argument) << variant;
      EXPECT_THROW(dh::validate_dynamic_headers(hdrs), kx::CredentialError) << variant;

      kx::AuthorizedRequest const dyn{"https://example.com/data.bin", hdrs};
      EXPECT_THROW((void)dh::validate_authorized_direct_request(binding, {}, dyn),
                   kx::CredentialError)
        << variant;
      EXPECT_THROW((void)dh::validate_authorized_s3_request({}, dyn), kx::CredentialError)
        << variant;

      std::string err;
      EXPECT_FALSE(dh::try_validate_authorized_s3_request({}, dyn, &err).has_value()) << variant;
      EXPECT_FALSE(err.empty()) << variant;
    }
  }
}

TEST(HttpHeaderValidationTest, syntax_and_s3_static_header_blacklist)
{
  // Syntax rejections
  auto const expect_bad_static = [](kx::HttpHeader h) {
    std::array<kx::HttpHeader, 1> const arr{std::move(h)};
    EXPECT_THROW(dh::validate_static_headers(arr), std::invalid_argument);
  };
  expect_bad_static(kx::HttpHeader{"", "v"});
  expect_bad_static(kx::HttpHeader{"Bad Name", "v"});
  expect_bad_static(kx::HttpHeader{"Bad:Name", "v"});
  expect_bad_static(kx::HttpHeader{"X-Test", "a\r\nb"});
  expect_bad_static(kx::HttpHeader{"X-Test", "a\nb"});
  expect_bad_static(kx::HttpHeader{"X-Test", std::string{"a\0b", 3}});
  expect_bad_static(kx::HttpHeader{"X-Test", "a\x7f"});

  // HTAB and printable ASCII are valid
  std::array<kx::HttpHeader, 1> const valid_tab{kx::HttpHeader{"X-Custom_1", "a\tb value"}};
  EXPECT_NO_THROW(dh::validate_static_headers(valid_tab));

  // S3 static blacklist
  std::vector<std::string> const s3_banned = {
    "Host",
    "host",
    "Authorization",
    "AUTHORIZATION",
    "Cookie",
    "Proxy-Authorization",
    "X-Amz-Date",
    "x-amz-security-token",
    "X-AMZ-CONTENT-SHA256",
  };
  for (auto const& name : s3_banned) {
    EXPECT_TRUE(dh::is_s3_forbidden_static_header(name));
    std::string const val = dh::ascii_iequals(name, "host") ? "example.com" : "val";
    std::vector<kx::HttpHeader> const hdrs{kx::HttpHeader{name, val}};
    EXPECT_THROW(dh::validate_s3_static_headers(hdrs), std::invalid_argument);
    EXPECT_FALSE(
      dh::try_validate_authorized_s3_request(hdrs, kx::AuthorizedRequest{"https://s3/b/k", {}})
        .has_value());
  }

  // Custom gateway headers (including X-Amzn-* which is not X-Amz-*) are allowed on S3 static
  // paths and merge cleanly with dynamic S3 headers.
  std::vector<kx::HttpHeader> const s3_allowed = {
    kx::HttpHeader{"X-Tenant-Id", "tenant-42"},
    kx::HttpHeader{"X-Api-Key", "api-key-value"},
    kx::HttpHeader{"X-Amzn-Trace-Id", "Root=1-5e645f3e"},
  };
  EXPECT_NO_THROW(dh::validate_s3_static_headers(s3_allowed));
  {
    auto const ok = dh::validate_authorized_s3_request(
      s3_allowed,
      kx::AuthorizedRequest{"https://s3.example/b/k?X-Amz-Signature=deadbeef",
                            {kx::HttpHeader{"Host", "s3.example"}}});
    EXPECT_EQ(find_header(ok.headers, "x-tenant-id"), "tenant-42");
    EXPECT_EQ(find_header(ok.headers, "x-amzn-trace-id"), "Root=1-5e645f3e");
    EXPECT_EQ(find_header(ok.headers, "host"), "s3.example");
  }

  // S3 validation rejects invalid URL and invalid Host header without leaking query secrets.
  {
    kx::AuthorizedRequest const bad_url{"http://user:pass@s3.example/b/k?X-Amz-Signature=SECRET",
                                        {}};
    try {
      (void)dh::validate_authorized_s3_request(s3_allowed, bad_url);
      FAIL() << "expected CredentialError for invalid S3 URL";
    } catch (kx::CredentialError const& e) {
      std::string_view const what{e.what()};
      EXPECT_EQ(what.find("SECRET"), std::string_view::npos);
      EXPECT_EQ(what.find("user:pass"), std::string_view::npos);
    }

    std::string err;
    EXPECT_FALSE(dh::try_validate_authorized_s3_request(s3_allowed, bad_url, &err).has_value());
    EXPECT_FALSE(err.empty());
    EXPECT_EQ(err.find("SECRET"), std::string::npos);
  }
  {
    kx::AuthorizedRequest const bad_host{
      "https://s3.example/b/k?X-Amz-Signature=SECRET",
      {kx::HttpHeader{"Host", "bad host https://leak/p?X-Amz-Signature=SECRET"}}};
    try {
      (void)dh::validate_authorized_s3_request(s3_allowed, bad_host);
      FAIL() << "expected CredentialError for invalid Host header";
    } catch (kx::CredentialError const& e) {
      EXPECT_EQ(std::string_view{e.what()}.find("SECRET"), std::string_view::npos);
    }
    std::string err;
    EXPECT_FALSE(dh::try_validate_authorized_s3_request(s3_allowed, bad_host, &err).has_value());
    EXPECT_EQ(err.find("SECRET"), std::string::npos);
  }
}

TEST(HttpHeaderValidationTest, three_level_merge_and_canonical_static_headers)
{
  std::vector<kx::HttpHeader> const defaults = {
    {"X-A", "1"},
    {"x-a", "2"},  // within-level last-writer-wins
    {"X-B", "default-b"},
    {"X-Token", "Bearer AbCdEf=="},
  };
  std::vector<kx::HttpHeader> const obj = {
    {"x-b", "Object-B"},
    {"X-C", "object-c"},
  };
  std::vector<kx::HttpHeader> const dyn = {
    {"X-C", "dyn-c"},
    {"X-D", "dyn-d"},
  };

  auto const merged = dh::merge_three_level_headers(defaults, obj, dyn);
  ASSERT_EQ(merged.size(), 5U);
  EXPECT_EQ(find_header(merged, "x-a"), "2");
  EXPECT_EQ(find_header(merged, "x-b"), "Object-B");
  EXPECT_EQ(find_header(merged, "x-c"), "dyn-c");
  EXPECT_EQ(find_header(merged, "x-d"), "dyn-d");
  EXPECT_EQ(find_header(merged, "x-token"), "Bearer AbCdEf==");

  auto const canon1 = dh::canonicalize_static_headers(defaults, obj);
  std::vector<kx::HttpHeader> const alt_defaults{kx::HttpHeader{"x-B", "old"},
                                                 kx::HttpHeader{"X-Token", "Bearer AbCdEf=="},
                                                 kx::HttpHeader{"X-A", "2"}};
  std::vector<kx::HttpHeader> const alt_obj{kx::HttpHeader{"x-c", "object-c"},
                                            kx::HttpHeader{"X-B", "Object-B"}};
  auto const canon2 = dh::canonicalize_static_headers(alt_defaults, alt_obj);
  EXPECT_EQ(canon1, canon2);
  ASSERT_EQ(canon1.size(), 4U);
  EXPECT_EQ(canon1[0], (kx::HttpHeader{"x-a", "2"}));
  EXPECT_EQ(canon1[1], (kx::HttpHeader{"x-b", "Object-B"}));
  EXPECT_EQ(canon1[2], (kx::HttpHeader{"x-c", "object-c"}));
  EXPECT_EQ(canon1[3], (kx::HttpHeader{"x-token", "Bearer AbCdEf=="}));

  // canonicalize_static_headers rejects invalid/controlled headers in either layer.
  std::vector<kx::HttpHeader> const bad_hdr{kx::HttpHeader{"Range", "bytes=0-1"}};
  std::vector<kx::HttpHeader> const bad_name{kx::HttpHeader{"Bad Name", "v"}};
  EXPECT_THROW((void)dh::canonicalize_static_headers(bad_hdr, obj), std::invalid_argument);
  EXPECT_THROW((void)dh::canonicalize_static_headers(defaults, bad_hdr), std::invalid_argument);
  EXPECT_THROW((void)dh::canonicalize_static_headers(bad_name, {}), std::invalid_argument);
  EXPECT_THROW((void)dh::canonicalize_static_headers({}, bad_name), std::invalid_argument);
}

TEST(HttpHeaderValidationTest, direct_http_binding_enforces_origin_path_and_effective_host)
{
  // Standard direct HTTPS object without explicit Host override.
  auto const binding =
    dh::make_direct_http_binding("https://data.example:443/a/b.parquet?sig=old", {}, {});
  EXPECT_EQ(binding.scheme, "https");
  EXPECT_EQ(binding.host, "data.example");
  EXPECT_EQ(binding.port, 443U);
  EXPECT_EQ(binding.raw_path, "/a/b.parquet");
  EXPECT_EQ(binding.effective_host_header, "data.example");

  // Query rotation + dynamic auth header + same effective Host allowed; single Host emitted.
  {
    kx::AuthorizedRequest const req{
      "https://DATA.EXAMPLE/a/b.parquet?sig=rotated",
      {kx::HttpHeader{"Authorization", "Bearer new"}, kx::HttpHeader{"Host", "data.example:443"}}};
    auto const validated = dh::validate_authorized_direct_request(binding, {}, req);
    EXPECT_EQ(validated.url.target(), "/a/b.parquet?sig=rotated");
    EXPECT_EQ(count_header(validated.headers, "host"), 1U);
    EXPECT_EQ(find_header(validated.headers, "authorization"), "Bearer new");
  }

  // Reject https -> http downgrade
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 binding, {}, kx::AuthorizedRequest{"http://data.example/a/b.parquet", {}}),
               kx::CredentialError);
  // Reject cross-origin host redirect
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 binding, {}, kx::AuthorizedRequest{"https://evil.example/a/b.parquet", {}}),
               kx::CredentialError);
  // Reject cross-origin port change
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 binding, {}, kx::AuthorizedRequest{"https://data.example:8443/a/b.parquet", {}}),
               kx::CredentialError);
  // Reject path drift (including encoded vs unencoded slash/space drift)
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 binding, {}, kx::AuthorizedRequest{"https://data.example/a/other.parquet", {}}),
               kx::CredentialError);
  {
    auto const enc_binding =
      dh::make_direct_http_binding("https://data.example/a%2Fb/c%20d.parquet", {}, {});
    EXPECT_THROW(
      (void)dh::validate_authorized_direct_request(
        enc_binding, {}, kx::AuthorizedRequest{"https://data.example/a/b/c%20d.parquet", {}}),
      kx::CredentialError);
    EXPECT_THROW(
      (void)dh::validate_authorized_direct_request(
        enc_binding, {}, kx::AuthorizedRequest{"https://data.example/a%2Fb/c%2520d.parquet", {}}),
      kx::CredentialError);
  }
  // Reject invalid dynamic URL and verify query secrets are redacted from CredentialError::what().
  {
    try {
      (void)dh::validate_authorized_direct_request(
        binding,
        {},
        kx::AuthorizedRequest{"https://user:pass@data.example/a/b.parquet?sig=SECRET", {}});
      FAIL() << "expected CredentialError for invalid URL";
    } catch (kx::CredentialError const& e) {
      std::string_view const what{e.what()};
      EXPECT_EQ(what.find("SECRET"), std::string_view::npos);
      EXPECT_EQ(what.find("user:pass"), std::string_view::npos);
    }
    try {
      (void)dh::validate_authorized_direct_request(
        binding,
        {},
        kx::AuthorizedRequest{"https://data.example/a/b.parquet?X-Amz-Signature=SECRET",
                              {kx::HttpHeader{"Host", "bad host"}}});
      FAIL() << "expected CredentialError for malformed Host";
    } catch (kx::CredentialError const& e) {
      EXPECT_EQ(std::string_view{e.what()}.find("SECRET"), std::string_view::npos);
    }
  }
  // Reject tampered Host header
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 binding,
                 {},
                 kx::AuthorizedRequest{"https://data.example/a/b.parquet",
                                       {kx::HttpHeader{"Host", "evil.example"}}}),
               kx::CredentialError);
  // Reject tampered Host even if followed by a matching duplicate Host header
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 binding,
                 {},
                 kx::AuthorizedRequest{"https://data.example/a/b.parquet",
                                       {kx::HttpHeader{"Host", "evil.example"},
                                        kx::HttpHeader{"Host", "data.example"}}}),
               kx::CredentialError);

  // Port-80 normalization and http -> https scheme switch rejection.
  {
    auto const http_binding = dh::make_direct_http_binding("http://data.example:80/p", {}, {});
    EXPECT_EQ(http_binding.scheme, "http");
    EXPECT_EQ(http_binding.port, 80U);
    EXPECT_EQ(http_binding.effective_host_header, "data.example");
    EXPECT_NO_THROW((void)dh::validate_authorized_direct_request(
      http_binding, {}, kx::AuthorizedRequest{"http://data.example/p?t=1", {}}));
    EXPECT_THROW((void)dh::validate_authorized_direct_request(
                   http_binding, {}, kx::AuthorizedRequest{"https://data.example/p", {}}),
                 kx::CredentialError);
  }

  // make_direct_http_binding rejects invalid URL, controlled headers, and bad static Host.
  EXPECT_THROW((void)dh::make_direct_http_binding("s3://bucket/key", {}, {}),
               std::invalid_argument);
  {
    std::vector<kx::HttpHeader> const ctrl{kx::HttpHeader{"Range", "bytes=0-1"}};
    std::vector<kx::HttpHeader> const bad_host{kx::HttpHeader{"Host", "bad host"}};
    EXPECT_THROW((void)dh::make_direct_http_binding("https://data.example/p", ctrl, {}),
                 std::invalid_argument);
    EXPECT_THROW((void)dh::make_direct_http_binding("https://data.example/p", {}, ctrl),
                 std::invalid_argument);
    EXPECT_THROW((void)dh::make_direct_http_binding("https://data.example/p", bad_host, {}),
                 std::invalid_argument);
    EXPECT_THROW((void)dh::make_direct_http_binding("https://data.example/p", {}, bad_host),
                 std::invalid_argument);
  }

  // Non-empty default_headers with level-2 object_headers Host override.
  {
    std::vector<kx::HttpHeader> const default_hdrs{kx::HttpHeader{"Host", "default-vhost.internal"},
                                                   kx::HttpHeader{"X-Tenant", "t0"}};
    std::vector<kx::HttpHeader> const obj_hdrs{kx::HttpHeader{"host", "object-vhost.internal:443"}};
    auto const lvl2_binding =
      dh::make_direct_http_binding("https://10.0.0.5:8443/file.parquet", default_hdrs, obj_hdrs);
    EXPECT_EQ(lvl2_binding.effective_host_header, "object-vhost.internal");

    auto const static_merged = dh::merge_headers(default_hdrs, obj_hdrs);
    auto const ok            = dh::validate_authorized_direct_request(
      lvl2_binding,
      static_merged,
      kx::AuthorizedRequest{"https://10.0.0.5:8443/file.parquet?t=1",
                                       {kx::HttpHeader{"Host", "OBJECT-VHOST.INTERNAL"}}});
    EXPECT_EQ(count_header(ok.headers, "host"), 1U);
    EXPECT_EQ(find_header(ok.headers, "x-tenant"), "t0");

    // Trying to revert to level-1 Host is rejected.
    EXPECT_THROW((void)dh::validate_authorized_direct_request(
                   lvl2_binding,
                   static_merged,
                   kx::AuthorizedRequest{"https://10.0.0.5:8443/file.parquet",
                                         {kx::HttpHeader{"Host", "default-vhost.internal"}}}),
                 kx::CredentialError);
  }

  // Static Host virtual-host override + deduplication to a single wire Host header.
  std::vector<kx::HttpHeader> const static_vhost{kx::HttpHeader{"Host", "vhost.internal"}};
  auto const vhost_binding =
    dh::make_direct_http_binding("https://10.0.0.5:8443/file.parquet", {}, static_vhost);
  EXPECT_EQ(vhost_binding.effective_host_header, "vhost.internal");

  auto const vhost_ok1 = dh::validate_authorized_direct_request(
    vhost_binding,
    static_vhost,
    kx::AuthorizedRequest{"https://10.0.0.5:8443/file.parquet?t=2", {}});
  EXPECT_EQ(count_header(vhost_ok1.headers, "host"), 1U);
  EXPECT_EQ(find_header(vhost_ok1.headers, "host"), "vhost.internal");

  auto const vhost_ok2 = dh::validate_authorized_direct_request(
    vhost_binding,
    static_vhost,
    kx::AuthorizedRequest{"https://10.0.0.5:8443/file.parquet?t=3",
                          {kx::HttpHeader{"host", "VHOST.INTERNAL:443"}}});
  EXPECT_EQ(count_header(vhost_ok2.headers, "host"), 1U);

  // Attempting to switch Host back to raw IP or another tenant is rejected.
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 vhost_binding,
                 static_vhost,
                 kx::AuthorizedRequest{"https://10.0.0.5:8443/file.parquet",
                                       {kx::HttpHeader{"Host", "10.0.0.5:8443"}}}),
               kx::CredentialError);

  // IPv6 binding canonicalizes expanded forms and rejects different IPv6 hosts.
  auto const v6_binding = dh::make_direct_http_binding("https://[::1]:8443/p", {}, {});
  EXPECT_NO_THROW((void)dh::validate_authorized_direct_request(
    v6_binding,
    {},
    kx::AuthorizedRequest{"https://[0:0:0:0:0:0:0:1]:8443/p?q=1",
                          {kx::HttpHeader{"Host", "[::1]:8443"}}}));
  EXPECT_THROW((void)dh::validate_authorized_direct_request(
                 v6_binding, {}, kx::AuthorizedRequest{"https://[::2]:8443/p", {}}),
               kx::CredentialError);
}

// =================================================================================================
// SigV4 & built-in authorizers

TEST(HttpSigV4Test, helpers_and_aws_published_vectors)
{
  EXPECT_EQ(s3::sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(s3::sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  EXPECT_EQ(s3::uri_encode("a/b c~-_.?=#%", /*encode_slash=*/false), "a/b%20c~-_.%3F%3D%23%25");
  EXPECT_EQ(s3::uri_encode("a/b c", /*encode_slash=*/true), "a%2Fb%20c");
  // Literal `%` and UTF-8 bytes are percent-encoded once (cuCascade parity).
  EXPECT_EQ(s3::uri_encode("a%2Fb.parquet", /*encode_slash=*/false), "a%252Fb.parquet");
  EXPECT_EQ(s3::uri_encode("100%.parquet", /*encode_slash=*/false), "100%25.parquet");
  EXPECT_EQ(s3::uri_encode("\xE4\xB8\xAD\xE6\x96\x87.parquet", /*encode_slash=*/false),
            "%E4%B8%AD%E6%96%87.parquet");

  // AWS SigV4 documentation example timestamp: 2013-05-24T00:00:00Z
  constexpr std::time_t k_ts = 1369353600;
  auto const creds           = aws_example_creds();

  // 1. Presigned URL vector (GET /test.txt, 86400s)
  auto const presigned = s3::presign_url(
    "GET", "https", "examplebucket.s3.amazonaws.com", "/test.txt", creds, k_ts, 86400s);
  EXPECT_EQ(presigned,
            "https://examplebucket.s3.amazonaws.com/test.txt?"
            "X-Amz-Algorithm=AWS4-HMAC-SHA256&"
            "X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%2Faws4_request&"
            "X-Amz-Date=20130524T000000Z&"
            "X-Amz-Expires=86400&"
            "X-Amz-SignedHeaders=host&"
            "X-Amz-Signature=aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404");

  // presign_url leaves already-encoded canonical URI untouched (no double-encoding of %20).
  auto const pre_encoded = s3::presign_url("GET",
                                           "https",
                                           "examplebucket.s3.amazonaws.com",
                                           "/path/with%20space.parquet",
                                           creds,
                                           k_ts,
                                           300s);
  EXPECT_EQ(pre_encoded.find("https://examplebucket.s3.amazonaws.com/path/with%20space.parquet?"),
            0U);
  EXPECT_EQ(pre_encoded.find("%2520"), std::string::npos);

  // GET vs HEAD produce distinct presigned signatures.
  auto const presigned_head = s3::presign_url(
    "HEAD", "https", "examplebucket.s3.amazonaws.com", "/test.txt", creds, k_ts, 86400s);
  EXPECT_NE(query_value(presigned, "X-Amz-Signature"),
            query_value(presigned_head, "X-Amz-Signature"));

  // 2. Header-signing vector (GET /test.txt with Range: bytes=0-9)
  std::vector<kx::HttpHeader> const extra{kx::HttpHeader{"Range", "bytes=0-9"}};
  auto const signed_req = s3::sign_request("GET",
                                           "examplebucket.s3.amazonaws.com",
                                           "/test.txt",
                                           "",
                                           s3::sha256_hex(""),
                                           extra,
                                           creds,
                                           k_ts);
  auto const auth       = find_header(signed_req.headers, "authorization");
  ASSERT_TRUE(auth.has_value());
  EXPECT_EQ(*auth,
            "AWS4-HMAC-SHA256 "
            "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, "
            "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
            "Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41");

  // 3. Trimall (collapsing internal spaces/tabs) and duplicate extra_headers merging with ','.
  {
    std::vector<kx::HttpHeader> const dup_extra{
      kx::HttpHeader{"X-Custom", "  alpha   beta\t\tgamma  "},
      kx::HttpHeader{"x-custom", "\tdelta  epsilon "},
    };
    std::vector<kx::HttpHeader> const merged_extra{
      kx::HttpHeader{"X-Custom", "alpha beta gamma,delta epsilon"},
    };
    auto const signed_dup = s3::sign_request("GET",
                                             "examplebucket.s3.amazonaws.com",
                                             "/test.txt",
                                             "",
                                             s3::sha256_hex(""),
                                             dup_extra,
                                             creds,
                                             k_ts);
    auto const signed_one = s3::sign_request("GET",
                                             "examplebucket.s3.amazonaws.com",
                                             "/test.txt",
                                             "",
                                             s3::sha256_hex(""),
                                             merged_extra,
                                             creds,
                                             k_ts);
    auto const auth_dup   = find_header(signed_dup.headers, "authorization");
    auto const auth_one   = find_header(signed_one.headers, "authorization");
    ASSERT_TRUE(auth_dup.has_value());
    ASSERT_TRUE(auth_one.has_value());
    EXPECT_EQ(*auth_dup, *auth_one);
    EXPECT_NE(auth_dup->find("SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-custom,"),
              std::string_view::npos);
    EXPECT_EQ(count_header(signed_dup.headers, "x-custom"), 1U);
    EXPECT_EQ(find_header(signed_dup.headers, "x-custom"), "alpha   beta\t\tgamma,delta  epsilon");

    // Colliding extra_headers with signer-owned single-valued headers must be rejected.
    for (std::string_view const owned :
         {"Authorization", "Host", "X-Amz-Date", "X-Amz-Content-Sha256", "X-Amz-Security-Token"}) {
      std::vector<kx::HttpHeader> const collide_extra{kx::HttpHeader{std::string{owned}, "extra"}};
      EXPECT_THROW((void)s3::sign_request("GET",
                                          "examplebucket.s3.amazonaws.com",
                                          "/test.txt",
                                          "",
                                          s3::sha256_hex(""),
                                          collide_extra,
                                          creds,
                                          k_ts),
                   std::invalid_argument)
        << "header=" << owned;
    }
  }

  // 4. STS session token participates in both signing modes.
  auto sts_creds           = creds;
  sts_creds.session_token  = "FwoGZXIvYXdzEBYaDToken==";
  auto const presigned_sts = s3::presign_url(
    "GET", "https", "examplebucket.s3.amazonaws.com", "/test.txt", sts_creds, k_ts, 60s);
  EXPECT_NE(presigned_sts.find("X-Amz-Security-Token=FwoGZXIvYXdzEBYaDToken%3D%3D"),
            std::string::npos);

  auto const signed_sts = s3::sign_request("GET",
                                           "examplebucket.s3.amazonaws.com",
                                           "/test.txt",
                                           "",
                                           s3::sha256_hex(""),
                                           {},
                                           sts_creds,
                                           k_ts);
  EXPECT_EQ(find_header(signed_sts.headers, "x-amz-security-token"), sts_creds.session_token);
  auto const auth_sts = find_header(signed_sts.headers, "authorization");
  ASSERT_TRUE(auth_sts.has_value());
  EXPECT_NE(auth_sts->find("x-amz-security-token"), std::string_view::npos);

  // 5. Negative input rejections for sign_request and presign_url.
  {
    auto bad = creds;
    bad.access_key.clear();
    EXPECT_THROW((void)s3::sign_request("GET", "h", "/k", "", s3::sha256_hex(""), {}, bad, k_ts),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "h", "/k", bad, k_ts, 60s),
                 std::invalid_argument);

    bad = creds;
    bad.secret_key.clear();
    EXPECT_THROW((void)s3::sign_request("GET", "h", "/k", "", s3::sha256_hex(""), {}, bad, k_ts),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "h", "/k", bad, k_ts, 60s),
                 std::invalid_argument);

    bad = creds;
    bad.region.clear();
    EXPECT_THROW((void)s3::sign_request("GET", "h", "/k", "", s3::sha256_hex(""), {}, bad, k_ts),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "h", "/k", bad, k_ts, 60s),
                 std::invalid_argument);

    bad = creds;
    bad.service.clear();
    EXPECT_THROW((void)s3::sign_request("GET", "h", "/k", "", s3::sha256_hex(""), {}, bad, k_ts),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "h", "/k", bad, k_ts, 60s),
                 std::invalid_argument);

    EXPECT_THROW((void)s3::sign_request("", "h", "/k", "", s3::sha256_hex(""), {}, creds, k_ts),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::sign_request("GET", "", "/k", "", s3::sha256_hex(""), {}, creds, k_ts),
                 std::invalid_argument);
    std::vector<kx::HttpHeader> const empty_name_hdr{kx::HttpHeader{"", "v"}};
    EXPECT_THROW(
      (void)s3::sign_request("GET", "h", "/k", "", s3::sha256_hex(""), empty_name_hdr, creds, k_ts),
      std::invalid_argument);
    std::vector<kx::HttpHeader> const auth_hdr{kx::HttpHeader{"Authorization", "Bearer fake"}};
    EXPECT_THROW(
      (void)s3::sign_request("GET", "h", "/k", "", s3::sha256_hex(""), auth_hdr, creds, k_ts),
      std::invalid_argument);

    EXPECT_THROW((void)s3::presign_url("", "https", "h", "/k", creds, k_ts, 60s),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "", "h", "/k", creds, k_ts, 60s),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "", "/k", creds, k_ts, 60s),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "h", "/k", creds, k_ts, 0s),
                 std::invalid_argument);
    EXPECT_THROW((void)s3::presign_url("GET", "https", "h", "/k", creds, k_ts, -1s),
                 std::invalid_argument);
  }
}

TEST(HttpSigV4Test, presigned_and_header_authorizers_endpoints_and_list_signing)
{
  // S3Credentials default values and expires_at copy preservation.
  {
    kx::S3Credentials empty_creds{};
    EXPECT_TRUE(empty_creds.access_key_id.empty());
    EXPECT_TRUE(empty_creds.secret_access_key.empty());
    EXPECT_TRUE(empty_creds.session_token.empty());
    EXPECT_FALSE(empty_creds.expires_at.has_value());

    auto const expiry            = std::chrono::system_clock::now() + std::chrono::hours{1};
    auto creds_with_expiry       = sample_s3_creds("tok");
    creds_with_expiry.expires_at = expiry;
    auto const copied            = creds_with_expiry;
    ASSERT_TRUE(copied.expires_at.has_value());
    EXPECT_EQ(*copied.expires_at, expiry);
  }

  // Endpoint normalization: drop default ports (:443 on https, :80 on http), keep non-default.
  {
    kx::SigV4PresignedAuthorizer a{
      sample_s3_creds("temporary/session+token="), "us-east-1", "HTTPS://Store.Example:443", 30min};
    auto const req =
      a.authorize(kx::ObjectRef{"bkt", "dir/a b?1.parquet"}, kx::HttpMethod::GET, 120s);
    EXPECT_TRUE(req.headers.empty());
    EXPECT_EQ(req.url.find("https://store.example/bkt/dir/a%20b%3F1.parquet?"), 0U);
    EXPECT_EQ(query_value(req.url, "X-Amz-Expires"), "120");
    EXPECT_EQ(query_value(req.url, "X-Amz-Security-Token"), "temporary%2Fsession%2Btoken%3D");
    EXPECT_TRUE(is_lower_hex_64(query_value(req.url, "X-Amz-Signature")));
    EXPECT_NO_THROW((void)dh::validate_authorized_s3_request({}, req));

    // Leading-slash object key keeps the literal leading slash (//foo).
    auto const leading = a.authorize(kx::ObjectRef{"bkt", "/foo"}, kx::HttpMethod::GET, 60s);
    EXPECT_EQ(leading.url.find("https://store.example/bkt//foo?"), 0U);

    // Distinct GET vs HEAD signatures on SigV4PresignedAuthorizer.
    auto const get_req  = a.authorize(kx::ObjectRef{"bkt", "k"}, kx::HttpMethod::GET, 60s);
    auto const head_req = a.authorize(kx::ObjectRef{"bkt", "k"}, kx::HttpMethod::HEAD, 60s);
    EXPECT_NE(query_value(get_req.url, "X-Amz-Signature"),
              query_value(head_req.url, "X-Amz-Signature"));

    // Non-positive timeout falls back to custom default_ttl (30min == 1800s).
    auto const fallback = a.authorize(kx::ObjectRef{"bkt", "k"}, kx::HttpMethod::HEAD, 0s);
    EXPECT_EQ(query_value(fallback.url, "X-Amz-Expires"), "1800");

    // Presigned LIST: sorted query keys, 64-char lowercase hex signature, STS token.
    auto const list_req = a.authorize_list("bkt", "list-type=2&max-keys=10&prefix=p%2F", 90s);
    EXPECT_TRUE(list_req.headers.empty());
    EXPECT_EQ(list_req.url.find("https://store.example/bkt?"), 0U);
    EXPECT_NE(list_req.url.find("list-type=2"), std::string::npos);
    EXPECT_EQ(query_value(list_req.url, "X-Amz-Security-Token"), "temporary%2Fsession%2Btoken%3D");
    EXPECT_TRUE(is_lower_hex_64(query_value(list_req.url, "X-Amz-Signature")));
    auto const keys = query_keys(list_req.url);
    EXPECT_TRUE(std::is_sorted(keys.begin(), keys.end()));
    EXPECT_NO_THROW((void)dh::validate_authorized_s3_request({}, list_req));
  }
  {
    // Presigned authorizer with http://, non-default port, default port :80, and https://host:80.
    kx::SigV4PresignedAuthorizer minio{sample_s3_creds(), "us-east-1", "http://minio.local:9000"};
    auto const minio_req =
      minio.authorize(kx::ObjectRef{"bucket", "object.parquet"}, kx::HttpMethod::GET, 60s);
    EXPECT_EQ(minio_req.url.find("http://minio.local:9000/bucket/object.parquet?"), 0U);
    EXPECT_TRUE(is_lower_hex_64(query_value(minio_req.url, "X-Amz-Signature")));

    kx::SigV4PresignedAuthorizer http80{sample_s3_creds(), "us-east-1", "http://store.example:80"};
    auto const http80_req = http80.authorize(kx::ObjectRef{"b", "k"}, kx::HttpMethod::GET, 60s);
    EXPECT_EQ(http80_req.url.find("http://store.example/b/k?"), 0U);

    kx::SigV4PresignedAuthorizer https80{
      sample_s3_creds(), "us-east-1", "https://store.example:80"};
    auto const https80_req = https80.authorize(kx::ObjectRef{"b", "k"}, kx::HttpMethod::GET, 60s);
    EXPECT_EQ(https80_req.url.find("https://store.example:80/b/k?"), 0U);
  }
  {
    kx::SigV4HeaderAuthorizer a{sample_s3_creds("tok123"), "us-west-2", "http://minio.local:9000"};
    auto const get_req  = a.authorize(kx::ObjectRef{"bkt", "k/1"}, kx::HttpMethod::GET, 30s);
    auto const head_req = a.authorize(kx::ObjectRef{"bkt", "k/1"}, kx::HttpMethod::HEAD, 30s);
    EXPECT_EQ(get_req.url, "http://minio.local:9000/bkt/k/1");
    EXPECT_EQ(find_header(get_req.headers, "host"), "minio.local:9000");
    EXPECT_EQ(find_header(get_req.headers, "x-amz-security-token"), "tok123");
    auto const get_auth  = find_header(get_req.headers, "authorization");
    auto const head_auth = find_header(head_req.headers, "authorization");
    ASSERT_TRUE(get_auth.has_value());
    ASSERT_TRUE(head_auth.has_value());
    EXPECT_NE(*get_auth, *head_auth);
    EXPECT_NO_THROW((void)dh::validate_authorized_s3_request({}, get_req));

    auto const list_req = a.authorize_list("bkt", "list-type=2&max-keys=50&prefix=a", 30s);
    EXPECT_EQ(list_req.url, "http://minio.local:9000/bkt?list-type=2&max-keys=50&prefix=a");
    EXPECT_NO_THROW((void)dh::validate_authorized_s3_request({}, list_req));
  }
  {
    // IPv6 endpoint canonicalization with default port dropped
    kx::SigV4HeaderAuthorizer a{sample_s3_creds(), "us-east-1", "HTTPS://[::1]:443"};
    auto const req = a.authorize(kx::ObjectRef{"bkt", "obj"}, kx::HttpMethod::GET, 10s);
    EXPECT_EQ(req.url, "https://[::1]/bkt/obj");
    EXPECT_EQ(find_header(req.headers, "host"), "[::1]");
  }
  {
    // Default port :80 dropped on http and non-default port matching other scheme's default kept
    kx::SigV4HeaderAuthorizer h_http80{sample_s3_creds(), "us-east-1", "http://store.example:80"};
    auto const req80 = h_http80.authorize(kx::ObjectRef{"bkt", "obj"}, kx::HttpMethod::GET, 10s);
    EXPECT_EQ(req80.url, "http://store.example/bkt/obj");
    EXPECT_EQ(find_header(req80.headers, "host"), "store.example");

    kx::SigV4HeaderAuthorizer h_http443{sample_s3_creds(), "us-east-1", "http://store.example:443"};
    auto const req443 = h_http443.authorize(kx::ObjectRef{"bkt", "obj"}, kx::HttpMethod::GET, 10s);
    EXPECT_EQ(req443.url, "http://store.example:443/bkt/obj");
    EXPECT_EQ(find_header(req443.headers, "host"), "store.example:443");

    kx::SigV4HeaderAuthorizer h_https80{sample_s3_creds(), "us-east-1", "https://store.example:80"};
    auto const reqs80 = h_https80.authorize(kx::ObjectRef{"bkt", "obj"}, kx::HttpMethod::GET, 10s);
    EXPECT_EQ(reqs80.url, "https://store.example:80/bkt/obj");
    EXPECT_EQ(find_header(reqs80.headers, "host"), "store.example:80");
  }

  // Construction & call-time rejections
  EXPECT_THROW(
    (kx::SigV4PresignedAuthorizer{kx::S3Credentials{"", "s", ""}, "us-east-1", "https://h"}),
    kx::CredentialError);
  EXPECT_THROW(
    (kx::SigV4PresignedAuthorizer{kx::S3Credentials{"ak", "", ""}, "us-east-1", "https://h"}),
    kx::CredentialError);
  EXPECT_THROW((kx::SigV4PresignedAuthorizer{sample_s3_creds(), "", "https://h"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4PresignedAuthorizer{sample_s3_creds(), "us-east-1", "https://h", 0s}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", ""}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", "s3://h"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", "https://h/path"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", "https://u@h"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", "https://h:"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", "https://h:99999"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds(), "us-east-1", "https://[::1"}),
               kx::CredentialError);
  EXPECT_THROW((kx::SigV4HeaderAuthorizer{sample_s3_creds("bad\r\ntok"), "us-east-1", "https://h"}),
               kx::CredentialError);

  kx::SigV4PresignedAuthorizer valid_p{sample_s3_creds(), "us-east-1", "https://s3.example"};
  kx::SigV4HeaderAuthorizer valid_h{sample_s3_creds(), "us-east-1", "https://s3.example"};

  EXPECT_THROW((void)valid_p.authorize(kx::ObjectRef{"", "k"}, kx::HttpMethod::GET, 10s),
               kx::CredentialError);
  EXPECT_THROW((void)valid_p.authorize(kx::ObjectRef{"b", ""}, kx::HttpMethod::GET, 10s),
               kx::CredentialError);
  EXPECT_THROW((void)valid_h.authorize(kx::ObjectRef{"", "k"}, kx::HttpMethod::GET, 10s),
               kx::CredentialError);
  EXPECT_THROW((void)valid_h.authorize(kx::ObjectRef{"b", ""}, kx::HttpMethod::GET, 10s),
               kx::CredentialError);

  // LIST validation on BOTH SigV4PresignedAuthorizer and SigV4HeaderAuthorizer:
  // empty bucket, X-Amz-* smuggling, whitespace/CTL, `#`, `?`, and non-ASCII bytes.
  EXPECT_THROW((void)valid_p.authorize_list("", "list-type=2", 10s), kx::CredentialError);
  EXPECT_THROW((void)valid_h.authorize_list("", "list-type=2", 10s), kx::CredentialError);
  for (std::string_view const bad_query : {"X-Amz-Signature=spoof&list-type=2",
                                           "list-type=2&x-amz-credential=spoof",
                                           "list-type=2&prefix=a b",
                                           "list-type=2&prefix=a\r\nb",
                                           "list-type=2&prefix=a\x7f",
                                           "list-type=2&prefix=a#frag",
                                           "list-type=2&prefix=a?extra=1",
                                           "list-type=2&prefix=\x80",
                                           "list-type=2&prefix=\xFF"}) {
    EXPECT_THROW((void)valid_p.authorize_list("b", bad_query, 10s), kx::CredentialError)
      << bad_query;
    EXPECT_THROW((void)valid_h.authorize_list("b", bad_query, 10s), kx::CredentialError)
      << bad_query;
  }
}

TEST(HttpSigV4Test, presigned_and_header_authorizers_are_thread_safe)
{
  constexpr int k_threads = 8;
  constexpr int k_iters   = 25;

  kx::SigV4PresignedAuthorizer presigned{
    sample_s3_creds("tok"), "us-east-1", "https://s3.us-east-1.amazonaws.com"};
  kx::SigV4HeaderAuthorizer header{
    sample_s3_creds("tok"), "us-east-1", "https://s3.us-east-1.amazonaws.com"};

  std::atomic<int> malformed{0};
  std::vector<std::thread> threads;
  threads.reserve(static_cast<std::size_t>(k_threads));

  for (int t = 0; t < k_threads; ++t) {
    threads.emplace_back([&, t] {
      for (int i = 0; i < k_iters; ++i) {
        kx::ObjectRef const obj{"bucket",
                                "key-" + std::to_string(t) + "-" + std::to_string(i) + ".parquet"};
        auto const p_req = presigned.authorize(obj, kx::HttpMethod::GET, 300s);
        if (p_req.url.find("https://s3.us-east-1.amazonaws.com/bucket/key-") != 0U ||
            query_value(p_req.url, "X-Amz-SignedHeaders") != "host" ||
            !is_lower_hex_64(query_value(p_req.url, "X-Amz-Signature"))) {
          malformed.fetch_add(1, std::memory_order_relaxed);
        }

        auto const h_req  = header.authorize(obj, kx::HttpMethod::GET, 300s);
        auto const h_auth = find_header(h_req.headers, "authorization");
        if (h_req.url != "https://s3.us-east-1.amazonaws.com/bucket/" + obj.key ||
            !h_auth.has_value() || h_auth->find("AWS4-HMAC-SHA256 ") != 0U ||
            find_header(h_req.headers, "x-amz-security-token") != "tok") {
          malformed.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  for (auto& th : threads) {
    th.join();
  }
  EXPECT_EQ(malformed.load(std::memory_order_relaxed), 0);
}

// =================================================================================================
// S3 ListObjectsV2 XML parser & paginated lister

TEST(HttpListObjectsV2Test, xml_parser_valid_entities_and_fail_closed_rejections)
{
  std::string const xml =
    "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
    "<ListBucketResult xmlns=\"http://s3.amazonaws.com/doc/2006-03-01/\">"
    "<Key>stray-outside-contents</Key>"
    "<KeyCount>2</KeyCount>"
    "<IsTruncated> true </IsTruncated>"
    "<NextContinuationToken>tok&amp;1&lt;2</NextContinuationToken>"
    "<CommonPrefixes><Prefix>ignored/</Prefix></CommonPrefixes>"
    "<Contents><Key>a&amp;b&lt;c&gt;d&quot;e&apos;f&amp;lt;</Key><Size>123</Size>"
    "<ETag>&quot;etag1&quot;</ETag></Contents>"
    "<Contents><Key>plain.parquet</Key><Owner><ID>id</ID></Owner><Size>0</Size></Contents>"
    "</ListBucketResult>\n";

  auto const page = s3::parse_list_objects_v2(xml);
  EXPECT_TRUE(page.is_truncated);
  EXPECT_EQ(page.next_continuation_token, "tok&1<2");
  EXPECT_EQ(page.key_count, 2U);
  ASSERT_EQ(page.entries.size(), 2U);
  EXPECT_EQ(page.entries[0].key, "a&b<c>d\"e'f&lt;");
  EXPECT_EQ(page.entries[0].size, 123U);
  EXPECT_EQ(page.entries[0].etag, "\"etag1\"");
  EXPECT_EQ(page.entries[1].key, "plain.parquet");
  EXPECT_EQ(page.entries[1].size, 0U);
  EXPECT_EQ(page.entries[1].etag, "");

  // Empty valid page.
  auto const empty_page = s3::parse_list_objects_v2(
    "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>");
  EXPECT_TRUE(empty_page.entries.empty());
  EXPECT_FALSE(empty_page.is_truncated);
  EXPECT_EQ(empty_page.key_count, 0U);

  // When <KeyCount> is omitted, key_count defaults to entries.size(); UINT64_MAX size parses.
  auto const max_page = s3::parse_list_objects_v2(
    "<ListBucketResult><IsTruncated>false</IsTruncated>"
    "<Contents><Key>k</Key><Size>18446744073709551615</Size></Contents></ListBucketResult>");
  EXPECT_FALSE(max_page.is_truncated);
  EXPECT_EQ(max_page.key_count, 1U);
  ASSERT_EQ(max_page.entries.size(), 1U);
  EXPECT_EQ(max_page.entries[0].size, std::numeric_limits<std::uint64_t>::max());

  // XML 1.0 numeric character references (decimal and hex, as emitted by MinIO / Go encoding/xml
  // for quotes, apostrophes, tabs/newlines, and UTF-8 scalar values) must unescape cleanly while
  // invalid, surrogate, NUL, or overflowing references stay literal.
  auto const numref_page = s3::parse_list_objects_v2(
    "<ListBucketResult><IsTruncated>true</IsTruncated>"
    "<NextContinuationToken>t&#34;o&#x27;k&#X09;</NextContinuationToken>"
    "<Contents>"
    "<Key>dir/a&#39;b&#x22;c&#233;&#x2603;&#x1F600;&#xA;&#xD;</Key>"
    "<Size>42</Size>"
    "<ETag>&#34;d41d8cd98f00b204e9800998ecf8427e&#34;</ETag>"
    "</Contents>"
    "<Contents>"
    "<Key>bad/&#0;&#xD800;&#x110000;&#9999999999999;&#;&#x;&#34</Key>"
    "<Size>1</Size>"
    "<ETag>&#x22;hex-etag&#X22;</ETag>"
    "</Contents>"
    "</ListBucketResult>");
  EXPECT_TRUE(numref_page.is_truncated);
  EXPECT_EQ(numref_page.next_continuation_token, "t\"o'k\t");
  ASSERT_EQ(numref_page.entries.size(), 2U);
  EXPECT_EQ(numref_page.entries[0].key, "dir/a'b\"c\xC3\xA9\xE2\x98\x83\xF0\x9F\x98\x80\n\r");
  EXPECT_EQ(numref_page.entries[0].etag, "\"d41d8cd98f00b204e9800998ecf8427e\"");
  EXPECT_EQ(numref_page.entries[1].key, "bad/&#0;&#xD800;&#x110000;&#9999999999999;&#;&#x;&#34");
  EXPECT_EQ(numref_page.entries[1].etag, "\"hex-etag\"");

  std::vector<std::string> const malformed = {
    "",
    "<Error><Code>AccessDenied</Code></Error>",
    "<ListBucketResultBogus><IsTruncated>false</IsTruncated></ListBucketResultBogus>",
    "junk<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>trailing",
    "<ListBucketResult><IsTruncated>false</IsTruncated>",
    "<ListBucketResult",
    // Reversed closing/opening root tags and outside-root tags
    "</ListBucketResult><ListBucketResult><IsTruncated>false</IsTruncated>",
    "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>"
    "<Contents><Key>outside</Key><Size>1</Size></Contents>",
    "<ListBucketResult></ListBucketResult><IsTruncated>false</IsTruncated>",
    "<ListBucketResult><Contents><Key>a</Key><Size>1</Size></Contents>"
    "<IsTruncated>true</IsTruncated></ListBucketResult>"
    "<NextContinuationToken>outside</NextContinuationToken>",
    // Unclosed, nested, and stray <Contents> / </Contents>
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</Key><Size>1</Size></"
    "ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated>"
    "<Contents><Key>a</Key><Size>1</Size>"
    "<Contents><Key>b</Key><Size>2</Size></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated>"
    "</Contents><Contents><Key>a</Key><Size>1</Size></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated>"
    "<Contents><Key>a</Key><Size>1</Size></Contents></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated></Contents></ListBucketResult>",
    // Missing/empty/unclosed inner tags & Size overflow (UINT64_MAX + 1)
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Size>1</Size></Contents></"
    "ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a<Size>1</Size></Contents>"
    "</ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key></Key><Size>1</Size></"
    "Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</Key></Contents></"
    "ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</Key><Size>-1</Size></"
    "Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</Key>"
    "<Size>18446744073709551616</Size></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</"
    "Key><Size>99999999999999999999999</Size></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><IsTruncated>true</IsTruncated>"
    "</ListBucketResult>",
    "<ListBucketResult><!--<IsTruncated>false</IsTruncated>--></ListBucketResult>",
    "<ListBucketResult></><IsTruncated>false</IsTruncated></ListBucketResult>",
    "<ListBucketResult><Owner><IsTruncated>false</IsTruncated></Owner></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Owner><Key>a</Key></Owner>"
    "<Size>1</Size></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents/></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</Key><Key>b</Key>"
    "<Size>1</Size></Contents></ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a<Size>1</Size></Key>"
    "</Contents></ListBucketResult>",
    "<ListBucketResult><KeyCount>18446744073709551616</KeyCount><IsTruncated>false</IsTruncated>"
    "</ListBucketResult>",
    "<ListBucketResult><KeyCount>bad</KeyCount><IsTruncated>false</IsTruncated></ListBucketResult>",
    "<ListBucketResult></ListBucketResult>",
    "<ListBucketResult><IsTruncated>maybe</IsTruncated></ListBucketResult>",
    "<ListBucketResult><IsTruncated>TRUE</IsTruncated></ListBucketResult>",
    "<ListBucketResult><IsTruncated>1</IsTruncated></ListBucketResult>",
    "<ListBucketResult><IsTruncated>true</ListBucketResult>",
    "<ListBucketResult><IsTruncated>false</IsTruncated><Contents><Key>a</Key><Size>1</Size>"
    "<ETag>\"unclosed</Contents></ListBucketResult>",
    "<ListBucketResult><KeyCount>1<IsTruncated>false</IsTruncated></ListBucketResult>",
    "<ListBucketResult><IsTruncated>true</IsTruncated></ListBucketResult>",
    "<ListBucketResult><IsTruncated>true</IsTruncated><NextContinuationToken>   "
    "</NextContinuationToken></ListBucketResult>",
  };
  for (auto const& bad : malformed) {
    EXPECT_THROW((void)s3::parse_list_objects_v2(bad), std::runtime_error) << "XML: " << bad;
  }
}

TEST(HttpListObjectsV2Test, object_store_lister_pagination_clamping_and_safety_guards)
{
  // The lister never asks for a delimiter. Every counted key must have a Contents block.
  {
    s3::object_store_lister lister{[](std::string_view, std::string_view, std::string_view) {
      return make_list_xml({}, false, "", 1U);
    }};
    EXPECT_THROW(lister.list_objects_paged("b",
                                           "p",
                                           10,
                                           [](kx::ListObjectsV2Page const&) {
                                             ADD_FAILURE() << "incomplete page reached the sink";
                                             return true;
                                           }),
                 std::runtime_error);
  }

  // Multi-page pagination + canonical query order + page_size clamping (>1000 -> 1000).
  {
    std::vector<std::string> queries;
    std::size_t call = 0;
    s3::object_store_lister lister{
      [&](std::string_view bucket, std::string_view prefix, std::string_view query) -> std::string {
        EXPECT_EQ(bucket, "my-bucket");
        EXPECT_EQ(prefix, "a b/c");
        queries.emplace_back(query);
        if (call++ == 0) {
          return make_list_xml(
            {kx::ListEntry{"a b/c/0", 10, "\"e0\""}, kx::ListEntry{"a b/c/1", 20, ""}},
            true,
            "tok /+=");
        }
        return make_list_xml({kx::ListEntry{"a b/c/2", 30, "\"e2\""}}, false);
      },
      100,
      100};

    auto const items = lister.list_objects("my-bucket", "a b/c", /*page_size=*/5000);
    ASSERT_EQ(items.size(), 3U);
    EXPECT_EQ(items[0].key, "a b/c/0");
    EXPECT_EQ(items[2].size, 30U);
    ASSERT_EQ(queries.size(), 2U);
    EXPECT_EQ(queries[0], "list-type=2&max-keys=1000&prefix=a%20b%2Fc");
    EXPECT_EQ(queries[1],
              "continuation-token=tok%20%2F%2B%3D&list-type=2&max-keys=1000&prefix=a%20b%2Fc");
  }

  // Unclamped page_size in [1, 1000] (e.g. 50) + empty final page after a truncated page.
  {
    std::vector<std::string> queries;
    std::size_t call = 0;
    s3::object_store_lister lister{
      [&](std::string_view, std::string_view, std::string_view query) -> std::string {
        queries.emplace_back(query);
        if (call++ == 0) { return make_list_xml({kx::ListEntry{"p/0", 1, ""}}, true, "t-last"); }
        return make_list_xml({}, false);
      }};
    auto const items = lister.list_objects("b", "p/", /*page_size=*/50);
    ASSERT_EQ(items.size(), 1U);
    EXPECT_EQ(items[0].key, "p/0");
    ASSERT_EQ(queries.size(), 2U);
    EXPECT_NE(queries[0].find("max-keys=50"), std::string::npos);
    EXPECT_NE(queries[1].find("max-keys=50"), std::string::npos);
  }

  // page_size == 0 normalizes to 1000; early sink stop halts pagination immediately.
  {
    std::size_t fetches = 0;
    s3::object_store_lister lister{
      [&](std::string_view, std::string_view, std::string_view query) -> std::string {
        ++fetches;
        EXPECT_NE(query.find("max-keys=1000"), std::string_view::npos);
        return make_list_xml({kx::ListEntry{"k0", 1, ""}}, true, "t1");
      }};
    lister.list_objects_paged("b", "p", 0, [](kx::ListObjectsV2Page const& p) {
      EXPECT_EQ(p.entries.size(), 1U);
      return false;
    });
    EXPECT_EQ(fetches, 1U);
  }

  // Truncated page with zero entries fails closed.
  {
    s3::object_store_lister lister{[](std::string_view, std::string_view, std::string_view) {
      return make_list_xml({}, true, "t1");
    }};
    EXPECT_THROW((void)lister.list_objects("b", "p"), std::runtime_error);
  }

  // Immediate duplicate continuation token fails closed.
  {
    std::size_t page_idx = 0;
    s3::object_store_lister lister{[&](std::string_view, std::string_view, std::string_view) {
      ++page_idx;
      return make_list_xml({kx::ListEntry{"k", 1, ""}}, true, "same-token");
    }};
    EXPECT_THROW((void)lister.list_objects("b", "p"), std::runtime_error);
    EXPECT_EQ(page_idx, 2U);
  }

  // Cyclic continuation token (t1 -> t2 -> t1) fails closed immediately.
  {
    std::size_t page_idx = 0;
    s3::object_store_lister lister{[&](std::string_view, std::string_view, std::string_view) {
      ++page_idx;
      return make_list_xml({kx::ListEntry{"k", 1, ""}}, true, (page_idx % 2U == 1U) ? "t1" : "t2");
    }};
    EXPECT_THROW((void)lister.list_objects("b", "p"), std::runtime_error);
    EXPECT_EQ(page_idx, 3U);
  }

  // Exact boundary (count == cap) succeeds for both max_scanned and max_matches; multi-page
  // cumulative overflow fails closed on page 2 without calling sink on the overflowing page;
  // per-call overrides and custom error_prefix are honored.
  {
    auto const make_two_page_fetcher = []() {
      std::size_t page_idx = 0;
      return [page_idx](std::string_view, std::string_view, std::string_view) mutable {
        if (page_idx++ == 0) {
          return make_list_xml(
            {kx::ListEntry{"k1", 1, ""}, kx::ListEntry{"k2", 2, ""}}, true, "t1");
        }
        return make_list_xml({kx::ListEntry{"k3", 3, ""}, kx::ListEntry{"k4", 4, ""}}, false);
      };
    };

    // Exact boundary: 4 entries across 2 pages with max_scanned=4, max_matches=4 succeeds.
    s3::object_store_lister exact_lister{make_two_page_fetcher(), 4, 4, "custom_prefix"};
    auto const exact_items = exact_lister.list_objects("b", "p");
    EXPECT_EQ(exact_items.size(), 4U);

    // Multi-page cumulative max_scanned (3 < 2+2) fails on page 2 and does NOT invoke sink for
    // page 2; error message includes custom error_prefix.
    s3::object_store_lister scan_cap_lister{make_two_page_fetcher(), 3, 100, "custom_scan_prefix"};
    std::size_t sink_calls = 0;
    try {
      scan_cap_lister.list_objects_paged("b", "p", 10, [&](kx::ListObjectsV2Page const&) {
        ++sink_calls;
        return true;
      });
      FAIL() << "expected std::runtime_error on cumulative max_scanned overflow";
    } catch (std::runtime_error const& e) {
      EXPECT_NE(std::string_view{e.what()}.find("custom_scan_prefix"), std::string_view::npos);
    }
    EXPECT_EQ(sink_calls, 1U);

    // Multi-page cumulative max_matches (3 < 2+2) fails on page 2 with custom error_prefix.
    s3::object_store_lister match_cap_lister{
      make_two_page_fetcher(), 100, 3, "custom_match_prefix"};
    try {
      (void)match_cap_lister.list_objects("b", "p");
      FAIL() << "expected std::runtime_error on cumulative max_matches overflow";
    } catch (std::runtime_error const& e) {
      EXPECT_NE(std::string_view{e.what()}.find("custom_match_prefix"), std::string_view::npos);
    }

    // Per-call overrides: default caps are high (100), per-call max_keys=3 and max_scanned=3 trip.
    s3::object_store_lister override_lister{make_two_page_fetcher(), 100, 100, "override_prefix"};
    EXPECT_THROW((void)override_lister.list_objects("b", "p", 10, /*max_keys=*/3U, std::nullopt),
                 std::runtime_error);
    s3::object_store_lister override_lister2{make_two_page_fetcher(), 100, 100, "override_prefix"};
    EXPECT_THROW(
      (void)override_lister2.list_objects("b", "p", 10, std::nullopt, /*max_scanned=*/3U),
      std::runtime_error);
    s3::object_store_lister override_lister3{make_two_page_fetcher(), 100, 100, "override_prefix"};
    EXPECT_NO_THROW((void)override_lister3.list_objects("b",
                                                        "p",
                                                        10,
                                                        /*max_keys=*/4U,
                                                        /*max_scanned=*/4U));
  }

  // All 7 std::invalid_argument guards.
  {
    auto const dummy_fetch = [](std::string_view, std::string_view, std::string_view) {
      return make_list_xml({}, false);
    };
    auto const dummy_sink = [](kx::ListObjectsV2Page const&) { return true; };

    EXPECT_THROW((s3::object_store_lister{s3::object_store_lister::page_fetcher{}}),
                 std::invalid_argument);
    EXPECT_THROW((s3::object_store_lister{dummy_fetch, /*max_scanned=*/0U, 10U}),
                 std::invalid_argument);
    EXPECT_THROW((s3::object_store_lister{dummy_fetch, 10U, /*max_matches=*/0U}),
                 std::invalid_argument);

    s3::object_store_lister valid_lister{dummy_fetch, 10U, 10U, "guard_prefix"};
    try {
      valid_lister.list_objects_paged("", "p", 10U, dummy_sink);
      FAIL() << "expected std::invalid_argument for empty bucket";
    } catch (std::invalid_argument const& e) {
      EXPECT_NE(std::string_view{e.what()}.find("guard_prefix"), std::string_view::npos);
    }
    EXPECT_THROW(valid_lister.list_objects_paged(
                   "b", "p", 10U, std::function<bool(kx::ListObjectsV2Page const&)>{}),
                 std::invalid_argument);
    EXPECT_THROW(valid_lister.list_objects_paged("b", "p", 10U, dummy_sink, /*max_scanned=*/0U),
                 std::invalid_argument);
    EXPECT_THROW((void)valid_lister.list_objects("b", "p", 10U, /*max_keys=*/0U, std::nullopt),
                 std::invalid_argument);
  }
}

}  // namespace
