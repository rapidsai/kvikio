/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cstdint>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "http_test_support.hpp"

using namespace kvikio::experimental::detail::http;

namespace {
std::string_view as_view(std::span<char const> s) { return {s.data(), s.size()}; }
}  // namespace

TEST(HttpRequestHeadTest, S3Get)
{
  std::array<char, 2048> storage{};
  request_head h{storage};
  h.start(method::get, "/data/ghcnd_all.tar.gz")
    .host("noaa-ghcn-pds.s3.amazonaws.com")
    .range(0, 1048575)
    .field("If-Match", "\"6b1f5c2b7f1a9e0d3c4b5a6978879a5c\"")
    .field("x-amz-date", "20261012T172103Z")
    .field("x-amz-content-sha256", "UNSIGNED-PAYLOAD")
    .field("Authorization",
           "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261012/us-east-1/s3/aws4_request, "
           "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=abc123")
    .field("Connection", "keep-alive")
    .field("Accept-Encoding", "identity")
    .field("User-Agent", "kvikio/0.1");
  auto const out = h.finish();
  ASSERT_FALSE(h.overflow());
  EXPECT_EQ(as_view(out),
            "GET /data/ghcnd_all.tar.gz HTTP/1.1\r\n"
            "Host: noaa-ghcn-pds.s3.amazonaws.com\r\n"
            "Range: bytes=0-1048575\r\n"
            "If-Match: \"6b1f5c2b7f1a9e0d3c4b5a6978879a5c\"\r\n"
            "x-amz-date: 20261012T172103Z\r\n"
            "x-amz-content-sha256: UNSIGNED-PAYLOAD\r\n"
            "Authorization: AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20261012/us-east-1/s3/"
            "aws4_request, SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, "
            "Signature=abc123\r\n"
            "Connection: keep-alive\r\n"
            "Accept-Encoding: identity\r\n"
            "User-Agent: kvikio/0.1\r\n"
            "\r\n");
  EXPECT_EQ(out.data(), storage.data());  // one contiguous buffer in caller storage
  EXPECT_EQ(h.verb(), method::get);
  EXPECT_EQ(h.target(), "/data/ghcnd_all.tar.gz");
  auto const f = h.fields();
  ASSERT_EQ(f.size(), 9U);
  EXPECT_EQ(f[0].name, "Host");
  EXPECT_EQ(f[0].value, "noaa-ghcn-pds.s3.amazonaws.com");
  EXPECT_EQ(f[1].name, "Range");
  EXPECT_EQ(f[1].value, "bytes=0-1048575");
  EXPECT_EQ(f[8].name, "User-Agent");
  // field spans point into the head itself (signer input without re-parsing)
  EXPECT_GE(f[3].value.data(), storage.data());
  EXPECT_LT(f[3].value.data(), storage.data() + out.size());
  // finish() is idempotent
  EXPECT_EQ(h.finish().size(), out.size());
}

TEST(HttpRequestHeadTest, MethodsAndPut)
{
  std::array<char, 512> storage{};
  request_head h{storage};
  h.start(method::put, "/bucket/key?partNumber=2&uploadId=xyz")
    .host("s3.us-west-2.amazonaws.com:443")
    .content_length(16777216)
    .expect_100_continue();
  EXPECT_EQ(as_view(h.finish()),
            "PUT /bucket/key?partNumber=2&uploadId=xyz HTTP/1.1\r\n"
            "Host: s3.us-west-2.amazonaws.com:443\r\n"
            "Content-Length: 16777216\r\n"
            "Expect: 100-continue\r\n"
            "\r\n");
  for (auto [m, name] : {std::pair{method::head, "HEAD /k HTTP/1.1\r\n"},
                         std::pair{method::post, "POST /k HTTP/1.1\r\n"},
                         std::pair{method::delete_, "DELETE /k HTTP/1.1\r\n"},
                         std::pair{method::get, "GET /k HTTP/1.1\r\n"}}) {
    h.reset(storage);
    h.start(m, "/k");
    EXPECT_EQ(as_view(h.finish()), std::string{name} + "\r\n");
  }
  h.reset(storage);
  h.start(method::get, "/k").range(18446744073709551614ULL, 18446744073709551615ULL);
  EXPECT_EQ(h.fields()[0].value, "bytes=18446744073709551614-18446744073709551615");
  h.reset(storage);
  h.start(method::put, "/k").content_length(0);
  EXPECT_EQ(h.fields()[0].value, "0");
}

TEST(HttpRequestHeadTest, RejectsInjectionAndMisuse)
{
  std::array<char, 1024> storage{};
  auto fresh = [&storage] {
    request_head h{storage};
    h.start(method::get, "/k");
    return h;
  };
  auto h = fresh();
  h.field("x-a", "ok\r\nInjected: yes");
  EXPECT_TRUE(h.overflow());
  EXPECT_TRUE(h.finish().empty());
  h.field("x-b", "fine");  // sticky: still failed, nothing appended
  EXPECT_TRUE(h.overflow());
  EXPECT_TRUE(h.fields().empty());

  EXPECT_TRUE(fresh().field("x-a", "lf\nonly").overflow());
  EXPECT_TRUE(fresh().field("x-a", std::string_view{"nul\0", 4}).overflow());
  EXPECT_TRUE(fresh().field("bad name", "v").overflow());
  EXPECT_TRUE(fresh().field("bad:name", "v").overflow());
  EXPECT_TRUE(fresh().field("", "v").overflow());
  EXPECT_TRUE(fresh().host("evil.com\r\nX: y").overflow());
  EXPECT_TRUE(fresh().host("a b").overflow());
  EXPECT_TRUE(fresh().host("evil\x7f.com").overflow());
  EXPECT_TRUE(fresh().host("evil\x80.com").overflow());
  EXPECT_TRUE(fresh().host("evil\xff.com").overflow());
  EXPECT_FALSE(fresh().host("!host~").overflow());  // VCHAR boundaries 0x21 and 0x7e
  EXPECT_TRUE(fresh().range(10, 9).overflow());
  EXPECT_FALSE(fresh().field("x-tab", "a\tb").overflow());  // HTAB is allowed

  request_head t{storage};
  EXPECT_TRUE(t.start(method::get, "/a b").overflow());
  t.reset(storage);
  EXPECT_TRUE(t.start(method::get, "/a\r\nHost: x").overflow());
  t.reset(storage);
  EXPECT_TRUE(t.start(method::get,
                      "/a\x7f"
                      "b")
                .overflow());
  t.reset(storage);
  EXPECT_TRUE(t.start(method::get,
                      "/a\x80"
                      "b")
                .overflow());
  t.reset(storage);
  EXPECT_TRUE(t.start(method::get,
                      "/a\xff"
                      "b")
                .overflow());
  t.reset(storage);
  EXPECT_FALSE(t.start(method::get, "/!~").overflow());  // VCHAR boundaries 0x21 and 0x7e
  t.reset(storage);
  EXPECT_TRUE(t.start(method::get, "").overflow());

  request_head n{storage};
  EXPECT_TRUE(n.field("x", "y").overflow());  // before start()
  EXPECT_TRUE(n.finish().empty());

  auto d = fresh();
  (void)d.finish();
  EXPECT_TRUE(d.field("x", "y").overflow());  // after finish()

  auto e = fresh();
  EXPECT_TRUE(e.start(method::get, "/again").overflow());  // start() twice
}

TEST(HttpRequestHeadTest, CapacityLimits)
{
  std::array<char, 40> small{};
  request_head h{small};
  h.start(method::get, "/key").host("bucket.s3.amazonaws.com");
  EXPECT_TRUE(h.overflow());
  EXPECT_TRUE(h.finish().empty());

  // Exactly full: 17-byte request line + 18-byte Host line + final CRLF = 37 bytes.
  std::array<char, 37> exact{};
  request_head x{exact};
  x.start(method::get, "/k").field("Host", "abcdefghij");
  ASSERT_FALSE(x.overflow());
  EXPECT_EQ(x.finish().size(), 37U);
  std::array<char, 36> one_short{};
  request_head y{one_short};
  y.start(method::get, "/k").field("Host", "abcdefghij");
  EXPECT_TRUE(y.finish().empty());

  std::array<char, 4096> big{};
  request_head f{big};
  f.start(method::get, "/k");
  for (std::size_t i = 0; i < request_head::max_fields; ++i) {
    f.field("x", "y");
  }
  EXPECT_FALSE(f.overflow());
  f.field("x", "y");
  EXPECT_TRUE(f.overflow());
}
