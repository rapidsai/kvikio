/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// S3 fixtures end to end: head parse (every split point), body framing, XML <Code> scan,
// errc vocabulary (including dns_table_full), non-truncating long ETag handling, and
// RFC 9110 §5.3 duplicate Content-Range validation.

#include <sys/uio.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/errc.hpp"
#include "http_s3_fixtures.hpp"
#include "http_test_support.hpp"

using namespace kvikio::experimental::detail::http;
using namespace http_test;

namespace {

constexpr std::uint64_t object_size = 11441354;  // probed object

std::string field_value(head_result const& h, std::string_view name)
{
  for (auto const& [n, v] : h.fields) {
    if (n == name) return v;
  }
  return {};
}

/// Decode the fixture with the codec alone, then scan the error body for <Code>.
message_result parse_error_response(std::string_view msg)
{
  message_result r = grind(msg);
  EXPECT_EQ(r.head.status, parse_status::ok);
  EXPECT_TRUE(r.body_complete);
  EXPECT_LE(r.body.size(), max_error_body);
  EXPECT_TRUE(extract_error_code(r.body, r.head.meta));
  return r;
}

}  // namespace

TEST(HttpS3ResponsesTest, PartialContent206)
{
  std::string msg{s3_fixtures::head_206};
  msg += std::string(300, 'B');  // body bytes that arrived with the head
  auto const r = grind(msg);
  ASSERT_EQ(r.head.status, parse_status::ok);
  auto const& m = r.head.meta;
  EXPECT_EQ(m.status, 206U);
  EXPECT_EQ(m.version, 11U);
  EXPECT_TRUE(m.keep_alive);  // no Connection header on HTTP/1.1
  EXPECT_EQ(m.body, framing::length);
  EXPECT_EQ(m.content_length, 1048576U);
  ASSERT_TRUE(m.range.has_value());
  EXPECT_EQ(m.range->first, 0U);
  EXPECT_EQ(m.range->last, 1048575U);
  EXPECT_EQ(m.range->complete, object_size);
  EXPECT_FALSE(m.range->unsatisfied);
  EXPECT_EQ(m.etag.view(), "\"6b1f5c2b7f1a9e0d3c4b5a6978879a5c\"");
  EXPECT_TRUE(m.etag_present);
  EXPECT_EQ(m.etag_match, etag_match_state::unchecked);
  EXPECT_EQ(m.request_id.view(), "5RZ8XK1S2V6QH9TB");
  EXPECT_EQ(m.amz_id_2.view(),
            "Xr9GhZqE0QnQ1wF2c5Vx3mI1yP7uN0bK4sJ8tL6dA2hR5eC9oW3vB1gT7kM0zY4pS6nD8fH2jU5qE=");
  EXPECT_EQ(m.date.view(), "Mon, 12 Oct 2026 17:21:03 GMT");
  EXPECT_FALSE(m.truncated_fields);
  EXPECT_EQ(r.head.body_offset, s3_fixtures::head_206.size());
  EXPECT_EQ(r.head.body_remaining, 1048576U);
  // Unknown fields (and Last-Modified / Content-Type) reach the callback, in order.
  ASSERT_EQ(r.head.fields.size(), 7U);
  EXPECT_EQ(r.head.fields[0].first, "Last-Modified");
  EXPECT_EQ(field_value(r.head, "x-amz-server-side-encryption"), "AES256");
  EXPECT_EQ(field_value(r.head, "Content-Type"), "binary/octet-stream");
  EXPECT_EQ(field_value(r.head, "Server"), "AmazonS3");
  // Content-Length agrees with the Content-Range span.
  EXPECT_EQ(m.content_length, m.range->last - m.range->first + 1);
}

TEST(HttpS3ResponsesTest, Body206IntoDestination)
{
  // Header RECV, parse, leftover memcpy, then direct receives + consume_direct.
  std::string recv{s3_fixtures::head_206};
  std::string const leftover(1000, 'L');
  recv += leftover;
  std::string dst_a(600000, '\0');
  std::string dst_b(448576, '\0');
  iovec dst[2] = {{dst_a.data(), dst_a.size()}, {dst_b.data(), dst_b.size()}};
  iovec_sink sink{dst};

  response_parser p;
  response_meta meta;
  std::error_code ec;
  std::size_t consumed = 0;
  ASSERT_EQ(p.parse_header(recv, consumed, meta, ec), parse_status::ok);
  ASSERT_FALSE(sink.init(meta.content_length));
  sink.copy_in(std::span<char const>{recv}.subspan(consumed));
  p.consume_direct(recv.size() - consumed);
  EXPECT_EQ(p.body_remaining(), 1048576U - 1000U);
  while (p.body_remaining() != 0) {
    iovec scratch[4];
    auto const w = sink.window(scratch, 256 * 1024);
    ASSERT_FALSE(w.empty());
    std::size_t got = 0;
    for (auto const& v : w) {  // the "kernel" fills the window
      std::memset(v.iov_base, 'D', v.iov_len);
      got += v.iov_len;
    }
    sink.commit(got);
    p.consume_direct(got);
  }
  EXPECT_TRUE(p.done());
  EXPECT_EQ(sink.remaining(), 0U);
  EXPECT_EQ(dst_a.substr(0, 1000), leftover);
  EXPECT_EQ(dst_a[1000], 'D');
  EXPECT_EQ(dst_b.back(), 'D');
}

TEST(HttpS3ResponsesTest, FullObject200AndHead)
{
  auto r = grind(s3_fixtures::head_200);
  ASSERT_EQ(r.head.status, parse_status::ok);
  EXPECT_EQ(r.head.meta.status, 200U);
  EXPECT_EQ(r.head.meta.content_length, object_size);
  EXPECT_EQ(r.head.meta.body, framing::length);
  EXPECT_FALSE(r.head.meta.range.has_value());
  EXPECT_EQ(r.head.meta.etag.view(), "\"6b1f5c2b7f1a9e0d3c4b5a6978879a5c\"");

  // Same head as the answer to HEAD: no body, size from Content-Length.
  parse_options o;
  o.head_request = true;
  r              = grind(s3_fixtures::head_200, o);
  EXPECT_EQ(r.head.meta.body, framing::none);
  EXPECT_EQ(r.head.meta.content_length, object_size);
  EXPECT_TRUE(r.head.done);
  EXPECT_EQ(r.head.body_remaining, 0U);
}

TEST(HttpS3ResponsesTest, AccessDenied403ChunkedXml)
{
  auto const r = parse_error_response(s3_fixtures::resp_403);
  EXPECT_EQ(r.head.meta.status, 403U);
  EXPECT_EQ(r.head.meta.body, framing::chunked);
  EXPECT_EQ(r.head.meta.request_id.view(), "0B4RH6A1QX7C2M8D");
  EXPECT_EQ(r.head.meta.amz_error_code.view(), "AccessDenied");
  EXPECT_TRUE(
    r.head.meta.keep_alive);  // wire metadata only, the transport closes on a chunked error
}

TEST(HttpS3ResponsesTest, RequestTimeTooSkewed403)
{
  auto const r = parse_error_response(s3_fixtures::resp_403_skewed);
  EXPECT_EQ(r.head.meta.amz_error_code.view(), "RequestTimeTooSkewed");
  EXPECT_EQ(r.head.meta.date.view(), "Mon, 12 Oct 2026 17:21:05 GMT");  // clock offset source
}

TEST(HttpS3ResponsesTest, Slowdown503RetryAfter)
{
  auto const r = parse_error_response(s3_fixtures::resp_503_slowdown);
  EXPECT_EQ(r.head.meta.status, 503U);
  EXPECT_EQ(r.head.meta.retry_after_ms, 2000U);
  EXPECT_TRUE(r.head.meta.retry_after_present);
  EXPECT_EQ(r.head.meta.amz_error_code.view(), "SlowDown");
}

TEST(HttpS3ResponsesTest, PreconditionFailed412)
{
  auto const r = parse_error_response(s3_fixtures::resp_412);
  EXPECT_EQ(r.head.meta.status, 412U);
  EXPECT_EQ(r.head.meta.amz_error_code.view(), "PreconditionFailed");
}

TEST(HttpS3ResponsesTest, RangeNotSatisfiable416)
{
  auto const r = parse_error_response(s3_fixtures::resp_416);
  ASSERT_TRUE(r.head.meta.range.has_value());
  EXPECT_TRUE(r.head.meta.range->unsatisfied);
  EXPECT_EQ(r.head.meta.range->complete, object_size);
  EXPECT_EQ(r.head.meta.status, 416U);
  EXPECT_EQ(r.head.meta.amz_error_code.view(), "InvalidRange");
}

TEST(HttpS3ResponsesTest, NoSuchKey404)
{
  auto const r = parse_error_response(s3_fixtures::resp_404);
  EXPECT_EQ(r.head.meta.amz_error_code.view(), "NoSuchKey");
  EXPECT_EQ(r.head.meta.status, 404U);
  EXPECT_EQ(r.head.meta.body, framing::chunked);
  EXPECT_TRUE(r.head.meta.keep_alive);
}

TEST(HttpS3ResponsesTest, InterimResponsesSkipped)
{
  std::string msg = "HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n";
  msg += s3_fixtures::head_206;
  auto const r = grind(msg);
  ASSERT_EQ(r.head.status, parse_status::ok);
  EXPECT_EQ(r.head.interim, 2U);
  EXPECT_EQ(r.head.meta.status, 206U);
  EXPECT_EQ(r.head.body_offset, msg.size());
  EXPECT_EQ(r.head.fields.front(), (std::pair<std::string, std::string>{"Link", "</a>"}));

  response_parser parser;
  response_meta meta;
  std::error_code ec;
  std::size_t consumed = 0;
  auto feed            = [&](std::string_view head) {
    EXPECT_EQ(parser.parse_header(head, consumed, meta, ec), parse_status::need_more);
    EXPECT_EQ(consumed, head.size());
  };
  feed("HTTP/1.1 103 Early Hints\r\n\r\n");
  EXPECT_FALSE(parser.continue_received());
  feed("HTTP/1.1 100 Continue\r\n");
  EXPECT_FALSE(parser.continue_received());
  feed("\r\n");
  EXPECT_TRUE(parser.continue_received());
  parser.reset();
  EXPECT_FALSE(parser.continue_received());

  // The interim heads count against the exchange's header limit.
  parse_options o;
  o.header_limit = static_cast<std::uint32_t>(msg.size() - 1);
  failgrind(msg, parse_error::header_limit, o);
  o.header_limit = static_cast<std::uint32_t>(msg.size());
  EXPECT_EQ(grind(msg, o).head.status, parse_status::ok);
}

TEST(HttpS3ResponsesTest, ConnectionCloseAndNonEtagTruncation)
{
  std::string msg{s3_fixtures::head_206};
  msg.insert(msg.size() - 2, "Connection: close\r\n");
  auto const r = grind(msg);
  ASSERT_EQ(r.head.status, parse_status::ok);
  EXPECT_EQ(r.head.meta.status, 206U);
  EXPECT_FALSE(r.head.meta.keep_alive);  // the connection is retired after this exchange

  // Non-ETag captured fields longer than their inline storage are truncated and flagged.
  std::string const long_req_id(64, 'r');
  auto const t = grind("HTTP/1.1 204 No Content\r\nx-amz-request-id: " + long_req_id + "\r\n\r\n");
  ASSERT_EQ(t.head.status, parse_status::ok);
  EXPECT_TRUE(t.head.meta.request_id.truncated);
  EXPECT_TRUE(t.head.meta.truncated_fields);
  EXPECT_EQ(t.head.meta.request_id.view(), std::string_view{long_req_id}.substr(0, 40));
}

TEST(HttpS3ResponsesTest, RetryAfterForms)
{
  auto ms = [](std::string const& fields) {
    return grind("HTTP/1.1 503 Slow Down\r\n" + fields + "Content-Length: 0\r\n\r\n")
      .head.meta.retry_after_ms;
  };
  EXPECT_EQ(ms("Retry-After: 3\r\n"), 3000U);
  EXPECT_EQ(ms("Retry-After: 120\r\n"), 30000U);                        // capped at 30 s
  EXPECT_EQ(ms("Retry-After: Wed, 21 Oct 2026 07:28:00 GMT\r\n"), 0U);  // HTTP-date ignored
  EXPECT_EQ(ms("x-amz-retry-after: 750\r\n"), 750U);
  EXPECT_EQ(ms("Retry-After: 3\r\nx-amz-retry-after: 750\r\n"), 750U);  // ms form wins
  EXPECT_EQ(ms("x-amz-retry-after: 750\r\nRetry-After: 3\r\n"), 750U);
  EXPECT_EQ(ms("x-amz-retry-after: 99999999\r\n"), 30000U);
}

TEST(HttpS3ResponsesTest, ExtractErrorCode)
{
  response_meta m;
  EXPECT_TRUE(extract_error_code("<Error><Code> InternalError\n</Code></Error>", m));
  EXPECT_EQ(m.amz_error_code.view(), "InternalError");
  response_meta n;
  EXPECT_FALSE(extract_error_code("<Error><Message>x</Message></Error>", n));
  EXPECT_FALSE(extract_error_code("<Error><Code>Unterminated", n));
  EXPECT_FALSE(extract_error_code("<Code></Code>", n));
  EXPECT_TRUE(n.amz_error_code.empty());
  // Only the first 64 KiB are scanned.
  std::string big(max_error_body, ' ');
  big += "<Code>Late</Code>";
  EXPECT_FALSE(extract_error_code(big, n));
  EXPECT_TRUE(n.amz_error_code.empty());
}

// ------------------------------------------------------------------------------------------------
// errc vocabulary tests (including http_unsupported_framing and dns_table_full)

TEST(HttpErrcTest, DnsTableFullUnsupportedFramingAndRetriability)
{
  std::error_code const ec = make_error_code(errc::dns_table_full);
  EXPECT_TRUE(static_cast<bool>(ec));
  EXPECT_NE(ec.value(), 0);
  EXPECT_EQ(ec, errc::dns_table_full);
  EXPECT_NE(ec, errc::ok);
  EXPECT_NE(ec, errc::dns_failed);
  EXPECT_NE(ec, errc::http_unsupported_framing);
  EXPECT_EQ(&ec.category(), &http_category());
  EXPECT_EQ(&error_category(), &http_category());
  EXPECT_STREQ(ec.category().name(), "kvikio.http");
  EXPECT_EQ(ec.message(), "DNS host table full (fixed capacity exceeded)");
  EXPECT_FALSE(is_retriable(ec));

  // Appended after unhandled_exception so every earlier value stays stable; message names the
  // cause instead of reporting a malformed message.
  EXPECT_EQ(static_cast<int>(errc::http_unsupported_framing),
            static_cast<int>(errc::unhandled_exception) + 1);
  std::error_code const uf = make_error_code(errc::http_unsupported_framing);
  EXPECT_TRUE(static_cast<bool>(uf));
  EXPECT_EQ(&uf.category(), &http_category());
  EXPECT_EQ(&uf.category(), &error_category());
  EXPECT_NE(uf.message().find("chunked or close-delimited"), std::string::npos);
  EXPECT_NE(uf.message(), make_error_code(errc::http_bad_message).message());
  EXPECT_NE(uf, errc::http_bad_message);

  // Verify retriable transport codes.
  EXPECT_TRUE(is_retriable(make_error_code(errc::dns_failed)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::connect_failed)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::connect_timeout)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::tls_handshake_failed)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::tls_protocol_error)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::tls_bad_record_mac)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::stale_connection)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::http_length_mismatch)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::request_timeout)));
  EXPECT_TRUE(is_retriable(make_error_code(errc::io_error)));

  // Verify non-retriable codes.
  EXPECT_FALSE(is_retriable(make_error_code(errc::tls_verify_failed)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::ktls_unavailable)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::http_bad_message)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::http_header_too_large)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::http_unsupported_framing)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::content_range_mismatch)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::range_ignored)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::object_changed)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::operation_canceled)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::context_stopped)));
  EXPECT_FALSE(is_retriable(make_error_code(errc::unhandled_exception)));
  EXPECT_FALSE(is_retriable(std::error_code{}));

  // HTTP status category and retryability.
  EXPECT_STREQ(http_status_category().name(), "http_status");
  EXPECT_EQ(make_http_error(412).message(), "HTTP 412 Precondition Failed");
  EXPECT_TRUE(is_retriable(make_http_error(408)));
  EXPECT_TRUE(is_retriable(make_http_error(429)));
  EXPECT_TRUE(is_retriable(make_http_error(500)));
  EXPECT_TRUE(is_retriable(make_http_error(502)));
  EXPECT_TRUE(is_retriable(make_http_error(503)));
  EXPECT_TRUE(is_retriable(make_http_error(504)));
  EXPECT_FALSE(is_retriable(make_http_error(301)));
  EXPECT_FALSE(is_retriable(make_http_error(400)));
  EXPECT_FALSE(is_retriable(make_http_error(403)));
  EXPECT_FALSE(is_retriable(make_http_error(404)));
  EXPECT_FALSE(is_retriable(make_http_error(412)));
  EXPECT_FALSE(is_retriable(make_http_error(416)));

  // System / generic errno retryability.
  EXPECT_TRUE(is_retriable(std::error_code(ECONNRESET, std::system_category())));
  EXPECT_TRUE(is_retriable(std::error_code(ETIMEDOUT, std::generic_category())));
  EXPECT_FALSE(is_retriable(std::error_code(EINVAL, std::generic_category())));
  EXPECT_FALSE(is_retriable(std::error_code(ENOMEM, std::generic_category())));
  EXPECT_FALSE(is_retriable(std::error_code(ECANCELED, std::system_category())));
  EXPECT_FALSE(is_retriable(std::error_code(EOPNOTSUPP, std::generic_category())));

  // result<T> / result<void> sanity.
  result<int> ok_val{42};
  EXPECT_TRUE(ok_val.has_value());
  EXPECT_EQ(ok_val.value(), 42);
  result<int> err_val{errc::dns_table_full};
  EXPECT_FALSE(err_val.has_value());
  EXPECT_EQ(err_val.error(), errc::dns_table_full);
  EXPECT_EQ(err_val.value_or(7), 7);
  result<int> zero_ec{std::error_code{}};
  EXPECT_FALSE(zero_ec.has_value());
  EXPECT_EQ(zero_ec.error(), errc::invalid_argument);
  result<void> ok_void{};
  EXPECT_TRUE(ok_void.has_value());
  result<void> err_void{errc::dns_table_full};
  EXPECT_FALSE(err_void.has_value());
  EXPECT_EQ(err_void.error(), errc::dns_table_full);
}

TEST(HttpErrcTest, ResultNonDefaultConstructibleAndSelfMove)
{
  struct non_default_trivial {
    int value;
    explicit non_default_trivial(int v) noexcept : value(v) {}
  };
  static_assert(std::is_trivially_copyable_v<non_default_trivial>);
  static_assert(!std::is_default_constructible_v<non_default_trivial>);
  static_assert(!std::is_trivially_copy_constructible_v<result<non_default_trivial>>);
  static_assert(!std::is_trivially_move_constructible_v<result<non_default_trivial>>);
  static_assert(std::is_trivially_copyable_v<result<int>>);

  // Copy and move of error-state result<non_default_trivial> must not read indeterminate union
  // bytes.
  result<non_default_trivial> err_src{errc::dns_table_full};
  result<non_default_trivial> err_copy{err_src};
  EXPECT_FALSE(err_copy.has_value());
  EXPECT_EQ(err_copy.error(), errc::dns_table_full);
  result<non_default_trivial> err_moved{std::move(err_copy)};
  EXPECT_FALSE(err_moved.has_value());
  EXPECT_EQ(err_moved.error(), errc::dns_table_full);

  // Value/error copy and move assignment transitions.
  result<non_default_trivial> val{non_default_trivial{42}};
  ASSERT_TRUE(val.has_value());
  EXPECT_EQ(val.value().value, 42);
  err_moved = val;
  ASSERT_TRUE(err_moved.has_value());
  EXPECT_EQ(err_moved.value().value, 42);
  err_moved = err_src;
  EXPECT_FALSE(err_moved.has_value());
  EXPECT_EQ(err_moved.error(), errc::dns_table_full);
  err_moved = std::move(val);
  ASSERT_TRUE(err_moved.has_value());
  EXPECT_EQ(err_moved.value().value, 42);

  // Self-move assignment on both value and error states (pointer alias avoids -Wself-move).
  auto* self_val = &err_moved;
  *self_val      = std::move(err_moved);
  ASSERT_TRUE(err_moved.has_value());
  EXPECT_EQ(err_moved.value().value, 42);

  auto* self_err = &err_src;
  *self_err      = std::move(err_src);
  EXPECT_FALSE(err_src.has_value());
  EXPECT_EQ(err_src.error(), errc::dns_table_full);

  // Non-trivial T self-move assignment.
  result<std::string> str_val{std::string{"payload"}};
  auto* self_str = &str_val;
  *self_str      = std::move(str_val);
  ASSERT_TRUE(str_val.has_value());
  EXPECT_EQ(str_val.value(), "payload");
}

// ------------------------------------------------------------------------------------------------
// Non-truncating long ETag handling

TEST(HttpEtagTest, LongStrongEtagsNotTruncatedAcrossSplits)
{
  // 128-byte and 512-byte strong ETags (well over the old 80-byte inline limit) must be captured
  // completely without truncation across whole, every 1-cut split, and byte-by-byte feeds.
  for (std::size_t const total_len : {std::size_t{128}, std::size_t{512}}) {
    std::string const etag = "\"" + std::string(total_len - 2, 'e') + "\"";
    ASSERT_EQ(etag.size(), total_len);
    std::string const msg =
      "HTTP/1.1 206 Partial Content\r\n"
      "Content-Range: bytes 0-3/100\r\n"
      "Content-Length: 4\r\n"
      "ETag: " +
      etag + "\r\n\r\nabcd";

    auto const r = grind(msg);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_FALSE(r.head.meta.etag.truncated);
    EXPECT_FALSE(r.head.meta.truncated_fields);
    EXPECT_EQ(r.head.meta.etag.view(), etag);
    EXPECT_EQ(r.body, "abcd");

    // In-place expected_etag comparison matches and detects single-byte tail mismatch.
    parse_options match_opts;
    match_opts.expected_etag = etag;
    auto const matched       = grind(msg, match_opts);
    ASSERT_EQ(matched.head.status, parse_status::ok);
    EXPECT_EQ(matched.head.meta.etag_match, etag_match_state::matched);

    std::string wrong_etag            = etag;
    wrong_etag[wrong_etag.size() - 2] = 'f';
    parse_options mismatch_opts;
    mismatch_opts.expected_etag = wrong_etag;
    auto const mismatched       = grind(msg, mismatch_opts);
    ASSERT_EQ(mismatched.head.status, parse_status::ok);
    EXPECT_EQ(mismatched.head.meta.etag_match, etag_match_state::mismatched);
  }
}

TEST(HttpEtagTest, BeyondInlineCapacityExplicitErrorAndFullPaths)
{
  // A 1500-byte strong ETag (> inline_etag_capacity == 1024, well within 16 KiB header_limit).
  std::string const huge_etag = "\"" + std::string(1498, 'x') + "\"";
  ASSERT_GT(huge_etag.size(), response_meta::inline_etag_capacity);
  std::string const msg = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: " + huge_etag + "\r\n\r\n";

  // Without expected_etag or on_etag, silent truncation is forbidden: fail with header_limit.
  failgrind(msg, parse_error::header_limit);
  {
    auto const r = parse_message(msg, {});
    EXPECT_EQ(r.head.ec, errc::http_header_too_large);
  }

  // With expected_etag, zero-allocation in-place comparison succeeds without truncation across
  // representative split boundaries (start, mid-ETag, tail quote, CRLF, byte-by-byte subset).
  parse_options match_opts;
  match_opts.expected_etag = huge_etag;
  for (auto const& cuts : std::vector<std::vector<std::size_t>>{{},
                                                                {17},
                                                                {50},
                                                                {800},
                                                                {1500},
                                                                {msg.size() - 4},
                                                                {msg.size() - 2},
                                                                {20, 500, 1200, 1520}}) {
    auto const r = parse_message(msg, cuts, match_opts);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_EQ(r.head.meta.etag_match, etag_match_state::matched);
    // Inline storage stays empty + truncated so callers cannot consume a half-ETag.
    EXPECT_TRUE(r.head.meta.etag.empty());
    EXPECT_TRUE(r.head.meta.etag.truncated);
  }

  std::string wrong_huge            = huge_etag;
  wrong_huge[wrong_huge.size() - 2] = 'y';
  parse_options mismatch_opts;
  mismatch_opts.expected_etag = wrong_huge;
  {
    auto const r = parse_message(msg, {600, 1510}, mismatch_opts);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_EQ(r.head.meta.etag_match, etag_match_state::mismatched);
  }

  // With on_etag callback, the full untruncated ETag is delivered verbatim.
  for (auto const& cuts : std::vector<std::vector<std::size_t>>{
         {}, {30}, {700}, {1515}, {10, 400, 1100, msg.size() - 1}}) {
    auto const r = parse_message(msg, cuts, {}, /*capture_etag_cb=*/true);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_EQ(r.head.callback_etag, huge_etag);
  }

  // Missing ETag when expected_etag is set reports etag_match_state::missing.
  {
    parse_options o;
    o.expected_etag = "\"abc\"";
    auto const r    = grind("HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", o);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_FALSE(r.head.meta.etag_present);
    EXPECT_EQ(r.head.meta.etag_match, etag_match_state::missing);
  }

  // Conflicting duplicate ETag headers are rejected in both orders (RFC 9110 §8.8.3 / §5.3), while
  // identical duplicate ETag headers are accepted.
  {
    parse_options o;
    o.expected_etag = "\"expected\"";
    auto const r1   = grind(
      "HTTP/1.1 200 OK\r\nETag: \"wrong\"\r\nETag: \"expected\"\r\nContent-Length: 0\r\n\r\n", o);
    ASSERT_EQ(r1.head.status, parse_status::error);
    EXPECT_EQ(r1.head.detail, parse_error::bad_etag);
    EXPECT_EQ(r1.head.ec, make_error_code(errc::http_bad_message));
    EXPECT_FALSE(r1.head.meta.etag_present);

    auto const r2 = grind(
      "HTTP/1.1 200 OK\r\nETag: \"expected\"\r\nETag: \"wrong\"\r\nContent-Length: 0\r\n\r\n", o);
    ASSERT_EQ(r2.head.status, parse_status::error);
    EXPECT_EQ(r2.head.detail, parse_error::bad_etag);
    EXPECT_EQ(r2.head.ec, make_error_code(errc::http_bad_message));
    EXPECT_FALSE(r2.head.meta.etag_present);

    auto const r3 = grind(
      "HTTP/1.1 200 OK\r\nETag: \"expected\"\r\nETag: \"expected\"\r\nContent-Length: 0\r\n\r\n",
      o);
    ASSERT_EQ(r3.head.status, parse_status::ok);
    EXPECT_TRUE(r3.head.meta.etag_present);
    EXPECT_EQ(r3.head.meta.etag.view(), "\"expected\"");
    EXPECT_EQ(r3.head.meta.etag_match, etag_match_state::matched);

    // Without expected_etag (HEAD / footer probe), conflicting duplicates are also rejected.
    auto const r4 =
      grind("HTTP/1.1 200 OK\r\nETag: \"old\"\r\nETag: \"new\"\r\nContent-Length: 0\r\n\r\n");
    ASSERT_EQ(r4.head.status, parse_status::error);
    EXPECT_EQ(r4.head.detail, parse_error::bad_etag);
    EXPECT_EQ(r4.head.ec, make_error_code(errc::http_bad_message));

    auto const r5 =
      grind("HTTP/1.1 200 OK\r\nETag: \"same\"\r\nETag: \"same\"\r\nContent-Length: 0\r\n\r\n");
    ASSERT_EQ(r5.head.status, parse_status::ok);
    EXPECT_TRUE(r5.head.meta.etag_present);
    EXPECT_EQ(r5.head.meta.etag.view(), "\"same\"");
  }

  // Interim 1xx ETag is ignored and does not pollute the final response.
  {
    std::string const interim_msg = "HTTP/1.1 103 Early Hints\r\nETag: " + huge_etag +
                                    "\r\n\r\n"
                                    "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";
    parse_options o;
    o.expected_etag = huge_etag;
    auto const r    = parse_message(interim_msg, {100, 1550}, o, /*capture_etag_cb=*/true);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_EQ(r.head.interim, 1U);
    EXPECT_FALSE(r.head.meta.etag_present);
    EXPECT_EQ(r.head.meta.etag_match, etag_match_state::missing);
    EXPECT_TRUE(r.head.callback_etag.empty());
  }
}

TEST(HttpEtagTest, ThrowingOnEtagSinkFailsCleanlyAndStickily)
{
  std::string_view const msg = "HTTP/1.1 200 OK\r\nETag: \"abc\"\r\nContent-Length: 0\r\n\r\n";
  auto run_case              = [&](auto&& thrower, std::error_code expected_ec) {
    response_parser p;
    response_meta meta;
    std::error_code ec;
    std::size_t used = 0;
    auto no_field    = [](std::string_view, std::string_view) noexcept {};
    auto const st =
      p.parse_header(msg, used, meta, ec, no_field, [&](std::string_view) { thrower(); });
    EXPECT_EQ(st, parse_status::error);
    EXPECT_EQ(p.last_error(), parse_error::sink_failed);
    EXPECT_EQ(ec, expected_ec);

    // Sticky on subsequent calls.
    std::error_code again;
    std::size_t again_used = 99;
    EXPECT_EQ(p.parse_header(msg, again_used, meta, again), parse_status::error);
    EXPECT_EQ(again, expected_ec);
    EXPECT_EQ(again_used, 0U);
  };

  run_case([] { throw std::bad_alloc{}; }, std::make_error_code(std::errc::not_enough_memory));
  auto const code = std::make_error_code(std::errc::no_buffer_space);
  run_case([&] { throw std::system_error(code); }, code);
  run_case([] { throw std::system_error(std::error_code{}); },
           make_error_code(errc::unhandled_exception));
  run_case([] { throw 7; }, make_error_code(errc::unhandled_exception));
}

TEST(HttpEtagTest, ExactInlineCapacityBoundary)
{
  constexpr std::size_t cap = response_meta::inline_etag_capacity;
  static_assert(cap == 1024);

  // Exactly 1024 bytes: succeeds inline without truncation.
  std::string const etag_1024 = "\"" + std::string(cap - 2, 'a') + "\"";
  ASSERT_EQ(etag_1024.size(), cap);
  std::string const msg_1024 =
    "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: " + etag_1024 + "\r\n\r\n";
  {
    auto const r = grind(msg_1024);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_FALSE(r.head.meta.etag.truncated);
    EXPECT_FALSE(r.head.meta.truncated_fields);
    EXPECT_EQ(r.head.meta.etag.view(), etag_1024);
  }

  // 1025 bytes: fails explicitly without expected_etag/on_etag, succeeds with either.
  std::string const etag_1025 = "\"" + std::string(cap - 1, 'b') + "\"";
  ASSERT_EQ(etag_1025.size(), cap + 1);
  std::string const msg_1025 =
    "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nETag: " + etag_1025 + "\r\n\r\n";
  {
    failgrind(msg_1025, parse_error::header_limit);
    auto const r = parse_message(msg_1025, {});
    EXPECT_EQ(r.head.ec, errc::http_header_too_large);
  }
  {
    parse_options opts;
    opts.expected_etag = etag_1025;
    auto const r       = parse_message(msg_1025, {20, 500, 1040, msg_1025.size() - 2}, opts);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_EQ(r.head.meta.etag_match, etag_match_state::matched);
    EXPECT_TRUE(r.head.meta.etag.empty());
    EXPECT_TRUE(r.head.meta.etag.truncated);
    EXPECT_TRUE(r.head.meta.truncated_fields);
  }
  {
    auto const r =
      parse_message(msg_1025, {20, 500, 1040, msg_1025.size() - 2}, {}, /*capture_etag_cb=*/true);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_EQ(r.head.callback_etag, etag_1025);
    EXPECT_TRUE(r.head.meta.etag.empty());
    EXPECT_TRUE(r.head.meta.etag.truncated);
    EXPECT_TRUE(r.head.meta.truncated_fields);
  }
}

TEST(HttpEtagTest, ObsFoldedEtags)
{
  // <= 1024 B obs-folded ETag joins segments with a single SP and fits inline.
  {
    std::string const msg =
      "HTTP/1.1 200 OK\r\nETag: \"alpha\r\n beta\"\r\nContent-Length: 0\r\n\r\n";
    parse_options opts;
    opts.expected_etag = "\"alpha beta\"";
    auto const r       = grind(msg, opts, /*capture_etag_cb=*/true);
    ASSERT_EQ(r.head.status, parse_status::ok);
    EXPECT_TRUE(r.head.meta.etag_present);
    EXPECT_FALSE(r.head.meta.etag.truncated);
    EXPECT_FALSE(r.head.meta.truncated_fields);
    EXPECT_EQ(r.head.meta.etag.view(), "\"alpha beta\"");
    EXPECT_EQ(r.head.meta.etag_match, etag_match_state::matched);
    EXPECT_EQ(r.head.callback_etag, "\"alpha beta\"");
  }

  // > 1024 B and <= 4096 B obs-folded ETag: fails without handler, succeeds with
  // expected_etag/on_etag.
  {
    std::string const part1  = "\"" + std::string(700, 'p');
    std::string const part2  = std::string(700, 'q') + "\"";
    std::string const joined = part1 + " " + part2;
    ASSERT_GT(joined.size(), response_meta::inline_etag_capacity);
    std::string const msg =
      "HTTP/1.1 200 OK\r\nETag: " + part1 + "\r\n " + part2 + "\r\nContent-Length: 0\r\n\r\n";

    auto const err_r = parse_message(msg, {100, 720, 1430});
    EXPECT_EQ(err_r.head.status, parse_status::error);
    EXPECT_EQ(err_r.head.detail, parse_error::header_limit);
    EXPECT_EQ(err_r.head.ec, errc::http_header_too_large);

    parse_options opts;
    opts.expected_etag = joined;
    auto const ok_r    = parse_message(msg, {100, 720, 1430}, opts, /*capture_etag_cb=*/true);
    ASSERT_EQ(ok_r.head.status, parse_status::ok);
    EXPECT_EQ(ok_r.head.meta.etag_match, etag_match_state::matched);
    EXPECT_EQ(ok_r.head.callback_etag, joined);
    EXPECT_TRUE(ok_r.head.meta.etag.empty());
    EXPECT_TRUE(ok_r.head.meta.etag.truncated);
    EXPECT_TRUE(ok_r.head.meta.truncated_fields);
  }

  // > 4096 B obs-folded ETag exceeds max_obs_fold and fails with header_limit even with callbacks.
  {
    std::string const part1 = "\"" + std::string(2100, 'm');
    std::string const part2 = std::string(2100, 'n') + "\"";
    std::string const msg =
      "HTTP/1.1 200 OK\r\nETag: " + part1 + "\r\n " + part2 + "\r\nContent-Length: 0\r\n\r\n";
    parse_options opts;
    std::string const joined = part1 + " " + part2;
    opts.expected_etag       = joined;
    auto const r             = parse_message(msg, {1000, 2500}, opts, /*capture_etag_cb=*/true);
    EXPECT_EQ(r.head.status, parse_status::error);
    EXPECT_EQ(r.head.detail, parse_error::header_limit);
    EXPECT_EQ(r.head.ec, errc::http_header_too_large);
  }
}

TEST(HttpEtagTest, WeakEtagsShortAndLong)
{
  // Short weak ETag: stored verbatim; mismatched against strong expected_etag.
  {
    std::string const weak_etag   = "W/\"short-tag\"";
    std::string const strong_etag = "\"short-tag\"";
    std::string const msg =
      "HTTP/1.1 200 OK\r\nETag: " + weak_etag + "\r\nContent-Length: 0\r\n\r\n";

    parse_options strong_opts;
    strong_opts.expected_etag = strong_etag;
    auto const mismatch_r     = grind(msg, strong_opts);
    ASSERT_EQ(mismatch_r.head.status, parse_status::ok);
    EXPECT_EQ(mismatch_r.head.meta.etag.view(), weak_etag);
    EXPECT_FALSE(mismatch_r.head.meta.etag.truncated);
    EXPECT_EQ(mismatch_r.head.meta.etag_match, etag_match_state::mismatched);

    parse_options weak_opts;
    weak_opts.expected_etag = weak_etag;
    auto const match_r      = grind(msg, weak_opts);
    ASSERT_EQ(match_r.head.status, parse_status::ok);
    EXPECT_EQ(match_r.head.meta.etag_match, etag_match_state::matched);
  }

  // Long (> 1024 B) weak ETag: mismatched against strong expected_etag, matched against weak,
  // delivered verbatim via on_etag.
  {
    std::string const opaque      = std::string(1200, 'w');
    std::string const weak_etag   = "W/\"" + opaque + "\"";
    std::string const strong_etag = "\"" + opaque + "\"";
    ASSERT_GT(weak_etag.size(), response_meta::inline_etag_capacity);
    std::string const msg =
      "HTTP/1.1 200 OK\r\nETag: " + weak_etag + "\r\nContent-Length: 0\r\n\r\n";

    parse_options strong_opts;
    strong_opts.expected_etag = strong_etag;
    auto const mismatch_r =
      parse_message(msg, {50, 600, 1210}, strong_opts, /*capture_etag_cb=*/true);
    ASSERT_EQ(mismatch_r.head.status, parse_status::ok);
    EXPECT_EQ(mismatch_r.head.meta.etag_match, etag_match_state::mismatched);
    EXPECT_EQ(mismatch_r.head.callback_etag, weak_etag);
    EXPECT_TRUE(mismatch_r.head.meta.etag.empty());
    EXPECT_TRUE(mismatch_r.head.meta.etag.truncated);

    parse_options weak_opts;
    weak_opts.expected_etag = weak_etag;
    auto const match_r      = parse_message(msg, {50, 600, 1210}, weak_opts);
    ASSERT_EQ(match_r.head.status, parse_status::ok);
    EXPECT_EQ(match_r.head.meta.etag_match, etag_match_state::matched);
  }
}

TEST(HttpEtagTest, Interim103HugeEtagIgnoredUnderDefaultOptions)
{
  std::string const huge_etag         = "\"" + std::string(1500, 'h') + "\"";
  std::string const msg_no_final_etag = "HTTP/1.1 103 Early Hints\r\nETag: " + huge_etag +
                                        "\r\n\r\n"
                                        "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n";
  // Default parse_options{} (no expected_etag, no on_etag): must succeed and ignore 103 ETag.
  auto const r1 = parse_message(msg_no_final_etag, {40, 800, 1540});
  ASSERT_EQ(r1.head.status, parse_status::ok);
  EXPECT_EQ(r1.head.interim, 1U);
  EXPECT_EQ(r1.head.meta.status, 200U);
  EXPECT_FALSE(r1.head.meta.etag_present);
  EXPECT_TRUE(r1.head.meta.etag.empty());
  EXPECT_FALSE(r1.head.meta.etag.truncated);
  EXPECT_FALSE(r1.head.meta.truncated_fields);

  // Final short ETag after a 103 huge ETag is captured normally.
  std::string const msg_with_final_etag =
    "HTTP/1.1 103 Early Hints\r\nETag: " + huge_etag +
    "\r\n\r\n"
    "HTTP/1.1 200 OK\r\nETag: \"final\"\r\nContent-Length: 0\r\n\r\n";
  auto const r2 = parse_message(msg_with_final_etag, {100, 1530, 1560});
  ASSERT_EQ(r2.head.status, parse_status::ok);
  EXPECT_EQ(r2.head.interim, 1U);
  EXPECT_TRUE(r2.head.meta.etag_present);
  EXPECT_EQ(r2.head.meta.etag.view(), "\"final\"");
  EXPECT_FALSE(r2.head.meta.etag.truncated);
  EXPECT_FALSE(r2.head.meta.truncated_fields);
}

TEST(HttpEtagTest, DuplicateEtagsRejectConflictsAndAllowIdenticalLongValues)
{
  std::string const huge_a     = "\"" + std::string(1300, 'a') + "\"";
  std::string const huge_b     = "\"" + std::string(1300, 'b') + "\"";
  std::string const short_etag = "\"small\"";

  auto expect_conflict = [&](std::string const& first, std::string const& second) {
    std::string const msg =
      "HTTP/1.1 200 OK\r\nETag: " + first + "\r\nETag: " + second + "\r\nContent-Length: 0\r\n\r\n";
    response_parser p;
    response_meta meta;
    std::error_code ec;
    std::size_t used = 0;
    auto no_field    = [](std::string_view, std::string_view) noexcept {};
    auto on_etag     = [](std::string_view) {};
    ASSERT_EQ(p.parse_header(msg, used, meta, ec, no_field, on_etag), parse_status::error);
    EXPECT_EQ(p.last_error(), parse_error::bad_etag);
    EXPECT_EQ(ec, make_error_code(errc::http_bad_message));
    EXPECT_FALSE(meta.etag_present);
    EXPECT_TRUE(meta.etag.empty());
  };

  expect_conflict(huge_a, short_etag);
  expect_conflict(short_etag, huge_a);
  expect_conflict(huge_a, huge_b);

  // Identical >1024B duplicate ETags with on_etag succeed and preserve truncation metadata.
  {
    std::string const msg = "HTTP/1.1 200 OK\r\nETag: " + huge_a + "\r\nETag: " + huge_a +
                            "\r\nContent-Length: 0\r\n\r\n";
    response_parser p;
    response_meta meta;
    std::error_code ec;
    std::size_t used = 0;
    std::vector<std::string> seen;
    auto no_field = [](std::string_view, std::string_view) noexcept {};
    auto on_etag  = [&](std::string_view v) { seen.emplace_back(v); };
    ASSERT_EQ(p.parse_header(msg, used, meta, ec, no_field, on_etag), parse_status::ok);
    EXPECT_TRUE(meta.etag_present);
    EXPECT_TRUE(meta.etag.empty());
    EXPECT_TRUE(meta.etag.truncated);
    EXPECT_TRUE(meta.truncated_fields);
    ASSERT_EQ(seen.size(), 2U);
    EXPECT_EQ(seen[0], huge_a);
    EXPECT_EQ(seen[1], huge_a);
  }

  // Move the unconsumed prefix to a different allocation between fields. Comparing folded
  // values must not retain a pointer into the old receive buffer or replay either callback.
  for (bool conflict : {false, true}) {
    std::string const prefix = "\"" + std::string(1100, 'x');
    std::string first      = "HTTP/1.1 200 OK\r\nETag: " + prefix + "\r\n end\"\r\nX-Once: a\r\nE";
    std::string const tail = "Tag: " + prefix + (conflict ? " bad\"" : " end\"") + "\r\n\r\n";
    parse_options opts;
    opts.header_limit = static_cast<std::uint32_t>(first.size() + tail.size());
    response_parser parser{opts};
    response_meta meta;
    std::size_t used = 0;
    std::error_code ec;
    int fields = 0, tags = 0;
    auto field = [&](std::string_view, std::string_view) noexcept { ++fields; };
    auto tag   = [&](std::string_view) { ++tags; };
    ASSERT_EQ(parser.parse_header(first, used, meta, ec, field, tag), parse_status::need_more);
    auto moved = first.substr(used) + tail;
    first.assign(first.size(), '!');
    EXPECT_EQ(parser.parse_header(moved, used, meta, ec, field, tag),
              conflict ? parse_status::error : parse_status::ok);
    EXPECT_EQ(fields, 1);
    EXPECT_EQ(tags, conflict ? 1 : 2);
    if (conflict) {
      EXPECT_EQ(parser.last_error(), parse_error::bad_etag);
    } else {
      EXPECT_EQ(used, moved.size());
    }
  }

  // Identical >1024B duplicate ETags with expected_etag (both matched and mismatched) succeed.
  {
    std::string const msg = "HTTP/1.1 200 OK\r\nETag: " + huge_a + "\r\nETag: " + huge_a +
                            "\r\nContent-Length: 0\r\n\r\n";
    parse_options o_match;
    o_match.expected_etag = huge_a;
    auto const rm         = parse_message(msg, {100, 1450}, o_match);
    ASSERT_EQ(rm.head.status, parse_status::ok);
    EXPECT_EQ(rm.head.meta.etag_match, etag_match_state::matched);

    parse_options o_mismatch;
    o_mismatch.expected_etag = "\"other\"";
    auto const rmm           = parse_message(msg, {100, 1450}, o_mismatch);
    ASSERT_EQ(rmm.head.status, parse_status::ok);
    EXPECT_EQ(rmm.head.meta.etag_match, etag_match_state::mismatched);
  }
}

TEST(HttpEtagTest, ParserResetReuseAcrossKeepAliveResponses)
{
  std::string const huge_etag = "\"" + std::string(1400, 'k') + "\"";
  response_meta meta;
  std::error_code ec;
  std::size_t used = 0;

  // 1. Long ETag matched in-place.
  parse_options opts1;
  opts1.expected_etag = huge_etag;
  response_parser p{opts1};
  std::string const r1 = "HTTP/1.1 200 OK\r\nETag: " + huge_etag + "\r\nContent-Length: 0\r\n\r\n";
  ASSERT_EQ(p.parse_header(r1, used, meta, ec), parse_status::ok);
  EXPECT_TRUE(p.done());
  EXPECT_EQ(meta.etag_match, etag_match_state::matched);
  EXPECT_TRUE(meta.etag.truncated);
  EXPECT_TRUE(meta.truncated_fields);

  // 2. Reset for ETag mismatch on next response.
  parse_options opts2;
  opts2.expected_etag = "\"expected\"";
  p.reset(opts2);
  std::string_view const r2 = "HTTP/1.1 200 OK\r\nETag: \"different\"\r\nContent-Length: 0\r\n\r\n";
  ASSERT_EQ(p.parse_header(r2, used, meta, ec), parse_status::ok);
  EXPECT_TRUE(p.done());
  EXPECT_EQ(meta.etag_match, etag_match_state::mismatched);
  EXPECT_FALSE(meta.etag.truncated);
  EXPECT_FALSE(meta.truncated_fields);
  EXPECT_EQ(meta.etag.view(), "\"different\"");

  // 3. Reset and hit sticky duplicate Content-Range error.
  p.reset();
  std::string_view const r3 =
    "HTTP/1.1 206 Partial Content\r\n"
    "Content-Range: bytes 0-9/100\r\n"
    "Content-Range: bytes 1-9/100\r\n"
    "Content-Length: 10\r\n\r\n";
  EXPECT_EQ(p.parse_header(r3, used, meta, ec), parse_status::error);
  EXPECT_EQ(p.last_error(), parse_error::bad_content_range);
  EXPECT_EQ(ec, errc::http_bad_message);
  // Sticky before reset.
  EXPECT_EQ(p.parse_header(r2, used, meta, ec), parse_status::error);
  EXPECT_EQ(p.last_error(), parse_error::bad_content_range);

  // 4. Reset clears sticky error and parses a normal keep-alive 206 cleanly.
  p.reset();
  EXPECT_EQ(p.last_error(), parse_error::none);
  EXPECT_EQ(p.interim_responses(), 0U);
  std::string_view const r4 =
    "HTTP/1.1 206 Partial Content\r\n"
    "Content-Range: bytes 0-3/100\r\n"
    "ETag: \"fresh\"\r\n"
    "Content-Length: 4\r\n\r\nabcd";
  ASSERT_EQ(p.parse_header(r4, used, meta, ec), parse_status::ok);
  EXPECT_EQ(p.last_error(), parse_error::none);
  EXPECT_FALSE(ec);
  EXPECT_EQ(meta.status, 206U);
  EXPECT_TRUE(meta.keep_alive);
  ASSERT_TRUE(meta.range.has_value());
  EXPECT_EQ(*meta.range, (content_range{0, 3, 100, false}));
  EXPECT_EQ(meta.etag.view(), "\"fresh\"");
  EXPECT_FALSE(meta.etag.truncated);
  EXPECT_FALSE(meta.truncated_fields);
  EXPECT_EQ(meta.etag_match, etag_match_state::unchecked);
  EXPECT_EQ(p.body_remaining(), 4U);
  p.consume_direct(4);
  EXPECT_TRUE(p.done());
}

// ------------------------------------------------------------------------------------------------
// Duplicate Content-Range validation (RFC 9110 §5.3)

TEST(HttpContentRangeDuplicateTest, ConflictingDuplicatesRejectedAcrossSplits)
{
  auto check_rejected = [](std::string const& headers) {
    std::string const msg =
      "HTTP/1.1 206 Partial Content\r\n" + headers + "Content-Length: 10\r\n\r\n0123456789";
    failgrind(msg, parse_error::bad_content_range);
    auto const r = parse_message(msg, {});
    EXPECT_EQ(r.head.ec, errc::http_bad_message);
  };

  // Differing start, end, or complete length.
  check_rejected("Content-Range: bytes 0-9/100\r\nContent-Range: bytes 1-9/100\r\n");
  check_rejected("Content-Range: bytes 0-9/100\r\nContent-Range: bytes 0-8/100\r\n");
  check_rejected("Content-Range: bytes 0-9/100\r\nContent-Range: bytes 0-9/200\r\n");
  // Known complete length vs unknown '*', including UINT64_MAX sentinel collision attempts.
  check_rejected("Content-Range: bytes 0-9/100\r\nContent-Range: bytes 0-9/*\r\n");
  check_rejected("Content-Range: bytes 0-9/*\r\nContent-Range: bytes 0-9/18446744073709551615\r\n");
  check_rejected("Content-Range: bytes 0-9/18446744073709551615\r\nContent-Range: bytes 0-9/*\r\n");
  // Satisfied range vs unsatisfied range (*/complete).
  check_rejected("Content-Range: bytes 0-9/100\r\nContent-Range: bytes */100\r\n");
  // Two conflicting unsatisfied ranges.
  check_rejected("Content-Range: bytes */100\r\nContent-Range: bytes */200\r\n");
  // Valid + malformed, malformed + valid, malformed + malformed.
  check_rejected("Content-Range: bytes 0-9/100\r\nContent-Range: bytes bogus\r\n");
  check_rejected("Content-Range: bytes bogus\r\nContent-Range: bytes 0-9/100\r\n");
  check_rejected("Content-Range: bytes bogus1\r\nContent-Range: bytes bogus2\r\n");
}

TEST(HttpContentRangeDuplicateTest, IdenticalDuplicatesAllowedAndSingleMalformedUnset)
{
  // Identical duplicates (including case and spacing normalization) are accepted consistently with
  // duplicate identical Content-Length values.
  auto const dup_ok = grind(
    "HTTP/1.1 206 Partial Content\r\n"
    "Content-Range: bytes 0-9/100\r\n"
    "Content-Range:   BYTES   0-9/100 \r\n"
    "Content-Length: 10\r\n"
    "\r\n0123456789");
  ASSERT_EQ(dup_ok.head.status, parse_status::ok);
  ASSERT_TRUE(dup_ok.head.meta.range.has_value());
  EXPECT_EQ(*dup_ok.head.meta.range, (content_range{0, 9, 100, false}));

  // Identical duplicates for unsatisfied (*/complete) and unknown-complete (a-b/*) forms.
  auto const dup_unsatisfied = grind(
    "HTTP/1.1 416 Range Not Satisfiable\r\n"
    "Content-Range: bytes */100\r\n"
    "Content-Range:   BYTES */100\t\r\n"
    "Content-Length: 0\r\n\r\n");
  ASSERT_EQ(dup_unsatisfied.head.status, parse_status::ok);
  ASSERT_TRUE(dup_unsatisfied.head.meta.range.has_value());
  EXPECT_EQ(*dup_unsatisfied.head.meta.range, (content_range{0, 0, 100, true}));

  auto const dup_unknown_complete = grind(
    "HTTP/1.1 206 Partial Content\r\n"
    "Content-Range: bytes 0-9/*\r\n"
    "Content-Range: BYTES  0-9/*\r\n"
    "Content-Length: 10\r\n\r\n0123456789");
  ASSERT_EQ(dup_unknown_complete.head.status, parse_status::ok);
  ASSERT_TRUE(dup_unknown_complete.head.meta.range.has_value());
  EXPECT_EQ(*dup_unknown_complete.head.meta.range, (content_range{0, 9, unknown_length, false}));

  // Single malformed Content-Range leaves meta.range unset (callers treat a 206 without a range
  // as an unverified mismatch / fallback).
  auto const single_bad = grind(
    "HTTP/1.1 206 Partial Content\r\n"
    "Content-Range: items 0-9/100\r\n"
    "Content-Length: 10\r\n"
    "\r\n0123456789");
  ASSERT_EQ(single_bad.head.status, parse_status::ok);
  EXPECT_FALSE(single_bad.head.meta.range.has_value());

  // Content-Range on a discarded interim 1xx head does not conflict with the final 206 response.
  auto const interim_cr = grind(
    "HTTP/1.1 103 Early Hints\r\n"
    "Content-Range: bytes 50-59/999\r\n"
    "\r\n"
    "HTTP/1.1 206 Partial Content\r\n"
    "Content-Range: bytes 0-9/100\r\n"
    "Content-Length: 10\r\n"
    "\r\n0123456789");
  ASSERT_EQ(interim_cr.head.status, parse_status::ok);
  EXPECT_EQ(interim_cr.head.interim, 1U);
  ASSERT_TRUE(interim_cr.head.meta.range.has_value());
  EXPECT_EQ(*interim_cr.head.meta.range, (content_range{0, 9, 100, false}));
}
