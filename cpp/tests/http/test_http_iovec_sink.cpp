/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <sys/uio.h>

#include <cstddef>
#include <cstring>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include <gtest/gtest.h>

#include "experimental/http/codec/rules.hpp"
#include "experimental/http/errc.hpp"
#include "http_s3_fixtures.hpp"
#include "http_test_support.hpp"

using namespace kvikio::experimental::detail::http;

TEST(HttpIovecSinkTest, ScatterCursor)
{
  std::string a(10, '.'), b(0, '.'), c(5, '.'), d(7, '.');
  iovec dst[4] = {
    {a.data(), a.size()}, {b.data(), b.size()}, {c.data(), c.size()}, {d.data(), d.size()}};
  iovec_sink s{dst};
  EXPECT_EQ(s.capacity(), 22U);
  EXPECT_EQ(s.remaining(), 22U);
  EXPECT_FALSE(s.init(22));
  EXPECT_FALSE(s.init(std::nullopt));
  EXPECT_EQ(s.init(23), errc::http_length_mismatch);

  s.copy_in(std::string_view{"0123456789AB"});  // spans a, skips empty b, into c
  EXPECT_EQ(s.written(), 12U);
  EXPECT_EQ(a, "0123456789");
  EXPECT_EQ(c, "AB...");

  iovec scratch[8];
  iovec_sink const& cs = s;
  auto w               = cs.window(scratch, 100);
  ASSERT_EQ(w.size(), 2U);
  EXPECT_EQ(w[0].iov_base, c.data() + 2);
  EXPECT_EQ(w[0].iov_len, 3U);
  EXPECT_EQ(w[1].iov_base, d.data());
  EXPECT_EQ(w[1].iov_len, 7U);
  w = s.window(scratch, 2);  // byte cap
  ASSERT_EQ(w.size(), 1U);
  EXPECT_EQ(w[0].iov_len, 2U);
  w = s.window(std::span<iovec>{scratch, 1}, 100);  // iovec cap
  EXPECT_EQ(w.size(), 1U);

  std::byte* ptr    = nullptr;
  std::uint64_t len = 0;
  EXPECT_TRUE(s.contiguous_window(ptr, len, 3));  // fits in the rest of c
  EXPECT_EQ(ptr, reinterpret_cast<std::byte*>(c.data() + 2));
  EXPECT_EQ(len, 3U);
  EXPECT_FALSE(s.contiguous_window(ptr, len, 4));  // would span c and d

  std::memcpy(c.data() + 2, "CDE", 3);
  std::memcpy(d.data(), "FG", 2);
  s.commit(5);
  EXPECT_EQ(s.written(), 17U);
  EXPECT_TRUE(s.contiguous_window(ptr, len, 1000));
  EXPECT_EQ(len, 5U);
  EXPECT_EQ(ptr, reinterpret_cast<std::byte*>(d.data() + 2));
  EXPECT_EQ(s.init(6), errc::http_length_mismatch);  // checks what is left
  s.commit(100);                                     // clamped
  EXPECT_EQ(s.remaining(), 0U);
  EXPECT_TRUE(s.window(scratch, 100).empty());
  EXPECT_FALSE(s.contiguous_window(ptr, len, 100));
  s.copy_in(std::string_view{"overflow"});  // dropped
  EXPECT_EQ(s.written(), 22U);

  iovec_sink empty;
  EXPECT_EQ(empty.capacity(), 0U);
  EXPECT_TRUE(empty.window(scratch, 10).empty());
  EXPECT_EQ(empty.init(0), std::error_code{});
}

TEST(HttpIovecSinkTest, ChunkedErrorBody)
{
  // The chunked decoder feeding an iovec_sink scatter list (drained error body).
  std::string_view const msg = s3_fixtures::resp_403;
  response_parser p;
  response_meta meta;
  std::error_code ec;
  std::size_t used = 0;
  ASSERT_EQ(p.parse_header(msg, used, meta, ec), parse_status::ok);
  ASSERT_EQ(meta.body, framing::chunked);

  std::string x(100, '\0'), y(100, '\0'), z(100, '\0');
  iovec dst[3] = {{x.data(), x.size()}, {y.data(), y.size()}, {z.data(), z.size()}};
  iovec_sink sink{dst};
  chunked_decoder dec{max_error_body};
  std::size_t body_used = 0;
  auto const st         = dec.feed(
    msg.substr(used),
    body_used,
    [&sink](std::span<char const> s) noexcept { sink.copy_in(s); },
    ec);
  ASSERT_EQ(st, parse_status::ok);
  EXPECT_EQ(used + body_used, msg.size());
  EXPECT_EQ(dec.body_bytes(), sink.written());
  std::string const body = (x + y + z).substr(0, sink.written());
  EXPECT_TRUE(extract_error_code(body, meta));
  EXPECT_EQ(meta.amz_error_code.view(), "AccessDenied");
}

TEST(HttpChunkedTest, ThrowingSinkFailsWithReason)
{
  std::string_view const body = "5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n";

  auto run_case = [&](auto&& thrower, std::error_code expected_ec) {
    std::string out;
    int calls = 0;
    chunked_decoder dec;
    std::error_code ec;
    std::size_t used = 0;
    auto const st    = dec.feed(
      body,
      used,
      [&](std::span<char const> s) {
        if (++calls == 2) { thrower(); }
        out.append(s.data(), s.size());
      },
      ec);
    EXPECT_EQ(st, parse_status::error);
    EXPECT_EQ(used, 13U);  // up to the data of the chunk the sink failed on
    EXPECT_EQ(ec, expected_ec);
    EXPECT_EQ(dec.last_error(), parse_error::sink_failed);
    EXPECT_EQ(out, "hello");
    EXPECT_EQ(dec.body_bytes(), 5U);
    // Sticky, with the same reason.
    std::error_code again;
    std::size_t again_used = 0;
    EXPECT_EQ(dec.feed(body, again_used, [](std::span<char const>) {}, again), parse_status::error);
    EXPECT_EQ(again, ec);
    EXPECT_EQ(again_used, 0U);
  };

  run_case([] { throw std::bad_alloc{}; }, std::make_error_code(std::errc::not_enough_memory));
  auto const code = std::make_error_code(std::errc::no_buffer_space);
  run_case([&] { throw std::system_error(code); }, code);
  run_case([] { throw std::system_error(std::error_code{}); },
           make_error_code(errc::unhandled_exception));
  run_case([] { throw 42; }, make_error_code(errc::unhandled_exception));
}

TEST(HttpChunkedTest, EmptyNullSpanIsSafe)
{
  chunked_decoder dec;
  std::size_t used = 99;
  std::error_code ec;
  int sink_calls = 0;
  auto sink      = [&](std::span<char const>) noexcept { ++sink_calls; };

  std::span<char const> const empty_null{};
  ASSERT_EQ(empty_null.data(), nullptr);
  ASSERT_EQ(empty_null.size(), 0U);
  EXPECT_EQ(dec.feed(empty_null, used, sink, ec), parse_status::need_more);
  EXPECT_EQ(used, 0U);
  EXPECT_FALSE(ec);
  EXPECT_EQ(sink_calls, 0);

  // Also safe after consuming a chunk (size_line with _expect_crlf) and in trailers state.
  std::string_view const chunk1 = "1\r\nX";
  EXPECT_EQ(dec.feed(chunk1, used, sink, ec), parse_status::need_more);
  EXPECT_EQ(used, chunk1.size());
  EXPECT_EQ(sink_calls, 1);
  EXPECT_EQ(dec.feed(empty_null, used, sink, ec), parse_status::need_more);
  EXPECT_EQ(used, 0U);
  EXPECT_FALSE(ec);

  std::string_view const end_chunk = "\r\n0\r\n";
  EXPECT_EQ(dec.feed(end_chunk, used, sink, ec), parse_status::need_more);
  EXPECT_EQ(used, end_chunk.size());
  EXPECT_EQ(dec.feed(empty_null, used, sink, ec), parse_status::need_more);
  EXPECT_EQ(used, 0U);
  EXPECT_FALSE(ec);

  std::string_view const final_crlf = "\r\n";
  EXPECT_EQ(dec.feed(final_crlf, used, sink, ec), parse_status::ok);
  EXPECT_EQ(used, final_crlf.size());
  EXPECT_TRUE(dec.done());
}

TEST(HttpChunkedTest, ChunkLineCapWholeAndFragmented)
{
  constexpr std::size_t cap = codec_detail::max_chunk_line;
  // A first chunk (so the cap also holds after a chunk's CRLF), then a chunk whose line is
  // "1;aaa...a" of `line` bytes before its CRLF, then the last chunk.
  std::string const lead = "1\r\nA\r\n";
  auto body              = [&](std::size_t line) {
    return lead + "1;" + std::string(line - 2, 'a') + "\r\nB\r\n0\r\n\r\n";
  };
  // Cut points relative to the start of the long line: the whole body in one piece, the line's
  // bytes in two pieces, all of its bytes without the CRLF, with only the CR, a byte short.
  auto layouts = [&](std::size_t line) {
    std::size_t const at = lead.size();
    return std::vector<std::vector<std::size_t>>{
      {}, {at + line / 2}, {at + line}, {at + line + 1}, {at + line - 1}, {at, at + cap}};
  };

  {
    auto const msg = body(cap);
    for (auto const& cuts : layouts(cap)) {
      auto const r = http_test::decode_chunked(msg, cuts);
      EXPECT_EQ(r.status, parse_status::ok);
      EXPECT_EQ(r.body, "AB");
      EXPECT_EQ(r.consumed, msg.size());
    }
  }
  {
    auto const msg = body(cap + 1);
    for (auto const& cuts : layouts(cap + 1)) {
      auto const r = http_test::decode_chunked(msg, cuts);
      EXPECT_EQ(r.status, parse_status::error);
      EXPECT_EQ(r.detail, parse_error::bad_chunk_extension);
      EXPECT_EQ(r.ec, errc::http_bad_message);
      EXPECT_EQ(r.body, "A");
    }
  }
}
