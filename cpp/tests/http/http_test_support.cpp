/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "http_test_support.hpp"

#include <span>

#include <gtest/gtest.h>

namespace http_test {

using namespace kvikio::experimental::detail::http;

head_result parse_head(std::string_view msg,
                       std::vector<std::size_t> const& cuts,
                       parse_options opts,
                       bool capture_etag_cb)
{
  head_result r;
  response_parser p{opts};
  std::string pending;
  std::size_t base = 0;  // message offset of pending[0]
  std::size_t pos  = 0;  // next message byte to feed
  std::size_t ci   = 0;
  auto on_field    = [&r](std::string_view n, std::string_view v) noexcept {
    r.fields.emplace_back(std::string{n}, std::string{v});
  };
  auto on_etag = [&r](std::string_view v) { r.callback_etag.assign(v.data(), v.size()); };
  for (;;) {
    std::size_t next = msg.size();
    while (ci < cuts.size()) {
      std::size_t const c = cuts[ci++];
      if (c > pos && c < msg.size()) {
        next = c;
        break;
      }
    }
    pending.append(msg.substr(pos, next - pos));
    pos                  = next;
    std::size_t consumed = 0;
    if (capture_etag_cb) {
      r.status = p.parse_header(std::span<char const>{pending.data(), pending.size()},
                                consumed,
                                r.meta,
                                r.ec,
                                on_field,
                                on_etag);
    } else {
      r.status = p.parse_header(
        std::span<char const>{pending.data(), pending.size()}, consumed, r.meta, r.ec, on_field);
    }
    EXPECT_LE(consumed, pending.size());
    base += consumed;
    pending.erase(0, consumed);
    if (r.status != parse_status::need_more || pos == msg.size()) break;
  }
  r.body_offset    = base;
  r.detail         = p.last_error();
  r.body_remaining = p.body_remaining();
  r.done           = p.done();
  r.interim        = p.interim_responses();
  return r;
}

chunked_result decode_chunked(std::string_view body,
                              std::vector<std::size_t> const& cuts,
                              std::uint64_t limit)
{
  chunked_result r;
  chunked_decoder d{limit};
  std::string pending;
  std::size_t pos = 0;
  std::size_t ci  = 0;
  auto sink       = [&r](std::span<char const> s) noexcept {
    r.body.append(s.data(), s.size());
    ++r.sink_calls;
  };
  for (;;) {
    std::size_t next = body.size();
    while (ci < cuts.size()) {
      std::size_t const c = cuts[ci++];
      if (c > pos && c < body.size()) {
        next = c;
        break;
      }
    }
    pending.append(body.substr(pos, next - pos));
    pos                  = next;
    std::size_t consumed = 0;
    r.status = d.feed(std::span<char const>{pending.data(), pending.size()}, consumed, sink, r.ec);
    EXPECT_LE(consumed, pending.size());
    r.consumed += consumed;
    pending.erase(0, consumed);
    if (r.status != parse_status::need_more || pos == body.size()) break;
  }
  r.detail = d.last_error();
  if (r.status == parse_status::ok) { EXPECT_TRUE(d.done()); }
  return r;
}

message_result parse_message(std::string_view msg,
                             std::vector<std::size_t> const& cuts,
                             parse_options opts,
                             bool capture_etag_cb)
{
  message_result r;
  r.head = parse_head(msg, cuts, opts, capture_etag_cb);
  if (r.head.status != parse_status::ok) return r;
  std::string_view const rest = msg.substr(r.head.body_offset);
  switch (r.head.meta.body) {
    case framing::none: r.body_complete = true; break;
    case framing::length: {
      auto const cl   = r.head.meta.content_length.value_or(0);
      r.body_complete = rest.size() >= cl;
      r.body          = std::string{rest.substr(0, static_cast<std::size_t>(cl))};
      break;
    }
    case framing::chunked: {
      std::vector<std::size_t> shifted;
      for (std::size_t c : cuts) {
        if (c > r.head.body_offset) { shifted.push_back(c - r.head.body_offset); }
      }
      r.chunked       = decode_chunked(rest, shifted);
      r.body          = r.chunked.body;
      r.body_complete = r.chunked.status == parse_status::ok;
      break;
    }
    case framing::until_eof:
      r.body          = std::string{rest};
      r.body_complete = true;
      break;
  }
  return r;
}

std::vector<std::vector<std::size_t>> split_plans(std::size_t size)
{
  std::vector<std::vector<std::size_t>> plans;
  plans.emplace_back();
  for (std::size_t i = 1; i < size; ++i) {
    plans.push_back({i});
  }
  std::vector<std::size_t> drip;
  for (std::size_t i = 1; i < size; ++i) {
    drip.push_back(i);
  }
  plans.push_back(std::move(drip));
  return plans;
}

namespace {

void check_same_meta(response_meta const& a, response_meta const& b)
{
  EXPECT_EQ(a.status, b.status);
  EXPECT_EQ(a.version, b.version);
  EXPECT_EQ(a.keep_alive, b.keep_alive);
  EXPECT_EQ(a.body, b.body);
  EXPECT_EQ(a.content_length, b.content_length);
  EXPECT_EQ(a.range.has_value(), b.range.has_value());
  if (a.range && b.range) {
    EXPECT_EQ(a.range->first, b.range->first);
    EXPECT_EQ(a.range->last, b.range->last);
    EXPECT_EQ(a.range->complete, b.range->complete);
    EXPECT_EQ(a.range->unsatisfied, b.range->unsatisfied);
  }
  EXPECT_EQ(a.etag.view(), b.etag.view());
  EXPECT_EQ(a.etag.truncated, b.etag.truncated);
  EXPECT_EQ(a.etag_present, b.etag_present);
  EXPECT_EQ(a.etag_match, b.etag_match);
  EXPECT_EQ(a.request_id.view(), b.request_id.view());
  EXPECT_EQ(a.amz_id_2.view(), b.amz_id_2.view());
  EXPECT_EQ(a.date.view(), b.date.view());
  EXPECT_EQ(a.retry_after_ms, b.retry_after_ms);
  EXPECT_EQ(a.retry_after_present, b.retry_after_present);
  EXPECT_EQ(a.truncated_fields, b.truncated_fields);
}

void check_same(message_result const& a, message_result const& b)
{
  EXPECT_EQ(a.head.status, b.head.status);
  EXPECT_EQ(a.head.ec, b.head.ec);
  EXPECT_EQ(a.head.detail, b.head.detail);
  if (a.head.status != parse_status::error) {
    EXPECT_EQ(a.head.body_offset, b.head.body_offset);
    EXPECT_EQ(a.head.fields, b.head.fields);
    EXPECT_EQ(a.head.callback_etag, b.head.callback_etag);
    EXPECT_EQ(a.head.body_remaining, b.head.body_remaining);
    EXPECT_EQ(a.head.done, b.head.done);
    EXPECT_EQ(a.head.interim, b.head.interim);
    check_same_meta(a.head.meta, b.head.meta);
  }
  EXPECT_EQ(a.chunked.status, b.chunked.status);
  EXPECT_EQ(a.chunked.detail, b.chunked.detail);
  EXPECT_EQ(a.chunked.consumed, b.chunked.consumed);
  EXPECT_EQ(a.body, b.body);
  EXPECT_EQ(a.body_complete, b.body_complete);
}

}  // namespace

message_result grind(std::string_view msg, parse_options opts, bool capture_etag_cb)
{
  SCOPED_TRACE(std::string{"message: "} + std::string{msg});
  message_result const whole = parse_message(msg, {}, opts, capture_etag_cb);
  auto const plans           = split_plans(msg.size());
  for (std::size_t i = 1; i < plans.size(); ++i) {
    SCOPED_TRACE("split plan " + std::to_string(i) + " of " + std::to_string(plans.size() - 1));
    check_same(parse_message(msg, plans[i], opts, capture_etag_cb), whole);
  }
  return whole;
}

parse_error final_error(message_result const& r)
{
  if (r.head.status == parse_status::error) return r.head.detail;
  if (r.chunked.status == parse_status::error) return r.chunked.detail;
  return parse_error::none;
}

void failgrind(std::string_view msg, parse_error expected, parse_options opts, bool capture_etag_cb)
{
  SCOPED_TRACE(std::string{"message: "} + std::string{msg});
  message_result const r = grind(msg, opts, capture_etag_cb);
  ASSERT_EQ(final_error(r), expected);
}

chunked_result grind_chunked(std::string_view body, std::uint64_t limit)
{
  SCOPED_TRACE(std::string{"chunked body: "} + std::string{body});
  chunked_result const whole = decode_chunked(body, {}, limit);
  auto const plans           = split_plans(body.size());
  for (std::size_t i = 1; i < plans.size(); ++i) {
    SCOPED_TRACE("split plan " + std::to_string(i));
    chunked_result const r = decode_chunked(body, plans[i], limit);
    EXPECT_EQ(r.status, whole.status);
    EXPECT_EQ(r.ec, whole.ec);
    EXPECT_EQ(r.detail, whole.detail);
    EXPECT_EQ(r.consumed, whole.consumed);
    EXPECT_EQ(r.body, whole.body);
  }
  return whole;
}

}  // namespace http_test
