/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * SPDX-FileCopyrightText: Copyright (c) 2016-2019 Vinnie Falco (vinnie dot falco at gmail dot com)
 * SPDX-License-Identifier: BSL-1.0
 */

/*
 * Portions of this file are derived from Boost.Beast (https://github.com/boostorg/beast):
 *
 * Copyright (c) 2016-2019 Vinnie Falco (vinnie dot falco at gmail dot com)
 *
 * Distributed under the Boost Software License, Version 1.0. (See accompanying
 * file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)
 */

// Response head parser. Framing and connection rules are ported from Boost.Beast
// `boost/beast/http/impl/basic_parser.ipp` (`put`, `parse_start_line`, `parse_fields`,
// `finish_header` for responses, `do_field`, `keep_alive`); see the notice above.

#include "experimental/http/codec/response_parser.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <system_error>

#include "experimental/http/codec/content_range.hpp"
#include "experimental/http/codec/fields.hpp"
#include "experimental/http/codec/rules.hpp"
#include "experimental/http/errc.hpp"

namespace kvikio::experimental::detail::http {
namespace {

using codec_detail::rc;

// Parser flags (Beast `flag*`).
constexpr std::uint16_t f_http11              = 1U << 0;
constexpr std::uint16_t f_close               = 1U << 1;
constexpr std::uint16_t f_keep_alive          = 1U << 2;
constexpr std::uint16_t f_content_length      = 1U << 3;
constexpr std::uint16_t f_chunked             = 1U << 4;
constexpr std::uint16_t f_transfer_encoding   = 1U << 5;
constexpr std::uint16_t f_amz_retry_after     = 1U << 6;
constexpr std::uint16_t f_content_range       = 1U << 7;
constexpr std::uint16_t f_content_range_valid = 1U << 8;
constexpr std::uint16_t f_etag                = 1U << 9;
constexpr std::uint16_t f_te_incomplete       = 1U << 10;

// Retry-After / x-amz-retry-after are honoured up to 30 s (cap 30 s); the same cap bounds
// x-amz-retry-after so a bogus value cannot stall a slot.
constexpr std::uint64_t max_retry_after_ms = 30'000;

bool is_interim_status(std::uint16_t status) noexcept { return status / 100 == 1 && status != 101; }

void reset_meta(response_meta& m) noexcept
{
  m.status     = 0;
  m.version    = 11;
  m.keep_alive = true;
  m.body       = framing::none;
  m.content_length.reset();
  m.range.reset();
  m.etag.clear();
  m.request_id.clear();
  m.amz_id_2.clear();
  m.date.clear();
  m.amz_error_code.clear();
  m.retry_after_ms      = 0;
  m.retry_after_present = false;
  m.etag_present        = false;
  m.etag_match          = etag_match_state::unchecked;
  m.truncated_fields    = false;
}

std::error_code to_error_code(parse_error e) noexcept
{
  switch (e) {
    case parse_error::header_limit: return make_error_code(errc::http_header_too_large);
    case parse_error::body_limit: return make_error_code(errc::http_length_mismatch);
    default: return make_error_code(errc::http_bad_message);
  }
}

template <class EtagSink>
std::error_code deliver_etag(EtagSink const& sink, std::string_view value) noexcept
{
  try {
    sink.fn(sink.ctx, value);
    return {};
  } catch (std::bad_alloc const&) {
    return std::make_error_code(std::errc::not_enough_memory);
  } catch (std::system_error const& e) {
    return e.code() ? e.code() : make_error_code(errc::unhandled_exception);
  } catch (...) {
    return make_error_code(errc::unhandled_exception);
  }
}

template <std::size_t N>
void capture(inline_string<N>& dst, std::string_view v, response_meta& meta) noexcept
{
  if (!dst.assign(v)) { meta.truncated_fields = true; }
}

// Only reached for a duplicate overflow field. The receive buffer may have moved since
// the first callback; re-read the original field from the current span.
bool same_overflow_etag(char const* first, char const* last, std::string_view value) noexcept
{
  codec_detail::raw_field field;
  parse_error error{};
  if (first == nullptr || codec_detail::parse_field(first, last, field, error) != rc::ok) {
    return false;
  }
  auto prior = codec_detail::make_view(field.first, field.last);
  std::array<char, codec_detail::max_obs_fold> folded;
  if (field.folded && !codec_detail::join_folded(field.first, field.last, folded, prior)) {
    return false;
  }
  return prior == value;
}

}  // namespace

parse_status response_parser::parse_header_impl(std::span<char const> in,
                                                std::size_t& consumed,
                                                response_meta& meta,
                                                std::error_code& ec,
                                                field_sink fsink,
                                                etag_sink esink) noexcept
{
  consumed = 0;
  ec.clear();
  switch (_state) {
    case state::failed:
      ec = _error == parse_error::sink_failed ? _sink_ec : to_error_code(_error);
      return parse_status::error;
    case state::body:
    case state::done: return parse_status::ok;
    default: break;
  }

  char const* const begin = in.data();
  char const* const end   = begin + in.size();
  if (in.size() < _retained) { return parse_status::need_more; }
  char const* p          = begin + _retained;
  char const* first_etag = _retained ? begin : nullptr;
  // obs-fold join space (cold; Beast keeps 4 KiB as well). Intentionally uninitialized on the hot
  // path: `join_folded` writes every byte up to `out.size()`.
  std::array<char, codec_detail::max_obs_fold> fold_buf;
  parse_status result = parse_status::need_more;

  // The header limit window. Consuming n bytes lowers the remaining limit by n, so its end is
  // invariant within a call: compute it once (keeps the per-field critical path free of the
  // byte accounting). Beast `parse_fields`: incomplete although the whole remaining limit is
  // available => header_limit.
  std::size_t const limit_left  = _opts.header_limit - _header_bytes;
  bool const limited            = in.size() >= limit_left;
  char const* const last        = limited ? begin + limit_left : end;
  auto const need_more_or_limit = [&]() noexcept {
    if (limited) {
      _error = parse_error::header_limit;
      return parse_status::error;
    }
    return parse_status::need_more;
  };

  state st = _state;
  for (;;) {
    if (st == state::start_line) {
      char const* q    = p;
      unsigned version = 0;
      unsigned status  = 0;
      rc const r       = codec_detail::parse_status_line(q, last, version, status, _error);
      if (r != rc::ok) {
        result = r == rc::need_more ? need_more_or_limit() : parse_status::error;
        break;
      }
      reset_meta(meta);
      meta.status     = static_cast<std::uint16_t>(status);
      meta.version    = static_cast<std::uint8_t>(version);
      _flags          = version == 11 ? f_http11 : 0;
      _content_length = 0;
      p               = q;
      st              = state::fields;
      continue;
    }

    // state::fields
    if (last - p < 2) {
      result = need_more_or_limit();
      break;
    }
    if (p[0] == '\r') {
      if (p[1] != '\n') {
        _error = parse_error::bad_line_ending;
        result = parse_status::error;
        break;
      }
      p += 2;
      _state = st;
      if (finish_header(meta)) {  // interim 1xx skipped; parse the next status line
        st = state::start_line;
        continue;
      }
      st     = _state;
      result = parse_status::ok;
      break;
    }
    codec_detail::raw_field f;
    char const* q = p;
    rc const r    = codec_detail::parse_field(q, last, f, _error);
    if (r != rc::ok) {
      result = r == rc::need_more ? need_more_or_limit() : parse_status::error;
      break;
    }
    std::string_view value = codec_detail::make_view(f.first, f.last);
    if (f.folded && !codec_detail::join_folded(f.first, f.last, fold_buf, value)) {
      _error = parse_error::header_limit;
      result = parse_status::error;
      break;
    }
    known_field const id = lookup_field(f.name);
    if (id == known_field::unknown || id == known_field::content_type ||
        id == known_field::last_modified) {
      if (fsink.fn != nullptr) { fsink.fn(fsink.ctx, f.name, value); }
    } else {
      if (id == known_field::etag && (_flags & f_etag) == 0 && !is_interim_status(meta.status) &&
          value.size() > meta.etag.capacity()) {
        first_etag = p;
      }
      if (!apply_field(id, value, meta, esink, first_etag, last)) {
        result = parse_status::error;
        break;
      }
    }
    p = q;
  }

  if (result == parse_status::need_more && first_etag != nullptr) {
    // Do not replay callbacks or count these bytes twice against header_limit.
    _retained = static_cast<std::uint32_t>(p - first_etag);
    p         = first_etag;
  }
  _header_bytes += static_cast<std::uint32_t>(p - begin);
  _state   = st;
  consumed = static_cast<std::size_t>(p - begin);
  if (result == parse_status::error) {
    _state = state::failed;
    ec     = _error == parse_error::sink_failed ? _sink_ec : to_error_code(_error);
  }
  return result;
}

// Beast `do_field` (Connection, Content-Length, Transfer-Encoding) plus the S3 captures, for the
// fields `response_meta` decodes.
bool response_parser::apply_field(known_field id,
                                  std::string_view value,
                                  response_meta& meta,
                                  etag_sink esink,
                                  char const* first_overflow,
                                  char const* last) noexcept
{
  char const* const vend = value.data() + value.size();
  switch (id) {
    case known_field::connection:
    case known_field::proxy_connection: {
      char const* it  = value.data();
      bool need_comma = false;
      std::string_view tok;
      for (;;) {
        int const n = codec_detail::next_opt_token(it, vend, need_comma, tok);
        if (n == 0) break;
        if (n < 0) {
          _error = parse_error::bad_value;
          return false;
        }
        if (codec_detail::iequals_lower(tok, "close")) {
          _flags |= f_close;
        } else if (codec_detail::iequals_lower(tok, "keep-alive")) {
          _flags |= f_keep_alive;
        }
      }
      return true;
    }

    case known_field::content_length: {
      // A Transfer-Encoding already seen: a message must not carry both (RFC 9112 §6.3), in
      // either order — the Content-Length / Transfer-Encoding request-smuggling vector.
      if ((_flags & (f_chunked | f_transfer_encoding)) != 0) {
        _error = parse_error::bad_content_length;
        return false;
      }
      {
        // Fast path: a plain number (what every server sends).
        std::uint64_t v = 0;
        if (codec_detail::parse_dec_short(value.data(), value.data() + value.size(), v) == vend) {
          if ((_flags & f_content_length) != 0 && v != _content_length) {
            _error = parse_error::multiple_content_length;
            return false;
          }
          _content_length = v;
          _flags |= f_content_length;
          return true;
        }
      }
      // A comma list of equal values is allowed (RFC 9110 §8.6). Beast order: validate the whole
      // list, then require every element to be a number equal to any value seen before.
      std::size_t tokens = 0;
      {
        char const* it  = value.data();
        bool need_comma = false;
        std::string_view tok;
        for (int n = 0; (n = codec_detail::next_opt_token(it, vend, need_comma, tok)) != 0;
             ++tokens) {
          if (n < 0) {
            _error = parse_error::bad_content_length;
            return false;
          }
        }
      }
      if (tokens == 0) {
        _error = parse_error::bad_content_length;
        return false;
      }
      bool have              = (_flags & f_content_length) != 0;
      std::uint64_t existing = _content_length;
      char const* it         = value.data();
      bool need_comma        = false;
      std::string_view tok;
      while (codec_detail::next_opt_token(it, vend, need_comma, tok) > 0) {
        std::uint64_t v = 0;
        if (!codec_detail::parse_dec(tok, v)) {
          _error = parse_error::bad_content_length;
          return false;
        }
        if (have && v != existing) {
          _error = parse_error::multiple_content_length;
          return false;
        }
        have     = true;
        existing = v;
      }
      // Every comma must separate two numbers ("0," and ",0" are malformed).
      if (tokens != 1 + static_cast<std::size_t>(std::count(value.begin(), value.end(), ','))) {
        _error = parse_error::bad_content_length;
        return false;
      }
      _content_length = existing;
      _flags |= f_content_length;
      return true;
    }

    case known_field::transfer_encoding: {
      if ((_flags & (f_chunked | f_te_incomplete | f_content_length)) != 0) {
        // A subsequent field cannot repair a malformed list or a non-final chunked coding.
        _error = parse_error::bad_transfer_encoding;
        return false;
      }
      _flags |= f_transfer_encoding;
      char const* it  = value.data();
      bool need_comma = false;
      std::string_view tok;
      bool seen_chunked = false;
      for (;;) {
        int const n = codec_detail::next_opt_token(it, vend, need_comma, tok);
        if (n == 0) { break; }
        bool const chunked = n > 0 && codec_detail::iequals_lower(tok, "chunked");
        if (seen_chunked && (n < 0 || chunked)) {
          _error = parse_error::bad_transfer_encoding;
          return false;
        }
        if (n < 0 || seen_chunked) { _flags |= f_te_incomplete; }
        if (n < 0) { break; }
        seen_chunked |= chunked;
      }
      if (seen_chunked && (_flags & f_te_incomplete) == 0) { _flags |= f_chunked; }
      return true;
    }

    case known_field::content_range: {
      if (is_interim_status(meta.status)) { return true; }
      content_range cr;
      bool const valid = !parse_content_range(value, cr);
      if ((_flags & f_content_range) != 0) {
        // RFC 9110 §5.3: Content-Range is not a list-valued field. Allow identical duplicates
        // (matching Content-Length) and reject any conflicting or malformed duplicate.
        if (!valid || (_flags & f_content_range_valid) == 0 || !meta.range.has_value() ||
            *meta.range != cr) {
          if (_suffix_probe && meta.status == 206U) {
            meta.range.reset();
            return true;
          }
          _error = parse_error::bad_content_range;
          return false;
        }
        return true;
      }
      _flags |= f_content_range;
      if (valid) {
        meta.range = cr;
        _flags |= f_content_range_valid;
      }
      // Single malformed Content-Range is left unset; callers treat a 206 without a valid range
      // as a mismatch / fallback.
      return true;
    }

    case known_field::etag: {
      if (is_interim_status(meta.status)) { return true; }
      bool const first_etag = (_flags & f_etag) == 0;
      if (!first_etag) {
        // RFC 9110 §8.8.3 / §5.3: ETag is a single-valued field. Allow identical duplicates and
        // reject any conflicting duplicate.
        auto reject_etag = [&](parse_error err) noexcept {
          meta.etag.clear();
          meta.etag_present = false;
          meta.etag_match   = etag_match_state::unchecked;
          _error            = err;
          return false;
        };
        if (!meta.etag.truncated) {
          if (value != meta.etag.view()) { return reject_etag(parse_error::bad_etag); }
          return true;
        }
        if (!same_overflow_etag(first_overflow, last, value)) {
          return reject_etag(parse_error::bad_etag);
        }
        if (esink.fn != nullptr && meta.etag_match != etag_match_state::matched) {
          _sink_ec = deliver_etag(esink, value);
          if (_sink_ec) { return reject_etag(parse_error::sink_failed); }
        }
        return true;
      }

      _flags |= f_etag;
      meta.etag_present = true;

      if (!_opts.expected_etag.empty()) {
        meta.etag_match =
          (value == _opts.expected_etag) ? etag_match_state::matched : etag_match_state::mismatched;
      }

      if (esink.fn != nullptr) {
        _sink_ec = deliver_etag(esink, value);
        if (_sink_ec) {
          meta.etag_present = false;
          meta.etag_match   = etag_match_state::unchecked;
          _error            = parse_error::sink_failed;
          return false;
        }
      }

      if (value.size() <= meta.etag.capacity()) {
        meta.etag.assign(value);
      } else if (_opts.expected_etag.empty() && esink.fn == nullptr) {
        // Never silently truncate ETag when neither in-place expected_etag comparison nor an
        // untruncated on_etag callback is configured.
        meta.etag_present = false;
        meta.etag_match   = etag_match_state::unchecked;
        _error            = parse_error::header_limit;
        return false;
      } else {
        // Leave inline etag empty and marked truncated so callers cannot accidentally consume a
        // truncated prefix missing its closing quote (or overwrite an overflowed earlier ETag).
        meta.etag.clear();
        meta.etag.truncated   = true;
        meta.truncated_fields = true;
      }
      return true;
    }

    case known_field::x_amz_request_id: capture(meta.request_id, value, meta); return true;
    case known_field::x_amz_id_2: capture(meta.amz_id_2, value, meta); return true;
    case known_field::date: capture(meta.date, value, meta); return true;

    case known_field::x_amz_retry_after: {
      std::uint64_t ms = 0;
      if (codec_detail::parse_dec(value, ms)) {
        meta.retry_after_ms      = static_cast<std::uint32_t>(std::min(ms, max_retry_after_ms));
        meta.retry_after_present = true;
        _flags |= f_amz_retry_after;
      }
      return true;
    }
    case known_field::retry_after: {
      // delta-seconds only; an HTTP-date is ignored. x-amz-retry-after (ms) takes precedence.
      std::uint64_t s = 0;
      if ((_flags & f_amz_retry_after) == 0 && codec_detail::parse_dec(value, s)) {
        std::uint64_t const ms   = s > max_retry_after_ms / 1000 ? max_retry_after_ms : s * 1000;
        meta.retry_after_ms      = static_cast<std::uint32_t>(ms);
        meta.retry_after_present = true;
      }
      return true;
    }

    case known_field::content_type:
    case known_field::last_modified:
    case known_field::unknown: return true;  // reported through on_unknown_field by the caller
  }
  return true;
}

// Beast `finish_header` (response) plus `keep_alive()`. @return true for a skipped interim head.
bool response_parser::finish_header(response_meta& meta) noexcept
{
  unsigned const st = meta.status;
  if (is_interim_status(meta.status)) {
    // 1xx other than 101 is an interim response: skip it and parse the final head that follows
    // in the same buffer (Beast completes the parser here and needs a new one).
    if (st == 100) { _continue_received = true; }
    if (_interim != std::numeric_limits<std::uint16_t>::max()) { ++_interim; }
    _state          = state::start_line;
    _flags          = 0;
    _content_length = 0;
    return true;
  }
  if (!_opts.expected_etag.empty() && !meta.etag_present) {
    meta.etag_match = etag_match_state::missing;
  }
  bool const http11 = (_flags & f_http11) != 0;
  if (_opts.head_request || st / 100 == 1 || st == 204 || st == 304) {
    _framing   = framing::none;  // Content-Length may be present but there is no body
    _remaining = 0;
  } else if ((_flags & f_content_length) != 0) {
    _framing   = framing::length;
    _remaining = _content_length;
  } else if ((_flags & f_chunked) != 0) {
    _framing   = framing::chunked;
    _remaining = unknown_length;
  } else {
    _framing   = framing::until_eof;  // includes Transfer-Encoding without final `chunked`
    _remaining = unknown_length;
  }
  bool keep_alive = (_flags & f_close) == 0 && (http11 || (_flags & f_keep_alive) != 0);
  if (_framing == framing::until_eof || st == 101) { keep_alive = false; }

  meta.keep_alive = keep_alive;
  meta.body       = _framing;
  if ((_flags & f_content_length) != 0) { meta.content_length = _content_length; }
  _state = (_framing == framing::none || (_framing == framing::length && _remaining == 0))
             ? state::done
             : state::body;
  return false;
}

std::uint64_t response_parser::body_remaining() const noexcept
{
  if (_state != state::body) return 0;
  return _framing == framing::length ? _remaining : unknown_length;
}

void response_parser::consume_direct(std::uint64_t n) noexcept
{
  if (_state != state::body || _framing != framing::length) return;
  _remaining -= std::min(n, _remaining);
  if (_remaining == 0) { _state = state::done; }
}

}  // namespace kvikio::experimental::detail::http
