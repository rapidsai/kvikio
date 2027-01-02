/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "experimental/http/net/dns_resolver.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <limits>
#include <memory>
#include <new>
#include <system_error>

namespace kvikio::experimental::detail::net {

namespace {

std::atomic<unsigned> g_fail_thread_starts{0};

[[nodiscard]] bool take_injected_start_failure() noexcept
{
  unsigned cur = g_fail_thread_starts.load(std::memory_order_relaxed);
  while (cur != 0) {
    if (g_fail_thread_starts.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
      return true;
    }
  }
  return false;
}

constexpr std::uint64_t k_refresh_poll_ns = 100'000'000ULL;

[[nodiscard]] std::uint64_t mono_ns() noexcept
{
  timespec ts{};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1'000'000'000ULL +
         static_cast<std::uint64_t>(ts.tv_nsec);
}

[[nodiscard]] std::uint64_t ms_to_ns(std::chrono::milliseconds d) noexcept
{
  if (d.count() <= 0) { return 0; }
  constexpr auto max_ms = std::numeric_limits<std::uint64_t>::max() / 1'000'000ULL;
  auto const count      = static_cast<std::uint64_t>(d.count());
  return count >= max_ms ? std::numeric_limits<std::uint64_t>::max() : count * 1'000'000ULL;
}

[[nodiscard]] std::uint64_t saturating_add(std::uint64_t a, std::uint64_t b) noexcept
{
  return a > std::numeric_limits<std::uint64_t>::max() - b
           ? std::numeric_limits<std::uint64_t>::max()
           : a + b;
}

/// FNV-1a 64-bit hash over family + port + IP bytes (never 0, since 0 marks an empty bench slot).
[[nodiscard]] std::uint64_t addr_key(sockaddr_storage const& a) noexcept
{
  std::uint64_t h = 14695981039346656037ULL;
  auto mix        = [&](void const* p, std::size_t n) {
    auto const* bytes = static_cast<unsigned char const*>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h ^= bytes[i];
      h *= 1099511628211ULL;
    }
  };
  mix(&a.ss_family, sizeof(a.ss_family));
  if (a.ss_family == AF_INET) {
    auto const& v4 = *reinterpret_cast<sockaddr_in const*>(&a);
    mix(&v4.sin_port, sizeof(v4.sin_port));
    mix(&v4.sin_addr, sizeof(v4.sin_addr));
  } else if (a.ss_family == AF_INET6) {
    auto const& v6 = *reinterpret_cast<sockaddr_in6 const*>(&a);
    mix(&v6.sin6_port, sizeof(v6.sin6_port));
    mix(&v6.sin6_addr, sizeof(v6.sin6_addr));
  }
  return h == 0 ? 1ULL : h;
}

int default_lookup(void* /*ctx*/,
                   char const* host,
                   std::uint16_t port,
                   std::vector<sockaddr_storage>& out)
{
  addrinfo hints{};
  hints.ai_family   = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags    = AI_ADDRCONFIG;

  char svc[16];
  std::snprintf(svc, sizeof(svc), "%u", static_cast<unsigned>(port));

  addrinfo* res = nullptr;
  int const rc  = ::getaddrinfo(host, svc, &hints, &res);
  if (rc != 0) { return rc; }
  std::unique_ptr<addrinfo, decltype(&::freeaddrinfo)> const res_guard{res, &::freeaddrinfo};

  for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
    if (cur->ai_family != AF_INET && cur->ai_family != AF_INET6) { continue; }
    if (cur->ai_addrlen > sizeof(sockaddr_storage)) { continue; }
    sockaddr_storage ss{};
    std::memcpy(&ss, cur->ai_addr, cur->ai_addrlen);
    out.push_back(ss);
  }
  return 0;
}

}  // namespace

bool parse_ip_literal(std::string_view host,
                      std::uint16_t port,
                      sockaddr_storage& out,
                      socklen_t& out_len) noexcept
{
  if (host.empty() || host.find('\0') != std::string_view::npos) { return false; }
  bool const bracketed = host.front() == '[';
  if (bracketed) {
    if (host.size() < 3 || host.back() != ']') { return false; }
    host.remove_prefix(1);
    host.remove_suffix(1);
  } else if (host.back() == ']') {
    return false;
  }
  if (host.empty() || host.size() >= INET6_ADDRSTRLEN) { return false; }

  char buf[INET6_ADDRSTRLEN];
  std::memcpy(buf, host.data(), host.size());
  buf[host.size()] = '\0';

  if (!bracketed) {
    in_addr v4{};
    if (::inet_pton(AF_INET, buf, &v4) == 1) {
      out            = sockaddr_storage{};
      auto& sin      = *reinterpret_cast<sockaddr_in*>(&out);
      sin.sin_family = AF_INET;
      sin.sin_port   = htons(port);
      sin.sin_addr   = v4;
      out_len        = sizeof(sockaddr_in);
      return true;
    }
  }
  in6_addr v6{};
  if (::inet_pton(AF_INET6, buf, &v6) == 1) {
    out              = sockaddr_storage{};
    auto& sin6       = *reinterpret_cast<sockaddr_in6*>(&out);
    sin6.sin6_family = AF_INET6;
    sin6.sin6_port   = htons(port);
    sin6.sin6_addr   = v6;
    out_len          = sizeof(sockaddr_in6);
    return true;
  }
  return false;
}

socklen_t sockaddr_length(sockaddr_storage const& a) noexcept
{
  if (a.ss_family == AF_INET) { return sizeof(sockaddr_in); }
  if (a.ss_family == AF_INET6) { return sizeof(sockaddr_in6); }
  return 0;
}

bool same_address(sockaddr_storage const& a, sockaddr_storage const& b) noexcept
{
  if (a.ss_family != b.ss_family) { return false; }
  if (a.ss_family == AF_INET) {
    auto const& x = *reinterpret_cast<sockaddr_in const*>(&a);
    auto const& y = *reinterpret_cast<sockaddr_in const*>(&b);
    return x.sin_port == y.sin_port && x.sin_addr.s_addr == y.sin_addr.s_addr;
  }
  if (a.ss_family == AF_INET6) {
    auto const& x = *reinterpret_cast<sockaddr_in6 const*>(&a);
    auto const& y = *reinterpret_cast<sockaddr_in6 const*>(&b);
    return x.sin6_port == y.sin6_port &&
           std::memcmp(&x.sin6_addr, &y.sin6_addr, sizeof(in6_addr)) == 0;
  }
  return false;
}

std::string format_address(sockaddr_storage const& a)
{
  char ip[INET6_ADDRSTRLEN]{};
  if (a.ss_family == AF_INET) {
    auto const& v4 = *reinterpret_cast<sockaddr_in const*>(&a);
    ::inet_ntop(AF_INET, &v4.sin_addr, ip, sizeof(ip));
    return std::string(ip) + ":" + std::to_string(ntohs(v4.sin_port));
  }
  if (a.ss_family == AF_INET6) {
    auto const& v6 = *reinterpret_cast<sockaddr_in6 const*>(&a);
    ::inet_ntop(AF_INET6, &v6.sin6_addr, ip, sizeof(ip));
    return "[" + std::string(ip) + "]:" + std::to_string(ntohs(v6.sin6_port));
  }
  return "<unknown>";
}

void dns_resolver::fail_thread_starts_for_testing(unsigned count) noexcept
{
  g_fail_thread_starts.store(count, std::memory_order_release);
}

dns_resolver::dns_resolver(options opts)
  : _opts(opts), _entries(std::make_unique<entry[]>(max_hosts))
{
  if (_opts.lookup == nullptr) { _opts.lookup = &default_lookup; }
  if (_opts.max_addresses == 0) { _opts.max_addresses = 1; }
  if (take_injected_start_failure()) {
    throw std::system_error(
      EAGAIN, std::generic_category(), "dns_resolver: failed to start resolver thread");
  }
  // Start the background thread explicitly at construction; any failure propagates immediately
  // and cleanly unwinds `_entries`. Nothing after this line may throw.
  _thread = std::thread([this] { run(); });
  _started.store(true, std::memory_order_release);
}

dns_resolver::~dns_resolver()
{
  {
    std::lock_guard<std::mutex> const g(_m);
    _stop = true;
    _kick = true;
  }
  _cv.notify_all();
  if (_thread.joinable()) { _thread.join(); }
  std::uint32_t const n = _count.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0; i < n; ++i) {
    _entries[i].current.store(nullptr, std::memory_order_relaxed);
  }
}

std::uint32_t dns_resolver::intern(std::string_view host,
                                   std::uint16_t port,
                                   std::error_code& ec) noexcept
{
  if (host.empty() || host.find('\0') != std::string_view::npos) {
    ec = make_error_code(errc::invalid_argument);
    return invalid;
  }
  std::lock_guard<std::mutex> const g(_m);
  std::uint32_t const n = _count.load(std::memory_order_relaxed);
  for (std::uint32_t i = 0; i < n; ++i) {
    if (_entries[i].port == port && _entries[i].host == host) {
      ec.clear();
      return i;
    }
  }
  if (n >= max_hosts) {
    ec = make_error_code(errc::dns_table_full);
    return invalid;
  }
  entry& e = _entries[n];
  try {
    e.host.assign(host);
  } catch (...) {
    e.host.clear();
    ec = std::make_error_code(std::errc::not_enough_memory);
    return invalid;
  }
  e.port = port;
  e.refresh.store(true, std::memory_order_relaxed);
  _count.store(n + 1, std::memory_order_release);
  _kick = true;
  _cv.notify_one();
  ec.clear();
  return n;
}

dns_resolver::status dns_resolver::pick(std::uint32_t handle,
                                        sockaddr_storage& out,
                                        socklen_t& out_len,
                                        std::uint64_t now_ns) noexcept
{
  if (handle >= _count.load(std::memory_order_acquire)) { return status::failed; }
  entry& e = _entries[handle];
  e.last_pick_ns.store(now_ns, std::memory_order_relaxed);
  auto const list = e.current.load(std::memory_order_acquire);
  if (!list) { return status::pending; }
  if (list->addrs.empty()) { return status::failed; }
  if (now_ns > list->resolved_at_ns && now_ns - list->resolved_at_ns > ms_to_ns(_opts.ttl)) {
    e.refresh.store(true, std::memory_order_relaxed);
  }

  std::size_t const m     = list->addrs.size();
  std::uint64_t const beg = e.cursor.fetch_add(1, std::memory_order_relaxed);
  // First pass: pick the next unbenched address.
  for (std::size_t k = 0; k < m; ++k) {
    auto const& cand = list->addrs[(beg + k) % m];
    if (!benched(e, cand, now_ns)) {
      out     = cand;
      out_len = sockaddr_length(cand);
      return status::ok;
    }
  }
  // Keep round-robin progress while asking the resolver for a replacement.
  e.refresh.store(true, std::memory_order_relaxed);
  out     = list->addrs[beg % m];
  out_len = sockaddr_length(out);
  return status::ok;
}

void dns_resolver::bench(std::uint32_t handle,
                         sockaddr_storage const& addr,
                         std::chrono::milliseconds duration,
                         std::uint64_t now_ns) noexcept
{
  if (handle >= _count.load(std::memory_order_acquire)) { return; }
  entry& e                = _entries[handle];
  std::uint64_t const key = addr_key(addr);
  std::uint64_t const end = saturating_add(now_ns, ms_to_ns(duration));
  bench_slot* victim      = e.bench.data();
  for (auto& s : e.bench) {
    std::uint64_t const k = s.key.load(std::memory_order_relaxed);
    if (k == key || k == 0) {
      victim = &s;
      break;
    }
    if (s.until_ns.load(std::memory_order_relaxed) <
        victim->until_ns.load(std::memory_order_relaxed)) {
      victim = &s;
    }
  }
  victim->until_ns.store(end, std::memory_order_relaxed);
  victim->key.store(key, std::memory_order_release);
}

std::size_t dns_resolver::address_count(std::uint32_t handle) const noexcept
{
  if (handle >= _count.load(std::memory_order_acquire)) { return 0; }
  auto const list = _entries[handle].current.load(std::memory_order_acquire);
  return list ? list->addrs.size() : 0;
}

bool dns_resolver::benched(entry const& e,
                           sockaddr_storage const& a,
                           std::uint64_t now_ns) const noexcept
{
  std::uint64_t const key = addr_key(a);
  for (auto const& s : e.bench) {
    if (s.key.load(std::memory_order_acquire) == key) {
      return s.until_ns.load(std::memory_order_relaxed) > now_ns;
    }
  }
  return false;
}

std::uint64_t dns_resolver::due_ns(entry const& e, std::uint64_t now) const noexcept
{
  if (e.consecutive_failures > 0) { return e.next_retry_ns; }
  auto const list = e.current.load(std::memory_order_relaxed);
  if (!list) { return e.next_retry_ns != 0 ? e.next_retry_ns : now; }
  if (e.refresh.load(std::memory_order_relaxed)) {
    // Coalesce repeated picks of an all-benched pool, even while the lookup is in flight.
    return saturating_add(list->resolved_at_ns, std::min(k_refresh_poll_ns, ms_to_ns(_opts.ttl)));
  }

  std::uint64_t const last_pick = e.last_pick_ns.load(std::memory_order_relaxed);
  std::uint64_t const idle_ns   = ms_to_ns(_opts.idle_stop);
  if (idle_ns > 0 && now > last_pick && (now - last_pick) > idle_ns &&
      last_pick < list->resolved_at_ns) {
    return std::numeric_limits<std::uint64_t>::max();
  }
  auto const ttl_ns                  = ms_to_ns(_opts.ttl);
  std::uint64_t const refresh_period = ttl_ns - ttl_ns / 4;
  return saturating_add(list->resolved_at_ns, refresh_period);
}

void dns_resolver::resolve(std::uint32_t handle) noexcept
{
  entry& e = _entries[handle];
  e.refresh.store(false, std::memory_order_relaxed);

  std::vector<sockaddr_storage> found;
  int rc = EAI_FAIL;
  try {
    rc = _opts.lookup(_opts.lookup_ctx, e.host.c_str(), e.port, found);
  } catch (...) {
    rc = EAI_MEMORY;
  }
  _lookups.fetch_add(1, std::memory_order_relaxed);
  std::uint64_t const now = mono_ns();

  std::lock_guard<std::mutex> const g(_m);
  try {
    if (rc == 0) {
      // Drop any malformed addresses returned by a custom lookup function.
      std::erase_if(found, [](sockaddr_storage const& a) { return sockaddr_length(a) == 0; });
    }
    if (rc == 0 && !found.empty()) {
      e.consecutive_failures = 0;
      e.next_retry_ns        = 0;

      auto next            = std::make_shared<address_list>();
      next->resolved_at_ns = now;
      next->last_error     = 0;

      if (_opts.accumulate) {
        std::uint64_t const max_age = ms_to_ns(_opts.accum_max_age);
        std::erase_if(e.accum, [&](accum_addr const& x) {
          return now > x.last_seen_ns && (now - x.last_seen_ns) > max_age;
        });
        for (auto const& a : found) {
          auto it = std::find_if(e.accum.begin(), e.accum.end(), [&](accum_addr const& x) {
            return same_address(x.addr, a);
          });
          if (it != e.accum.end()) {
            it->last_seen_ns = now;
          } else {
            e.accum.push_back(accum_addr{a, now});
          }
        }
        if (e.accum.size() > _opts.max_addresses) {
          std::sort(e.accum.begin(), e.accum.end(), [](accum_addr const& x, accum_addr const& y) {
            return x.last_seen_ns > y.last_seen_ns;
          });
          e.accum.resize(_opts.max_addresses);
        }
        next->addrs.reserve(e.accum.size());
        for (auto const& x : e.accum) {
          next->addrs.push_back(x.addr);
        }
      } else {
        e.accum.clear();
        next->addrs.reserve(std::min(found.size(), _opts.max_addresses));
        for (auto const& a : found) {
          if (next->addrs.size() >= _opts.max_addresses) { break; }
          auto it = std::find_if(next->addrs.begin(),
                                 next->addrs.end(),
                                 [&](sockaddr_storage const& x) { return same_address(x, a); });
          if (it == next->addrs.end()) { next->addrs.push_back(a); }
        }
      }
      e.current.store(std::move(next), std::memory_order_release);
      return;
    }

    // Lookup failed or returned zero valid addresses: keep any existing cached snapshot alive
    // while scheduling exponential backoff retry.
    _failures.fetch_add(1, std::memory_order_relaxed);
    ++e.consecutive_failures;
    std::uint64_t const min_ns = std::max<std::uint64_t>(ms_to_ns(_opts.min_retry), 1'000'000ULL);
    std::uint64_t const max_ns = std::max(min_ns, ms_to_ns(_opts.max_retry));
    std::uint32_t const shift  = std::min<std::uint32_t>(e.consecutive_failures - 1, 20U);
    std::uint64_t backoff      = min_ns;
    for (std::uint32_t s = 0; s < shift; ++s) {
      if (backoff >= max_ns / 2) {
        backoff = max_ns;
        break;
      }
      backoff *= 2;
    }
    e.next_retry_ns = saturating_add(now, std::min(backoff, max_ns));

    if (!e.current.load(std::memory_order_relaxed)) {
      auto failed            = std::make_shared<address_list>();
      failed->resolved_at_ns = now;
      failed->last_error     = rc != 0 ? rc : EAI_NONAME;
      e.current.store(std::move(failed), std::memory_order_release);
    }
  } catch (...) {
    // OOM while publishing snapshot: keep prior snapshot (if any) intact and schedule a retry.
    _failures.fetch_add(1, std::memory_order_relaxed);
    ++e.consecutive_failures;
    std::uint64_t const min_ns = std::max<std::uint64_t>(ms_to_ns(_opts.min_retry), 1'000'000ULL);
    e.next_retry_ns            = saturating_add(now, min_ns);
  }
}

void dns_resolver::run() noexcept
{
  std::array<std::uint32_t, max_hosts> work{};
  for (;;) {
    std::size_t work_n = 0;
    {
      std::unique_lock<std::mutex> lk(_m);
      for (;;) {
        if (_stop) { return; }
        _kick                   = false;
        std::uint64_t const now = mono_ns();
        std::uint64_t earliest  = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t const n   = _count.load(std::memory_order_relaxed);
        work_n                  = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
          std::uint64_t const d = due_ns(_entries[i], now);
          if (d <= now) {
            work[work_n++] = i;
          } else if (d < earliest) {
            earliest = d;
          }
        }
        if (work_n > 0) { break; }
        if (n == 0) {
          _cv.wait(lk, [this] { return _stop || _kick; });
        } else {
          // pick() posts refresh hints without taking the resolver mutex or notifying the CV.
          // Bound the time to notice one even if the next TTL is minutes away.
          auto const wait_ns = std::min(earliest - now, k_refresh_poll_ns);
          _cv.wait_for(lk, std::chrono::nanoseconds(wait_ns), [this] { return _stop || _kick; });
        }
      }
    }
    for (std::size_t k = 0; k < work_n; ++k) {
      if ([&] {
            std::lock_guard<std::mutex> const g(_m);
            return _stop;
          }()) {
        return;
      }
      resolve(work[k]);
    }
  }
}

}  // namespace kvikio::experimental::detail::net
