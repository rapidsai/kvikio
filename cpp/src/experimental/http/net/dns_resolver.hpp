/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file dns_resolver.hpp
 * @brief Context-wide asynchronous DNS resolver shared by all HTTP reactors.
 *
 * One background thread per `shared_services` / `IoContext` (explicitly started in the
 * constructor; startup failures propagate immediately) refreshes a fixed-capacity table of
 * 256 `(host, port)` endpoints via `getaddrinfo(3)` and publishes immutable `address_list`
 * snapshots via `std::atomic<std::shared_ptr<...>>`. Reactor threads call `pick()` lock-free
 * with zero allocations and never block on DNS.
 *
 * Exceeding the 256-entry table fails immediately with non-retriable `errc::dns_table_full`
 * without disturbing already-interned endpoints.
 */

#include <sys/socket.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

#include "experimental/http/net/common.hpp"

namespace kvikio::experimental::detail::net {

/// Immutable snapshot of resolved socket addresses for one `(host, port)` endpoint.
struct address_list {
  std::vector<sockaddr_storage> addrs;
  std::uint64_t resolved_at_ns{0};  ///< CLOCK_MONOTONIC timestamp of the last resolution
  int last_error{0};                ///< 0 on success, else EAI_* / positive errno
};

/// Parse an IPv4 or IPv6 literal (`[::1]` or `::1`) into `out` with @p port (host byte order).
[[nodiscard]] bool parse_ip_literal(std::string_view host,
                                    std::uint16_t port,
                                    sockaddr_storage& out,
                                    socklen_t& out_len) noexcept;

/// Return `sizeof(sockaddr_in)` / `sizeof(sockaddr_in6)` for `AF_INET` / `AF_INET6`, else 0.
[[nodiscard]] socklen_t sockaddr_length(sockaddr_storage const& a) noexcept;

/// Compare two `sockaddr_storage` values by family, port, and IP bytes (ignoring scope/flow).
[[nodiscard]] bool same_address(sockaddr_storage const& a, sockaddr_storage const& b) noexcept;

/// Format @p a as `"a.b.c.d:port"` or `"[v6]:port"`.
[[nodiscard]] std::string format_address(sockaddr_storage const& a);

class dns_resolver {
 public:
  static constexpr std::size_t max_hosts = 256;
  static constexpr std::uint32_t invalid = ~std::uint32_t{0};

  enum class status : std::uint8_t {
    ok,       ///< address copied to output
    pending,  ///< first resolution still in flight; poll again shortly
    failed,   ///< last resolution failed and no cached addresses remain
  };

  /// Pluggable lookup function (defaults to `getaddrinfo(3)` when null).
  /// Returns 0 on success (appending addresses into `out`), or non-zero error code.
  using lookup_fn = int (*)(void* ctx,
                            char const* host,
                            std::uint16_t port,
                            std::vector<sockaddr_storage>& out);

  struct options {
    std::chrono::milliseconds ttl{60'000};         ///< cache TTL before background refresh
    std::chrono::milliseconds min_retry{500};      ///< initial backoff after failed lookup
    std::chrono::milliseconds max_retry{30'000};   ///< capped backoff after repeated failures
    std::chrono::milliseconds idle_stop{300'000};  ///< stop refreshing idle endpoints after this
    bool accumulate{false};                        ///< retain previously seen IPs across refreshes
    std::size_t max_addresses{64};                 ///< cap on retained addresses per endpoint
    std::chrono::milliseconds accum_max_age{600'000};  ///< expire accumulated IPs unseen this long
    lookup_fn lookup{nullptr};
    void* lookup_ctx{nullptr};
  };

  /// Construct and explicitly start the background resolver thread.
  /// @throws std::system_error if starting the resolver thread fails; std::bad_alloc on OOM.
  explicit dns_resolver(options opts);
  dns_resolver() : dns_resolver(options{}) {}
  ~dns_resolver();

  dns_resolver(dns_resolver const&)            = delete;
  dns_resolver& operator=(dns_resolver const&) = delete;

  /// Intern `(host, port)` into the fixed 256-entry table and schedule initial resolution.
  /// Existing endpoints succeed even when the table is full.
  /// On table exhaustion returns `invalid` with `ec = errc::dns_table_full` (non-retriable).
  [[nodiscard]] std::uint32_t intern(std::string_view host,
                                     std::uint16_t port,
                                     std::error_code& ec) noexcept;

  /// Convenience overload ignoring the error code.
  [[nodiscard]] std::uint32_t intern(std::string_view host, std::uint16_t port) noexcept
  {
    std::error_code ec;
    return intern(host, port, ec);
  }

  /// Lock-free, allocation-free round-robin address selection for reactor threads.
  [[nodiscard]] status pick(std::uint32_t handle,
                            sockaddr_storage& out,
                            socklen_t& out_len,
                            std::uint64_t now_ns) noexcept;

  /// Temporarily deprioritize @p addr for @p duration after a connect failure.
  void bench(std::uint32_t handle,
             sockaddr_storage const& addr,
             std::chrono::milliseconds duration,
             std::uint64_t now_ns) noexcept;

  /// Current number of cached addresses for @p handle (0 if invalid / pending / failed).
  [[nodiscard]] std::size_t address_count(std::uint32_t handle) const noexcept;

  [[nodiscard]] std::uint64_t lookups() const noexcept
  {
    return _lookups.load(std::memory_order_relaxed);
  }
  [[nodiscard]] std::uint64_t failures() const noexcept
  {
    return _failures.load(std::memory_order_relaxed);
  }
  [[nodiscard]] bool thread_started() const noexcept
  {
    return _started.load(std::memory_order_acquire);
  }

  /// TESTING ONLY: make the next @p count resolver thread starts throw `std::system_error(EAGAIN)`.
  static void fail_thread_starts_for_testing(unsigned count) noexcept;

 private:
  struct bench_slot {
    std::atomic<std::uint64_t> key{0};
    std::atomic<std::uint64_t> until_ns{0};
  };

  struct accum_addr {
    sockaddr_storage addr{};
    std::uint64_t last_seen_ns{0};
  };

  struct entry {
    std::string host;
    std::uint16_t port{0};
    std::atomic<std::shared_ptr<address_list const>> current{nullptr};
    std::atomic<std::uint64_t> cursor{0};
    std::atomic<std::uint64_t> last_pick_ns{0};
    std::atomic<bool> refresh{false};
    std::array<bench_slot, 32> bench{};
    // Owned exclusively by the resolver thread (protected by `_m` when read/updated):
    std::vector<accum_addr> accum;
    std::uint64_t next_retry_ns{0};
    std::uint32_t consecutive_failures{0};
  };

  [[nodiscard]] bool benched(entry const& e,
                             sockaddr_storage const& a,
                             std::uint64_t now_ns) const noexcept;
  [[nodiscard]] std::uint64_t due_ns(entry const& e, std::uint64_t now) const noexcept;
  void resolve(std::uint32_t handle) noexcept;
  void run() noexcept;

  options _opts;
  std::unique_ptr<entry[]> _entries;
  std::atomic<std::uint32_t> _count{0};
  std::mutex _m;
  std::condition_variable _cv;
  bool _stop{false};
  bool _kick{false};
  std::atomic<bool> _started{false};
  std::atomic<std::uint64_t> _lookups{0};
  std::atomic<std::uint64_t> _failures{0};
  std::thread _thread;  // declared last; joined explicitly in ~dns_resolver()
};

using dns_options = dns_resolver::options;

}  // namespace kvikio::experimental::detail::net
