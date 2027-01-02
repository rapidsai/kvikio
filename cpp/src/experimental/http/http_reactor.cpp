/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <pthread.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <sys/timerfd.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <cuda.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/logger.hpp>
#include <kvikio/shim/cuda.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/http/errc.hpp"
#include "experimental/http/header_validation.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/http_reactor.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/net/uring_transport.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/http/uri_parser.hpp"
#include "experimental/io_uring/dynamic_staging.hpp"
#include "experimental/io_uring/gpu_staging_planner.hpp"
#include "experimental/io_uring/worker_cuda_context.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail::http {

namespace {

using clock_type = std::chrono::steady_clock;

/// Maximum consecutive HIGH-priority data expansions before yielding one slot to waiting LOW data.
constexpr std::size_t high_priority_burst_limit = 8;

/// RAII POSIX file descriptor wrapper.
class OwnedFd {
 public:
  OwnedFd() noexcept = default;
  explicit OwnedFd(int fd) noexcept : _fd{fd} {}
  ~OwnedFd() noexcept { reset(); }

  OwnedFd(OwnedFd const&)            = delete;
  OwnedFd& operator=(OwnedFd const&) = delete;

  OwnedFd(OwnedFd&& other) noexcept : _fd{std::exchange(other._fd, -1)} {}
  OwnedFd& operator=(OwnedFd&& other) noexcept
  {
    if (this != &other) {
      reset();
      _fd = std::exchange(other._fd, -1);
    }
    return *this;
  }

  void reset(int fd = -1) noexcept
  {
    if (_fd >= 0) { ::close(_fd); }
    _fd = fd;
  }

  [[nodiscard]] int get() const noexcept { return _fd; }
  [[nodiscard]] explicit operator bool() const noexcept { return _fd >= 0; }

 private:
  int _fd{-1};
};

void drain_event_or_timer_fd(int fd) noexcept
{
  std::uint64_t val = 0;
  while (::read(fd, &val, sizeof(val)) > 0) {}
}

#if defined(SYS_epoll_pwait2)
inline constexpr long k_sys_epoll_pwait2 = SYS_epoll_pwait2;
#elif defined(__NR_epoll_pwait2)
inline constexpr long k_sys_epoll_pwait2 = __NR_epoll_pwait2;
#elif defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__) || defined(__i386__) || \
                             defined(__powerpc__) || defined(__s390x__) || defined(__riscv))
inline constexpr long k_sys_epoll_pwait2 = 441L;
#else
inline constexpr long k_sys_epoll_pwait2 = -1L;
#endif

std::atomic<EpollPwait2Observer> g_epoll_pwait2_observer{nullptr};
std::atomic<UringWaitObserver> g_uring_wait_observer{nullptr};
std::atomic<bool> g_disable_staging_hard_cap_for_testing{false};
std::atomic<TransportTestHook> g_transport_test_hook{nullptr};
std::atomic<IntakeObserver> g_intake_observer{nullptr};

inline void record_intake_observer(std::size_t lock_held_steps, std::size_t private_visits) noexcept
{
  if (auto const obs = g_intake_observer.load(std::memory_order_acquire); obs != nullptr) {
    obs(lock_held_steps, private_visits);
  }
}

constexpr std::uint32_t k_http_flag_heap_owned = 1U << 0;
constexpr std::uint32_t k_http_flag_started    = 1U << 1;

inline void set_http_node_flags(RequestNode* node, bool heap_owned) noexcept
{
  node->worker_credits = heap_owned ? k_http_flag_heap_owned : 0U;
}

[[nodiscard]] inline bool http_node_heap_owned(RequestNode const* node) noexcept
{
  return (node->worker_credits & k_http_flag_heap_owned) != 0U;
}

[[nodiscard]] inline bool http_node_started(RequestNode const* node) noexcept
{
  return (node->worker_credits & k_http_flag_started) != 0U;
}

inline void mark_http_node_started(RequestNode* node) noexcept
{
  node->worker_credits |= k_http_flag_started;
}

[[nodiscard]] int epoll_wait_precise(int epfd,
                                     std::span<epoll_event> events,
                                     timespec const* timeout) noexcept
{
  if constexpr (k_sys_epoll_pwait2 >= 0L) {
    static std::atomic<bool> unsupported{false};
    if (!unsupported.load(std::memory_order_relaxed)) {
      auto const n          = ::syscall(k_sys_epoll_pwait2,
                               epfd,
                               events.data(),
                               static_cast<int>(events.size()),
                               timeout,
                               nullptr,
                               std::size_t{0});
      int const saved_errno = (n < 0) ? errno : 0;
      if (n >= 0 || saved_errno != ENOSYS) {
        if (auto const obs = g_epoll_pwait2_observer.load(std::memory_order_acquire);
            obs != nullptr) {
          obs(timeout, static_cast<int>(n), saved_errno);
        }
        if (n < 0) { errno = saved_errno; }
        return static_cast<int>(n);
      }
      unsupported.store(true, std::memory_order_relaxed);
    }
  }
  int ms = -1;
  if (timeout != nullptr) {
    constexpr std::int64_t k_max_sec =
      static_cast<std::int64_t>(std::numeric_limits<int>::max()) / 1'000LL;
    auto const sec = std::max<std::int64_t>(0, static_cast<std::int64_t>(timeout->tv_sec));
    if (sec >= k_max_sec) {
      ms = std::numeric_limits<int>::max();
    } else {
      auto const nsec =
        std::clamp<std::int64_t>(static_cast<std::int64_t>(timeout->tv_nsec), 0LL, 999'999'999LL);
      auto const total_ms = sec * 1'000LL + (nsec + 999'999LL) / 1'000'000LL;
      ms = static_cast<int>(std::min<std::int64_t>(total_ms, std::numeric_limits<int>::max()));
    }
  }
  return ::epoll_pwait(epfd, events.data(), static_cast<int>(events.size()), ms, nullptr);
}

[[nodiscard]] std::size_t blocks_needed(std::size_t bytes, std::size_t block_bytes) noexcept
{
  if (bytes == 0U || block_bytes == 0U) { return 0U; }
  return 1U + (bytes - 1U) / block_bytes;
}

[[nodiscard]] std::exception_ptr make_cuda_error(CUresult code, std::string_view context) noexcept
{
  try {
    return std::make_exception_ptr(CudaError(code, context));
  } catch (...) {
    return std::current_exception();
  }
}

[[nodiscard]] std::exception_ptr make_invalid_arg_error(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(std::invalid_argument(what));
  } catch (...) {
    return std::current_exception();
  }
}

[[nodiscard]] bool is_cancelable_local_ec(std::error_code ec) noexcept
{
  // A socket CQE carrying ETIMEDOUT is an independent OS error, unlike our watchdogs.
  return ec == make_error_code(errc::request_timeout) ||
         ec == make_error_code(errc::connect_timeout) ||
         ec == make_error_code(errc::stale_connection);
}

[[nodiscard]] std::error_code independent_error(net::exchange_result const& r) noexcept
{
  if (r.ec != make_error_code(errc::stale_connection)) {
    return is_cancelable_local_ec(r.ec) ? std::error_code{} : r.ec;
  }
  if (r.stale_cause && r.stale_cause.category() == std::system_category() &&
      r.stale_cause.value() != ECANCELED) {
    return r.stale_cause;
  }
  return {};
}

[[nodiscard]] bool next_slice_needs_staging(RequestNode const* node) noexcept
{
  if (node == nullptr || node->empty()) { return false; }
  auto const& slice = node->slices()[node->slice_index];
  return slice.device_buffer != nullptr && slice.host_buffer == nullptr &&
         slice.host_chunks.empty();
}

[[nodiscard]] std::chrono::seconds presign_ttl(HttpOptions const& cfg) noexcept
{
  if (cfg.request_timeout_s <= 0) { return std::chrono::seconds{300}; }
  long const clamped =
    std::min<long>(cfg.request_timeout_s, std::numeric_limits<long>::max() - 60L);
  return std::chrono::seconds{clamped + 60L};
}

[[nodiscard]] std::chrono::milliseconds control_timeout(HttpOptions const& cfg) noexcept
{
  if (cfg.request_timeout_s <= 0) { return std::chrono::milliseconds{0}; }
  auto const clamped_s =
    std::min<long>(cfg.request_timeout_s, std::numeric_limits<std::int64_t>::max() / 1000LL);
  return std::chrono::milliseconds{static_cast<std::int64_t>(clamped_s) * 1000LL};
}

[[nodiscard]] std::chrono::milliseconds compute_backoff(std::size_t attempt,
                                                        response_meta const& meta,
                                                        HttpOptions const& cfg) noexcept
{
  constexpr std::int64_t k_max_backoff_ms = 30'000;
  if (cfg.honor_retry_after && meta.retry_after_present) {
    return std::chrono::milliseconds{
      std::min<std::int64_t>(static_cast<std::int64_t>(meta.retry_after_ms), k_max_backoff_ms)};
  }
  std::size_t const shift = std::min<std::size_t>(attempt, 16U);
  auto const mult         = std::int64_t{1} << shift;
  auto const base_count   = std::max<std::int64_t>(0, cfg.retry_backoff_base.count());
  std::int64_t const base_ms =
    (base_count >= k_max_backoff_ms || base_count > k_max_backoff_ms / mult) ? k_max_backoff_ms
                                                                             : (base_count * mult);

  std::int64_t jitter_ms = 0;
  auto const jitter_max =
    std::min<std::int64_t>(std::max<std::int64_t>(0, cfg.retry_jitter.count()), k_max_backoff_ms);
  if (jitter_max > 0) {
    thread_local std::mt19937 rng = []() noexcept {
      try {
        std::random_device rd;
        return std::mt19937{rd()};
      } catch (...) {
        auto const now_ticks =
          static_cast<std::uint64_t>(clock_type::now().time_since_epoch().count());
        auto const addr_bits =
          static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(&now_ticks));
        return std::mt19937{static_cast<std::mt19937::result_type>(now_ticks ^ addr_bits)};
      }
    }();
    std::uniform_int_distribution<std::int64_t> dist(0, jitter_max);
    jitter_ms = dist(rng);
  }
  return std::chrono::milliseconds{std::min<std::int64_t>(base_ms + jitter_ms, k_max_backoff_ms)};
}

[[nodiscard]] std::size_t dynamic_segment_target(std::size_t backlog,
                                                 std::size_t free_connections,
                                                 HttpOptions const& cfg) noexcept
{
  free_connections                = std::max<std::size_t>(free_connections, 1U);
  auto const bytes_per_connection = backlog / free_connections;
  return std::clamp(bytes_per_connection, cfg.min_segment_bytes, cfg.max_segment_bytes);
}

[[nodiscard]] std::string describe_content_range(response_meta const& meta)
{
  if (!meta.range.has_value()) { return "<missing or malformed>"; }
  auto const& r = *meta.range;
  if (r.unsatisfied) { return "bytes */" + std::to_string(r.complete); }
  return "bytes " + std::to_string(r.first) + "-" + std::to_string(r.last) + "/" +
         (r.complete == unknown_length ? std::string{"*"} : std::to_string(r.complete));
}

[[nodiscard]] std::exception_ptr make_canceled_exception(char const* what) noexcept
{
  try {
    return std::make_exception_ptr(std::system_error(canceled_error(), what));
  } catch (...) {
    return std::current_exception();
  }
}

void signal_control_job_done(std::shared_ptr<HttpControlJob> const& job) noexcept
{
  if (job == nullptr) { return; }
  {
    std::lock_guard lock{job->mutex};
    job->done = true;
  }
  job->cv.notify_all();
  if (job->on_done) {
    try {
      job->on_done(job);
    } catch (...) {
    }
  }
}

void append_headers_to_exchange(std::span<HttpHeader const> headers,
                                std::vector<std::pair<std::string, std::string>>& out)
{
  out.clear();
  out.reserve(headers.size());
  for (auto const& h : headers) {
    out.emplace_back(h.name, h.value);
  }
}

[[nodiscard]] std::vector<ByteRange> plan_contiguous_segments(ByteRange range,
                                                              std::size_t target,
                                                              std::size_t max_segment_bytes)
{
  std::vector<ByteRange> segments;
  if (range.size == 0) { return segments; }
  auto const preferred = std::max<std::size_t>(1U, range.size / std::max<std::size_t>(target, 1U));
  auto const min_count = 1U + (range.size - 1U) / max_segment_bytes;
  auto const count     = std::max(preferred, min_count);
  auto const base      = range.size / count;
  auto const rem       = range.size % count;
  segments.reserve(count);
  auto off = range.offset;
  for (std::size_t i = 0; i < count; ++i) {
    auto const len = base + (i < rem ? 1U : 0U);
    segments.push_back(ByteRange{off, len});
    off += len;
  }
  return segments;
}

[[nodiscard]] std::vector<ByteRange> plan_scatter_segments(std::span<HostChunk const> chunks,
                                                           std::size_t target,
                                                           std::size_t max_segment_bytes)
{
  std::vector<ByteRange> segments;
  ByteRange current{};
  auto flush_current = [&]() {
    if (current.size != 0) {
      segments.push_back(current);
      current = ByteRange{};
    }
  };
  for (auto const& chunk : chunks) {
    if (chunk.range.size == 0) { continue; }
    if (chunk.range.size > max_segment_bytes) {
      flush_current();
      auto sub = plan_contiguous_segments(chunk.range, target, max_segment_bytes);
      segments.insert(segments.end(), sub.begin(), sub.end());
      continue;
    }
    if (current.size == 0) {
      current = chunk.range;
    } else if (current.end() == chunk.range.offset && current.size < target &&
               current.size + chunk.range.size <= max_segment_bytes) {
      current.size += chunk.range.size;
    } else {
      flush_current();
      current = chunk.range;
    }
  }
  flush_current();
  return segments;
}

template <class T>
void reserve_one_more(std::vector<T>& vec)
{
  if (vec.size() == vec.capacity()) { vec.reserve(std::max<std::size_t>(8U, vec.capacity() * 2U)); }
}

/// Worker-confined per-slice cross-segment `on_chunk_ready` byte tracker.
/// Allocated only when `observer != nullptr` and at least one host or device target spans multiple
/// physical GETs.
struct HttpSliceProgress {
  std::size_t contiguous_remaining{0};
  std::vector<std::size_t> chunk_remaining{};
  std::size_t device_remaining{0};
  bool track_contiguous{false};
  bool track_device{false};
  bool device_suppressed{false};
};

/// One physical HTTP GET scheduled on an `HttpReactor`.
struct HttpDataOp {
  RequestCore* owner{nullptr};
  RemoteObjectImpl const* object{nullptr};
  SliceObserver* observer{nullptr};
  std::size_t slice_index{0};
  ByteRange io_rng{};
  ByteRange device_copy_range{};
  std::size_t first_chunk{0};
  std::size_t last_chunk{0};
  std::vector<iovec> iovecs{};
  std::vector<int> staging_block_indices{};
  std::vector<void*> staging_block_ptrs{};
  std::shared_ptr<HttpSliceProgress> progress{};
  std::size_t logical_bytes{0};
  std::size_t total_attempts{0};
  std::size_t auth_attempts{0};
  int device_id{-1};
  CUstream stream{nullptr};
  bool has_host_target{true};
  bool needs_staging{false};
  bool staging_wait_counted{false};
  bool needs_h2d{false};
  bool stale_retried{false};
  bool fresh{false};

  void publish_ready_chunks(bool emit_host,
                            bool notify_device,
                            std::vector<ReadyChunk>& scratch) const noexcept
  {
    if (observer == nullptr) { return; }
    auto const& slice = owner->request_slices()[slice_index];
    scratch.clear();

    auto flush_scratch = [&]() noexcept {
      if (!scratch.empty()) {
        observer->on_ready_batch(std::span<ReadyChunk const>{scratch.data(), scratch.size()});
        scratch.clear();
      }
    };

    if (emit_host && has_host_target) {
      if (slice.host_chunks.empty()) {
        bool host_done = true;
        if (progress != nullptr && progress->track_contiguous) {
          assert(io_rng.size <= progress->contiguous_remaining);
          progress->contiguous_remaining -= io_rng.size;
          host_done = (progress->contiguous_remaining == 0U);
        }
        if (host_done) {
          scratch.push_back(
            ReadyChunk{slice_index, slice.id, slice.range, MemoryKind::HOST, slice.host_buffer});
        }
      } else {
        constexpr std::size_t max_batch = 32;
        for (std::size_t c = first_chunk; c < last_chunk; ++c) {
          auto const& chunk  = slice.host_chunks[c];
          auto const ov_lo   = std::max(io_rng.offset, chunk.range.offset);
          auto const ov_hi   = std::min(io_rng.end(), chunk.range.end());
          auto const ov_size = ov_hi > ov_lo ? (ov_hi - ov_lo) : 0U;
          if (ov_size == 0U) { continue; }
          bool chunk_done = true;
          if (progress != nullptr && !progress->chunk_remaining.empty()) {
            assert(c < progress->chunk_remaining.size());
            assert(ov_size <= progress->chunk_remaining[c]);
            progress->chunk_remaining[c] -= ov_size;
            chunk_done = (progress->chunk_remaining[c] == 0U);
          }
          if (chunk_done) {
            scratch.push_back(
              ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data});
            if (scratch.size() == max_batch) { flush_scratch(); }
          }
        }
      }
    }

    if (notify_device) {
      if (scratch.size() == scratch.capacity()) { flush_scratch(); }
      scratch.push_back(make_device_ready_chunk(slice_index, slice));
    }

    flush_scratch();
  }
};

/// One in-flight asynchronous CUDA H2D copy tracked on an `HttpReactor` worker.
struct ParkedCopy {
  static constexpr std::size_t no_slot = std::numeric_limits<std::size_t>::max();

  std::unique_ptr<HttpDataOp> op{};
  std::size_t held_slot{no_slot};
  CUcontext copy_ctx{nullptr};
  CUdevice copy_device{0};
  CUstream copy_stream{nullptr};
  CUevent copy_event{nullptr};
  int copy_device_id{-1};
  CopyPollMode poll_mode{CopyPollMode::NONE};
  CUresult copy_error{CUDA_SUCCESS};
  bool owns_primary_ctx{false};
  bool copy_event_owned{false};
};

struct WorkItem {
  std::unique_ptr<HttpDataOp> data{};
  std::shared_ptr<HttpControlJob> ctl{};

  [[nodiscard]] explicit operator bool() const noexcept
  {
    return data != nullptr || ctl != nullptr;
  }
};

struct RetryEntry {
  clock_type::time_point due{};
  WorkItem work{};
};

[[nodiscard]] bool retry_later(RetryEntry const& lhs, RetryEntry const& rhs) noexcept
{
  return lhs.due > rhs.due;
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// Public config helpers

tls::config make_tls_config(HttpTlsOptions const& opts)
{
  tls::config cfg{};
  cfg.min_version = opts.min_version == TlsVersionBound::TLS_1_3 ? tls::version_bound::tls1_3
                                                                 : tls::version_bound::tls1_2;
  if (opts.max_version.has_value()) {
    cfg.max_version = *opts.max_version == TlsVersionBound::TLS_1_3 ? tls::version_bound::tls1_3
                                                                    : tls::version_bound::tls1_2;
  }
  switch (opts.ktls) {
    case KtlsMode::PREFER: cfg.ktls = tls::ktls_mode::prefer; break;
    case KtlsMode::REQUIRE: cfg.ktls = tls::ktls_mode::require; break;
    case KtlsMode::DISABLE: cfg.ktls = tls::ktls_mode::disable; break;
  }
  cfg.fallback_rx = opts.fallback_rx == HttpTlsUserSpaceRx::LIBRARY
                      ? tls::user_space_rx::library
                      : tls::user_space_rx::record_layer;
  switch (opts.recv_placement) {
    case HttpRecvPlacement::AUTOMATIC: cfg.placement = tls::recv_placement::automatic; break;
    case HttpRecvPlacement::IOWQ: cfg.placement = tls::recv_placement::iowq; break;
    case HttpRecvPlacement::INLINE: cfg.placement = tls::recv_placement::inline_; break;
  }
  cfg.expect_no_pad              = opts.expect_no_pad;
  cfg.verify                     = opts.verify;
  cfg.ca_file                    = opts.ca_file;
  cfg.ca_dir                     = opts.ca_dir;
  cfg.ca_blob                    = opts.ca_blob;
  cfg.ciphersuites               = opts.ciphersuites;
  cfg.cipher_list                = opts.cipher_list;
  cfg.groups                     = opts.groups;
  cfg.sni_override               = opts.sni_override;
  cfg.alpn_http11                = opts.alpn_http11;
  cfg.session_cache              = opts.session_cache;
  cfg.session_cache_per_endpoint = opts.session_cache_per_endpoint;
  cfg.max_connection_bytes       = opts.max_connection_bytes;
  cfg.allow_tls13_without_rekey  = opts.allow_tls13_without_rekey;
  cfg.client_cert_file           = opts.client_cert_file;
  cfg.client_key_file            = opts.client_key_file;
  cfg.keylog_env                 = opts.keylog_env;
  return cfg;
}

net::dns_options make_dns_options(HttpOptions const& opts) noexcept
{
  net::dns_options d{};
  d.ttl           = opts.dns_ttl;
  d.accumulate    = opts.dns_accumulate;
  d.max_addresses = opts.dns_max_addresses;
  return d;
}

void set_epoll_pwait2_observer_for_testing(EpollPwait2Observer observer) noexcept
{
  g_epoll_pwait2_observer.store(observer, std::memory_order_release);
}

void set_uring_wait_observer_for_testing(UringWaitObserver observer) noexcept
{
  g_uring_wait_observer.store(observer, std::memory_order_release);
}

void set_disable_staging_hard_cap_for_testing(bool disable) noexcept
{
  g_disable_staging_hard_cap_for_testing.store(disable, std::memory_order_release);
}

void set_transport_test_hook_for_testing(TransportTestHook hook) noexcept
{
  g_transport_test_hook.store(hook, std::memory_order_release);
}

void set_intake_observer_for_testing(IntakeObserver observer) noexcept
{
  g_intake_observer.store(observer, std::memory_order_release);
}

// -------------------------------------------------------------------------------------------------
// HttpReactor::WorkerState

struct HttpReactor::WorkerState {
  enum class StagingAllocResult : std::uint8_t { OK, PARK, FAILED };

  struct PrivateTier {
    IntrusiveNodeQueue staged{};
    IntrusiveNodeQueue unstaged{};
    // Host prefixes can bypass a full pool in FIFO order. Keep their device tails in
    // that same order, then merge the three heads by original arrival on block return.
    IntrusiveNodeQueue deferred{};
    std::size_t next_seq{0};

    [[nodiscard]] bool empty() const noexcept
    {
      return staged.empty() && unstaged.empty() && deferred.empty();
    }

    void push_from_intake(RequestNode* node) noexcept
    {
      if (empty()) { next_seq = 0U; }
      // HTTP expands whole slices, so the local transport's chunk cursor is idle while queued.
      node->chunk_cursor = next_seq++;
      (next_slice_needs_staging(node) ? staged : unstaged).push_back(node);
    }

    [[nodiscard]] RequestNode* pop_fifo() noexcept
    {
      IntrusiveNodeQueue* oldest = &staged;
      for (auto* q : {&deferred, &unstaged}) {
        if (!q->empty() &&
            (oldest->empty() || q->head->chunk_cursor < oldest->head->chunk_cursor)) {
          oldest = q;
        }
      }
      return oldest->pop_front();
    }
  };

  struct SlotState {
    std::unique_ptr<HttpDataOp> data{};
    std::shared_ptr<HttpControlJob> ctl{};
    bool held{false};

    [[nodiscard]] bool free() const noexcept { return data == nullptr && ctl == nullptr && !held; }
  };

  HttpReactor& reactor;
  HttpOptions const& cfg;
  bool uring_wait{false};
  DynamicStagingPartition* dynamic_partition{nullptr};
  bool const staged_enabled{false};
  std::span<void* const> staging_blocks{};
  std::size_t staging_block_bytes{0};
  std::size_t staging_pool_bytes{0};
  std::vector<int> staging_free{};
  WorkerCudaContextCache cuda_ctx_cache;
  WorkerEventPool event_pool;
  std::unique_ptr<net::uring_transport> transport{};
  OwnedFd epoll_fd{};
  OwnedFd retry_timer_fd{};
  std::vector<SlotState> slots{};
  std::vector<RetryEntry> retry_heap{};
  std::size_t delayed_data{0};  // reserve data capacity even while a GET is in backoff
  std::deque<std::unique_ptr<HttpDataOp>> ready_data{};
  IntrusiveControlQueue ready_control{};
  std::deque<std::unique_ptr<HttpDataOp>> staging_wait{};
  std::vector<ParkedCopy> copying{};
  std::deque<std::unique_ptr<HttpDataOp>> pending{};
  PrivateTier private_high{};
  PrivateTier private_low{};
  IntrusiveControlQueue control_private{};
  RequestNode* active_high{nullptr};
  RequestNode* active_low{nullptr};
  std::size_t inflight{0};
  std::size_t control_streak{0};
  std::size_t high_streak{0};
  std::size_t high_before_staged_low{0};
  std::string last_s3_bucket{};
  std::size_t upkeep_cursor{0};
  clock_type::time_point upkeep_retry_after{};
  HttpTransportStats stats{};
  std::vector<void*> copy_dsts{};
  std::vector<void const*> copy_srcs{};
  std::vector<std::size_t> copy_sizes{};
  std::vector<CUdeviceptr> copy_dst_scratch{};
  std::vector<CUdeviceptr> copy_src_scratch{};
  std::vector<ReadyChunk> ready_scratch{};

  WorkerState(HttpReactor& r, std::vector<int> iowq_cpus)
    : reactor{r},
      cfg{*r._config.options},
      uring_wait{cfg.wait_mode == HttpWaitMode::URING},
      dynamic_partition{r._config.dynamic_staging},
      staged_enabled{!r._config.staging_blocks.empty() || r._config.dynamic_staging != nullptr},
      staging_blocks{r._config.staging_blocks},
      staging_block_bytes{r._config.dynamic_staging != nullptr
                            ? r._config.dynamic_staging->block_bytes()
                            : r._config.staging_block_bytes},
      staging_pool_bytes{r._config.dynamic_staging != nullptr
                           ? cfg.max_segment_bytes
                           : (r._config.staging_blocks.size() * r._config.staging_block_bytes)},
      cuda_ctx_cache{/*grouped_device_id=*/-1, /*enable_cache=*/staged_enabled},
      event_pool{staged_enabled ? max_direct_cached_devices : 0U}
  {
    assert(staging_blocks.empty() || dynamic_partition == nullptr);
    net::transport_options topts{};
    topts.max_connections         = cfg.max_connections;
    topts.queue_depth             = cfg.queue_depth;
    topts.receive_buffer_bytes    = cfg.receive_buffer_bytes;
    topts.max_recv_iovecs         = cfg.max_recv_iovecs;
    topts.recv_waitall            = cfg.recv_waitall;
    topts.sqpoll                  = cfg.sqpoll;
    topts.single_issuer           = cfg.single_issuer;
    topts.defer_taskrun           = cfg.defer_taskrun;
    topts.register_ring_fd        = cfg.register_ring_fd;
    topts.iowq_max_unbound        = cfg.iowq_max_unbound;
    topts.iowq_max_bound          = cfg.iowq_max_bound;
    topts.iowq_cpus               = std::move(iowq_cpus);
    topts.defer_flush             = uring_wait;
    topts.watch_fd                = uring_wait ? reactor._wakeup_fd : -1;
    topts.keepalive_idle_s        = cfg.keepalive_idle_s;
    topts.keepalive_interval_s    = cfg.keepalive_interval_s;
    topts.keepalive_count         = cfg.keepalive_count;
    topts.so_rcvbuf               = cfg.so_rcvbuf;
    topts.so_sndbuf               = cfg.so_sndbuf;
    topts.busy_poll_us            = cfg.busy_poll_us;
    topts.tcp_user_timeout_ms     = cfg.tcp_user_timeout_ms;
    topts.close_with_rst          = cfg.close_with_rst;
    topts.min_mtu                 = cfg.min_mtu;
    topts.mtu_reject_max_attempts = cfg.mtu_reject_max_attempts;
    topts.connect_timeout         = cfg.connect_timeout;
    topts.conn_max_age = std::chrono::duration_cast<std::chrono::milliseconds>(cfg.conn_max_age);
    auto const tls_cfg = make_tls_config(cfg.tls);
    topts.max_connection_bytes = tls_cfg.max_connection_bytes;
    topts.ktls_recv_async =
      net::ktls_recv_async(tls_cfg.placement, reactor._config.services->on_ec2());
    topts.user_space.waitall         = cfg.recv_waitall;
    topts.user_space.rx_record_layer = (tls_cfg.fallback_rx == tls::user_space_rx::record_layer);

    net::transport_services tsvcs{};
    tsvcs.dns = &reactor._config.services->dns();
    tsvcs.tls = reactor._config.services->tls();

    transport = std::make_unique<net::uring_transport>(std::move(topts), std::move(tsvcs));
    if (auto const hook = g_transport_test_hook.load(std::memory_order_acquire); hook != nullptr) {
      (void)hook(*transport, /*is_init=*/true);
    }
    slots.resize(cfg.max_connections);
    retry_heap.reserve(cfg.max_connections);
    ready_scratch.reserve(33U);
    if (staged_enabled) {
      if (dynamic_partition == nullptr) {
        staging_free.reserve(staging_blocks.size());
        for (std::size_t i = staging_blocks.size(); i > 0U; --i) {
          staging_free.push_back(static_cast<int>(i - 1U));
        }
      }
      auto const scratch_cap =
        dynamic_partition != nullptr
          ? std::max({blocks_needed(cfg.max_segment_bytes, staging_block_bytes),
                      dynamic_partition->initial_blocks_per_reactor(),
                      std::size_t{64U}})
          : staging_blocks.size();
      copying.reserve(cfg.max_connections);
      copy_dsts.reserve(scratch_cap);
      copy_srcs.reserve(scratch_cap);
      copy_sizes.reserve(scratch_cap);
      copy_dst_scratch.resize(scratch_cap);
      copy_src_scratch.resize(scratch_cap);
    }

    if (!uring_wait) {
      epoll_fd.reset(::epoll_create1(EPOLL_CLOEXEC));
      retry_timer_fd.reset(::timerfd_create(CLOCK_MONOTONIC, TFD_NONBLOCK | TFD_CLOEXEC));
      if (!epoll_fd || !retry_timer_fd) {
        throw std::system_error(
          errno, std::generic_category(), "kvikio: epoll/timerfd setup failed");
      }
      epoll_add(reactor._wakeup_fd);
      epoll_add(retry_timer_fd.get());
      epoll_add(transport->completion_fd());
    }
  }

  void epoll_add(int fd)
  {
    epoll_event ev{};
    ev.events  = EPOLLIN;
    ev.data.fd = fd;
    if (::epoll_ctl(epoll_fd.get(), EPOLL_CTL_ADD, fd, &ev) != 0) {
      throw std::system_error(errno, std::generic_category(), "kvikio: epoll_ctl failed");
    }
  }

  [[nodiscard]] int pick_slot() const noexcept
  {
    int empty = -1;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].free() || transport->busy(i)) { continue; }
      if (transport->established(i)) { return static_cast<int>(i); }
      if (empty < 0) { empty = static_cast<int>(i); }
    }
    return empty;
  }

  [[nodiscard]] int pick_empty_slot() const noexcept
  {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].free() && !transport->busy(i) && !transport->established(i)) {
        return static_cast<int>(i);
      }
    }
    return -1;
  }

  [[nodiscard]] std::size_t free_slots() const noexcept
  {
    std::size_t n = 0;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].free() && !transport->busy(i)) { ++n; }
    }
    return n;
  }

  [[nodiscard]] std::size_t active_control_slots() const noexcept
  {
    std::size_t n = 0;
    for (auto const& s : slots) {
      if (s.ctl != nullptr) { ++n; }
    }
    return n;
  }

  void release_slot(std::size_t idx) noexcept
  {
    slots[idx].data.reset();
    slots[idx].ctl.reset();
  }

  [[nodiscard]] bool has_pending_staging_demand() const noexcept
  {
    if (!staging_wait.empty()) { return true; }
    if (next_slice_needs_staging(active_high) || next_slice_needs_staging(active_low)) {
      return true;
    }
    return !private_high.staged.empty() || !private_high.deferred.empty() ||
           !private_low.staged.empty() || !private_low.deferred.empty();
  }

  void maybe_reclaim_idle_staging() noexcept
  {
    if (dynamic_partition == nullptr) { return; }
    if (dynamic_partition->poll_idle_reclaim(has_pending_staging_demand())) {
      cuda_ctx_cache.mark_user_callback_ran();
    }
  }

  void release_staging(HttpDataOp& op) noexcept
  {
    if (dynamic_partition != nullptr) {
      if (op.staging_block_ptrs.empty()) { return; }
      dynamic_partition->release_blocks(op.staging_block_ptrs);
      op.staging_block_ptrs.clear();
      if (op.needs_staging) { op.iovecs.clear(); }
      return;
    }
    if (op.staging_block_indices.empty()) { return; }
    for (int const blk_idx : op.staging_block_indices) {
      assert(blk_idx >= 0 && static_cast<std::size_t>(blk_idx) < staging_blocks.size());
      assert(staging_free.size() < staging_blocks.size());
      staging_free.push_back(blk_idx);
    }
    op.staging_block_indices.clear();
    if (op.needs_staging) { op.iovecs.clear(); }
  }

  void suppress_op_device(HttpDataOp& op) noexcept
  {
    if (op.needs_h2d && op.progress != nullptr) { op.progress->device_suppressed = true; }
  }

  [[nodiscard]] StagingAllocResult try_allocate_staging(HttpDataOp& op,
                                                        std::exception_ptr& err_out) noexcept
  {
    if (dynamic_partition != nullptr) {
      if (!op.needs_staging || !op.staging_block_ptrs.empty()) { return StagingAllocResult::OK; }
      auto const needed = blocks_needed(op.io_rng.size, staging_block_bytes);
      if (!staged_enabled || needed == 0U) {
        try {
          err_out = std::make_exception_ptr(std::system_error(
            ENOMEM, std::generic_category(), "kvikio: HTTP host staging pool cannot fit segment"));
        } catch (...) {
          err_out = std::current_exception();
        }
        return StagingAllocResult::FAILED;
      }
      try {
        op.staging_block_ptrs.resize(needed, nullptr);
        op.iovecs.clear();
        op.iovecs.reserve(needed);
      } catch (...) {
        op.staging_block_ptrs.clear();
        err_out = std::current_exception();
        return StagingAllocResult::FAILED;
      }
      struct BindArg {
        WorkerCudaContextCache* cache;
        int device_id;
      } bind_arg{&cuda_ctx_cache,
                 // Portable host validation needs only a cached context. An out-of-cache
                 // ordinal would transfer an extra primary retain to this call.
                 op.device_id >= 0 && op.device_id < static_cast<int>(max_direct_cached_devices)
                   ? op.device_id
                   : 0};
      auto const bind_fn = [](void* raw) noexcept -> CUresult {
        auto* const arg = static_cast<BindArg*>(raw);
        return arg->cache->bind_primary(arg->device_id, /*verify_current=*/true).rc;
      };
      auto const outcome =
        dynamic_partition->try_allocate(op.staging_block_ptrs, err_out, bind_fn, &bind_arg);
      if (outcome != DynamicAllocOutcome::OK) {
        cuda_ctx_cache.mark_user_callback_ran();
        op.staging_block_ptrs.clear();
        return outcome == DynamicAllocOutcome::PARK ? StagingAllocResult::PARK
                                                    : StagingAllocResult::FAILED;
      }
      std::size_t remaining = op.io_rng.size;
      for (void* const blk : op.staging_block_ptrs) {
        auto const len = std::min(staging_block_bytes, remaining);
        op.iovecs.push_back(iovec{blk, len});
        remaining -= len;
      }
      assert(remaining == 0U);
      return StagingAllocResult::OK;
    }

    if (!op.needs_staging || !op.staging_block_indices.empty()) { return StagingAllocResult::OK; }
    auto const needed = blocks_needed(op.io_rng.size, staging_block_bytes);
    if (!staged_enabled || needed == 0U || needed > staging_blocks.size()) {
      try {
        err_out = std::make_exception_ptr(std::system_error(
          ENOMEM, std::generic_category(), "kvikio: HTTP host staging pool cannot fit segment"));
      } catch (...) {
        err_out = std::current_exception();
      }
      return StagingAllocResult::FAILED;
    }
    if (staging_free.size() < needed) {
      if (staging_free.size() == staging_blocks.size()) {
        try {
          err_out = std::make_exception_ptr(std::system_error(
            ENOMEM, std::generic_category(), "kvikio: HTTP host staging pool exhausted"));
        } catch (...) {
          err_out = std::current_exception();
        }
        return StagingAllocResult::FAILED;
      }
      return StagingAllocResult::PARK;
    }
    try {
      op.staging_block_indices.reserve(needed);
      op.iovecs.clear();
      op.iovecs.reserve(needed);
    } catch (...) {
      err_out = std::current_exception();
      return StagingAllocResult::FAILED;
    }
    std::size_t remaining = op.io_rng.size;
    for (std::size_t i = 0; i < needed; ++i) {
      int const blk_idx = staging_free.back();
      staging_free.pop_back();
      op.staging_block_indices.push_back(blk_idx);
      auto const len = std::min(staging_block_bytes, remaining);
      op.iovecs.push_back(iovec{staging_blocks[static_cast<std::size_t>(blk_idx)], len});
      remaining -= len;
    }
    assert(remaining == 0U);
    return StagingAllocResult::OK;
  }

  void destroy_incoming(RequestNode*& node) noexcept
  {
    if (node == nullptr) { return; }
    auto* const p = std::exchange(node, nullptr);
    p->next       = nullptr;
    if (http_node_heap_owned(p)) { delete p; }
  }

  void cancel_incoming_node(RequestNode*& node, ErrorType const& error) noexcept
  {
    if (node == nullptr) { return; }
    auto* const p     = std::exchange(node, nullptr);
    auto* const owner = p->owner;
    auto const rem    = p->remaining_bytes();
    p->next           = nullptr;
    reactor._queued_bytes.fetch_sub(rem, std::memory_order_relaxed);
    if (http_node_heap_owned(p)) { delete p; }
    owner->report_error(error);
    cuda_ctx_cache.mark_user_callback_ran();
  }

  void complete_control_job(std::shared_ptr<HttpControlJob> const& job) noexcept
  {
    if (job == nullptr) { return; }
    publish_stats();
    signal_control_job_done(job);
  }

  void fail_data(std::unique_ptr<HttpDataOp>& op,
                 ErrorType const& error,
                 bool fatal = false) noexcept
  {
    if (op == nullptr) { return; }
    ++stats.failures;
    publish_stats();
    suppress_op_device(*op);
    release_staging(*op);
    auto* const owner = op->owner;
    op.reset();
    owner->report_error(error, fatal);
    cuda_ctx_cache.mark_user_callback_ran();
  }

  void fail_work(WorkItem& w,
                 ErrorType const& data_error,
                 std::exception_ptr const& control_error) noexcept
  {
    if (w.data != nullptr) { fail_data(w.data, data_error); }
    if (w.ctl != nullptr) {
      ++stats.failures;
      w.ctl->error = control_error;
      complete_control_job(w.ctl);
      w.ctl.reset();
    }
  }

  [[nodiscard]] bool has_retry() const noexcept
  {
    return !ready_data.empty() || !ready_control.empty() || !retry_heap.empty();
  }

  void push_ready(WorkItem w, bool front) noexcept
  {
    if (w.ctl) {
      if (front) {
        ready_control.push_front(std::move(w.ctl));
      } else {
        ready_control.push_back(std::move(w.ctl));
      }
      return;
    }
    try {
      if (front) {
        ready_data.push_front(std::move(w.data));
      } else {
        ready_data.push_back(std::move(w.data));
      }
    } catch (...) {
      auto const err = std::current_exception();
      fail_work(w, err, err);
    }
  }

  void arm_retry_timer() noexcept
  {
    if (uring_wait) { return; }
    itimerspec timer{};
    if (!retry_heap.empty()) {
      auto const now = clock_type::now();
      auto nanos =
        retry_heap.front().due > now
          ? std::chrono::duration_cast<std::chrono::nanoseconds>(retry_heap.front().due - now)
              .count()
          : std::int64_t{1};
      nanos                  = std::max<std::int64_t>(nanos, 1);
      timer.it_value.tv_sec  = nanos / 1'000'000'000LL;
      timer.it_value.tv_nsec = nanos % 1'000'000'000LL;
    }
    ::timerfd_settime(retry_timer_fd.get(), 0, &timer, nullptr);
  }

  void schedule_retry(WorkItem& w, clock_type::duration delay)
  {
    reserve_one_more(retry_heap);
    ++stats.retries;
    retry_heap.push_back(RetryEntry{clock_type::now() + delay, std::move(w)});
    if (retry_heap.back().work.data) { ++delayed_data; }
    std::push_heap(retry_heap.begin(), retry_heap.end(), retry_later);
    arm_retry_timer();
  }

  void collect_due_retries() noexcept
  {
    auto const now = clock_type::now();
    bool popped    = false;
    while (!retry_heap.empty() && retry_heap.front().due <= now) {
      std::pop_heap(retry_heap.begin(), retry_heap.end(), retry_later);
      auto w = std::move(retry_heap.back().work);
      retry_heap.pop_back();
      if (w.data) { --delayed_data; }
      push_ready(std::move(w), /*front=*/false);
      popped = true;
    }
    if (popped) { arm_retry_timer(); }
  }

  [[nodiscard]] bool has_incoming_data_locked() const noexcept
  {
    return !reactor._high_incoming.empty() || !reactor._low_incoming.empty();
  }

  /// O(1) lock-held intake detach into worker-private staged/unstaged FIFOs and control queue.
  bool ingest_intake(bool* stop_out = nullptr, bool* abort_out = nullptr) noexcept
  {
    RequestNode* high_head = nullptr;
    RequestNode* low_head  = nullptr;
    bool got_control       = false;
    {
      std::lock_guard lock{reactor._intake_mutex};
      if (stop_out != nullptr && reactor._stop_requested) {
        *stop_out = true;
        return false;
      }
      if (abort_out != nullptr) { *abort_out = std::exchange(reactor._abort_requested, false); }
      high_head   = reactor._high_incoming.take_all();
      low_head    = reactor._low_incoming.take_all();
      got_control = !reactor._control_incoming.empty();
      control_private.append_from(reactor._control_incoming);
      reactor._intake_pending.store(false, std::memory_order_relaxed);
    }
    std::size_t moved = got_control ? 1U : 0U;
    while (high_head != nullptr) {
      auto* const next = high_head->next;
      high_head->next  = nullptr;
      private_high.push_from_intake(high_head);
      high_head = next;
      ++moved;
    }
    while (low_head != nullptr) {
      auto* const next = low_head->next;
      low_head->next   = nullptr;
      private_low.push_from_intake(low_head);
      low_head = next;
      ++moved;
    }
    record_intake_observer(1U, moved);
    return moved != 0U;
  }

  [[nodiscard]] bool has_runnable_staging_wait() const noexcept
  {
    if (staging_wait.empty()) { return false; }
    auto const& front = *staging_wait.front();
    if (!front.owner->should_continue()) { return true; }
    if (dynamic_partition != nullptr) { return !dynamic_partition->is_parked_and_waiting(); }
    auto const needed = blocks_needed(front.io_rng.size, staging_block_bytes);
    if (!staged_enabled || needed == 0U || needed > staging_blocks.size()) { return true; }
    if (staging_free.size() >= needed) { return true; }
    return staging_free.size() == staging_blocks.size();
  }

  [[nodiscard]] bool staging_stalled() const noexcept
  {
    if (!staged_enabled) { return false; }
    if (dynamic_partition != nullptr) {
      if (!staging_wait.empty()) { return !has_runnable_staging_wait(); }
      return dynamic_partition->is_parked_and_waiting();
    }
    if (!staging_wait.empty()) { return !has_runnable_staging_wait(); }
    return staging_free.empty();
  }

  [[nodiscard]] bool has_runnable_active_data() const noexcept
  {
    if (!pending.empty() || has_runnable_staging_wait()) { return true; }
    if (!staging_stalled()) { return active_high != nullptr || active_low != nullptr; }
    return (active_high != nullptr && !next_slice_needs_staging(active_high)) ||
           (active_low != nullptr && !next_slice_needs_staging(active_low));
  }

  [[nodiscard]] bool has_runnable_private_data() const noexcept
  {
    if (!staging_stalled()) { return !private_high.empty() || !private_low.empty(); }
    return !private_high.unstaged.empty() || !private_low.unstaged.empty();
  }

  [[nodiscard]] bool take_control(std::shared_ptr<HttpControlJob>& out) noexcept
  {
    out = control_private.pop_front();
    if (out == nullptr) { return false; }
    record_intake_observer(0U, 1U);
    return true;
  }

  [[nodiscard]] bool has_any_waiting_data() const noexcept
  {
    return delayed_data != 0 || !ready_data.empty() || !pending.empty() || !staging_wait.empty() ||
           active_high != nullptr || active_low != nullptr || !private_high.empty() ||
           !private_low.empty();
  }

  /// Expand one slice from @p active into `pending` (unstaged) or `staging_wait` (pure-device),
  /// or serve immediately from the footer stash.
  void expand_node(RequestNode*& active, std::size_t free_connections) noexcept
  {
    if (active == nullptr) { return; }
    auto* const node  = active;
    auto* const owner = node->owner;
    if (node->empty()) {
      destroy_incoming(active);
      owner->on_complete();
      cuda_ctx_cache.mark_user_callback_ran();
      return;
    }
    if (!owner->should_continue()) {
      cancel_incoming_node(active, canceled_error());
      return;
    }

    auto const slice_index = node->slice_index;
    auto const& slice      = node->slices()[slice_index];
    auto const slice_size  = slice.range.size;
    auto const* const obj  = dynamic_cast<RemoteObjectImpl const*>(node->object());
    auto* const observer   = node->observer();

    if (obj == nullptr) {
      cancel_incoming_node(active, std::make_error_code(std::errc::invalid_argument));
      return;
    }

    // Zero-network footer stash serving on the HTTP reactor worker thread.
    if (slice.device_buffer == nullptr &&
        obj->host_read_is_local(slice.range.offset, slice.range.size)) {
      auto const stash      = obj->stash_bytes();
      auto const stash_base = obj->stash_offset();
      if (slice.host_chunks.empty()) {
        std::memcpy(
          slice.host_buffer, stash.data() + (slice.range.offset - stash_base), slice.range.size);
        if (observer != nullptr) {
          ReadyChunk const ready_chunk{
            slice_index, slice.id, slice.range, MemoryKind::HOST, slice.host_buffer};
          observer->on_ready_batch(std::span<ReadyChunk const>{&ready_chunk, 1});
          cuda_ctx_cache.mark_user_callback_ran();
        }
      } else {
        constexpr std::size_t max_batch = 32;
        std::array<ReadyChunk, max_batch> batch{};
        std::size_t count = 0;
        for (auto const& chunk : slice.host_chunks) {
          std::memcpy(
            chunk.data, stash.data() + (chunk.range.offset - stash_base), chunk.range.size);
          if (observer != nullptr) {
            batch[count++] =
              ReadyChunk{slice_index, chunk.id, chunk.range, MemoryKind::HOST, chunk.data};
            if (count == max_batch) {
              observer->on_ready_batch(std::span<ReadyChunk const>{batch.data(), count});
              cuda_ctx_cache.mark_user_callback_ran();
              count = 0;
            }
          }
        }
        if (observer != nullptr && count != 0) {
          observer->on_ready_batch(std::span<ReadyChunk const>{batch.data(), count});
          cuda_ctx_cache.mark_user_callback_ran();
        }
      }

      reactor._queued_bytes.fetch_sub(slice_size, std::memory_order_relaxed);
      node->consume_bytes(slice_size);
      node->finish_current_slice();
      if (node->empty()) {
        destroy_incoming(active);
        owner->on_complete();
        cuda_ctx_cache.mark_user_callback_ran();
      }
      return;
    }

    bool const has_host_target   = (slice.host_buffer != nullptr || !slice.host_chunks.empty());
    bool const has_device_target = (slice.device_buffer != nullptr);
    bool const needs_staging     = has_device_target && !has_host_target;

    try {
      if (has_device_target && !staged_enabled) {
        throw std::system_error(ENOTSUP,
                                std::generic_category(),
                                "kvikio: device reads require a host staging pool "
                                "(configure HttpOptions::host_staging)");
      }
      auto const backlog   = reactor._queued_bytes.load(std::memory_order_relaxed);
      std::size_t hard_max = cfg.max_segment_bytes;
      std::size_t target   = dynamic_segment_target(backlog, free_connections, cfg);
      if (needs_staging &&
          !g_disable_staging_hard_cap_for_testing.load(std::memory_order_acquire)) {
        // Pure-device staging hard cap: never pull `target` back up to `min_segment_bytes` when
        // `hard_max < min_segment_bytes`.
        hard_max = std::min(cfg.max_segment_bytes, staging_pool_bytes);
        target   = std::min(target, hard_max);
      }

      std::vector<ByteRange> segments;
      if (slice.host_chunks.empty()) {
        segments = plan_contiguous_segments(slice.range, target, hard_max);
      } else {
        segments = plan_scatter_segments(slice.host_chunks, target, hard_max);
      }
      if (segments.empty()) {
        throw std::runtime_error("kvikio: empty physical segment plan for HTTP slice");
      }

      auto const effective_dev_rng = slice.device_range.value_or(slice.range);
      std::shared_ptr<HttpSliceProgress> progress;
      if (observer != nullptr) {
        bool const need_contig =
          has_host_target && slice.host_chunks.empty() && segments.size() > 1U;
        bool const need_device = has_device_target && segments.size() > 1U;
        bool need_chunks       = false;
        if (has_host_target && !slice.host_chunks.empty()) {
          for (auto const& chunk : slice.host_chunks) {
            if (chunk.range.size > hard_max) {
              need_chunks = true;
              break;
            }
          }
        }
        if (need_contig || need_chunks || need_device) {
          progress = std::make_shared<HttpSliceProgress>();
          if (need_contig) {
            progress->track_contiguous     = true;
            progress->contiguous_remaining = slice.range.size;
          }
          if (need_chunks) {
            progress->chunk_remaining.resize(slice.host_chunks.size());
            for (std::size_t c = 0; c < slice.host_chunks.size(); ++c) {
              progress->chunk_remaining[c] = slice.host_chunks[c].range.size;
            }
          }
          if (need_device) {
            progress->track_device     = true;
            progress->device_remaining = effective_dev_rng.size;
          }
        }
      }

      std::vector<std::unique_ptr<HttpDataOp>> expanded;
      expanded.reserve(segments.size());
      std::size_t chunk_scan = 0;
      for (auto const seg : segments) {
        auto op             = std::make_unique<HttpDataOp>();
        op->owner           = owner;
        op->object          = obj;
        op->observer        = observer;
        op->slice_index     = slice_index;
        op->io_rng          = seg;
        op->progress        = progress;
        op->logical_bytes   = seg.size;
        op->device_id       = node->device_id();
        op->stream          = node->stream();
        op->has_host_target = has_host_target;
        op->needs_staging   = needs_staging;

        if (has_device_target) {
          auto const copy_lo = std::max(seg.offset, effective_dev_rng.offset);
          auto const copy_hi = std::min(seg.end(), effective_dev_rng.end());
          if (copy_hi > copy_lo) {
            op->needs_h2d         = true;
            op->device_copy_range = ByteRange{copy_lo, copy_hi - copy_lo};
          }
        }

        if (has_host_target) {
          if (slice.host_chunks.empty()) {
            auto* const base = static_cast<std::uint8_t*>(slice.host_buffer);
            op->iovecs.push_back(iovec{base + (seg.offset - slice.range.offset), seg.size});
          } else {
            while (chunk_scan < slice.host_chunks.size() &&
                   slice.host_chunks[chunk_scan].range.end() <= seg.offset) {
              ++chunk_scan;
            }
            op->first_chunk = chunk_scan;
            std::size_t c   = chunk_scan;
            std::size_t cov = 0;
            while (c < slice.host_chunks.size() && slice.host_chunks[c].range.offset < seg.end()) {
              auto const& chunk  = slice.host_chunks[c];
              auto const ov_lo   = std::max(seg.offset, chunk.range.offset);
              auto const ov_hi   = std::min(seg.end(), chunk.range.end());
              auto const ov_size = ov_hi - ov_lo;
              if (ov_size != 0U) {
                auto* const base = static_cast<std::uint8_t*>(chunk.data);
                op->iovecs.push_back(iovec{base + (ov_lo - chunk.range.offset), ov_size});
                cov += ov_size;
              }
              ++c;
            }
            op->last_chunk = c;
            if (cov != seg.size) {
              throw std::runtime_error("kvikio: scatter chunks do not cover HTTP physical segment");
            }
            // Keep `chunk_scan` at the last chunk if it extends beyond `seg.end()`.
            if (c > chunk_scan && slice.host_chunks[c - 1U].range.end() > seg.end()) {
              chunk_scan = c - 1U;
            } else {
              chunk_scan = c;
            }
          }
        }
        expanded.push_back(std::move(op));
      }

      // Strong exception safety: commit all ops before mutating credits or `active`.
      auto& dst_queue       = needs_staging ? staging_wait : pending;
      auto const dst_before = dst_queue.size();
      try {
        for (auto& op : expanded) {
          dst_queue.push_back(std::move(op));
        }
      } catch (...) {
        while (dst_queue.size() != dst_before) {
          dst_queue.pop_back();
        }
        throw;
      }

      // Advance `node` and adjust `RequestCore` credits atomically.
      node->consume_bytes(slice_size);
      node->finish_current_slice();
      if (node->empty()) {
        // Transfer `node`'s 1 credit to the first expanded op; add remaining `M - 1`.
        if (expanded.size() > 1U) { owner->add_tasks(expanded.size() - 1U); }
        destroy_incoming(active);
      } else {
        // `node` keeps its 1 credit for remaining slices; add `M` credits for the new ops.
        owner->add_tasks(expanded.size());
      }
    } catch (...) {
      cancel_incoming_node(active, std::current_exception());
    }
  }

  [[nodiscard]] std::unique_ptr<HttpDataOp> next_fresh_data(std::size_t free_connections) noexcept
  {
    // A chain of reentrant stash reads must periodically yield to CQEs, copies and control.
    for (std::size_t steps = 0; steps < 32U && reactor.is_accepting(); ++steps) {
      // 1. Zero-staging ops (host-only / dual-target pinned) always proceed immediately.
      while (!pending.empty() && !pending.front()->owner->should_continue()) {
        auto op = std::move(pending.front());
        pending.pop_front();
        reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
        fail_data(op, canceled_error());
      }
      if (!pending.empty()) {
        auto op = std::move(pending.front());
        pending.pop_front();
        reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
        return op;
      }

      // 2. Wake FIFO head of `staging_wait` whenever enough blocks are free (or sweep canceled /
      //    deterministic ENOMEM).
      while (!staging_wait.empty()) {
        if (!staging_wait.front()->owner->should_continue()) {
          auto op = std::move(staging_wait.front());
          staging_wait.pop_front();
          if (dynamic_partition != nullptr && dynamic_partition->is_parked()) {
            dynamic_partition->cancel_parked_head();
          }
          reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
          fail_data(op, canceled_error());
          continue;
        }
        if (dynamic_partition != nullptr && dynamic_partition->is_parked_and_waiting()) {
          if (!staging_wait.front()->staging_wait_counted) {
            staging_wait.front()->staging_wait_counted = true;
            ++stats.staging_waits;
          }
          break;
        }
        std::exception_ptr alloc_err;
        auto const res = try_allocate_staging(*staging_wait.front(), alloc_err);
        if (res == StagingAllocResult::OK) {
          auto op = std::move(staging_wait.front());
          staging_wait.pop_front();
          reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
          return op;
        }
        if (res == StagingAllocResult::FAILED) {
          auto op = std::move(staging_wait.front());
          staging_wait.pop_front();
          reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
          fail_data(op, alloc_err, fatal_staging_error(alloc_err));
          continue;
        }
        // StagingAllocResult::PARK: head-of-line stalled on staging -> fall through to bypass.
        if (!staging_wait.front()->staging_wait_counted) {
          staging_wait.front()->staging_wait_counted = true;
          ++stats.staging_waits;
        }
        break;
      }
      if (staging_wait.empty() && dynamic_partition != nullptr) {
        dynamic_partition->flush_unused_reservation();
      }

      // One priority decision per slice. A failed bypass must not erase the LOW
      // credit earned on previous block releases.
      if (reactor._intake_pending.load(std::memory_order_acquire)) { ingest_intake(); }
      bool const stalled = staging_stalled();
      auto runnable      = [stalled](RequestNode const* active, PrivateTier const& tier) {
        if (!stalled) { return active != nullptr || !tier.empty(); }
        return (active != nullptr && !next_slice_needs_staging(active)) || !tier.unstaged.empty();
      };
      bool const high        = runnable(active_high, private_high);
      bool const low         = runnable(active_low, private_low);
      bool const low_waiting = active_low != nullptr || !private_low.empty();
      // A younger LOW host read may bypass a blocked device head. It gets a turn
      // without spending the older request's credit for a staging block.
      if (!low_waiting) { high_streak = high_before_staged_low = 0; }
      if (!high && !low) { return nullptr; }
      bool const low_due = high_streak >= high_priority_burst_limit ||
                           (!stalled && high_before_staged_low >= high_priority_burst_limit);
      bool const take_high = high && (!low || !low_due);
      auto account         = [&](std::size_t& streak) {
        streak = take_high && low_waiting ? std::min(high_priority_burst_limit, streak + 1) : 0U;
      };
      account(high_streak);
      if (!stalled) { account(high_before_staged_low); }
      auto& active = take_high ? active_high : active_low;
      auto& tier   = take_high ? private_high : private_low;
      if (active && (!stalled || !next_slice_needs_staging(active))) {
        expand_node(active, free_connections);
        continue;
      }
      auto* node = stalled ? tier.unstaged.pop_front() : tier.pop_fifo();
      assert(node != nullptr);
      record_intake_observer(0U, 1U);
      if (!http_node_started(node)) {
        mark_http_node_started(node);
        ++stats.requests_started;
      }
      auto const seq = node->chunk_cursor;
      expand_node(node, free_connections);
      if (!stalled) {
        active = node;
      } else if (node != nullptr) {
        node->chunk_cursor = seq;
        if (next_slice_needs_staging(node)) {
          tier.deferred.push_back(node);
        } else {
          tier.unstaged.push_front(node);
        }
      }
    }
    return nullptr;
  }

  [[nodiscard]] WorkItem next_work(std::size_t free_connections) noexcept
  {
    // A signer can run past the next retry deadline during the previous grant.
    if (!retry_heap.empty() && retry_heap.front().due <= clock_type::now()) {
      collect_due_retries();
    }
    // An authorizer or completion may enqueue during the previous grant.
    if (reactor._intake_pending.load(std::memory_order_acquire)) { ingest_intake(); }
    // Preserve a slot even when data is waiting for a staging block. A HEAD can
    // otherwise take it indefinitely while the block returns.
    bool const data_waiting = has_any_waiting_data();
    std::size_t const cap   = std::max<std::size_t>(1U, slots.size() / 2U);
    WorkItem work{};
    if (!data_waiting || (active_control_slots() < cap && control_streak < cap)) {
      work.ctl = ready_control.pop_front();
      if (work.ctl || (ready_data.empty() && take_control(work.ctl))) {
        control_streak = std::min(cap, control_streak + 1);
        return work;
      }
    }
    control_streak = 0;
    if (!ready_data.empty()) {
      // A retry may own staging blocks needed by the head of staging_wait.
      work.data = std::move(ready_data.front());
      ready_data.pop_front();
    } else {
      work.data = next_fresh_data(free_connections);
    }
    return work;
  }

  template <typename Sign>
  AuthorizedRequest authorize(Sign&& sign)
  {
    // An external signer may switch the worker's current CUDA context or throw a raw URL.
    cuda_ctx_cache.mark_user_callback_ran();
    try {
      return sign();
    } catch (std::bad_alloc const&) {
      throw;
    } catch (CredentialError const&) {
      throw;
    } catch (std::exception const& e) {
      throw CredentialError(e.what());
    } catch (...) {
      throw CredentialError("kvikio: HTTP authorization failed");
    }
  }

  void start_data(std::size_t idx, std::unique_ptr<HttpDataOp> op)
  {
    auto& slot      = slots[idx];
    slot.data       = std::move(op);
    auto& d         = *slot.data;
    auto const& obj = *d.object;
    try {
      net::exchange x{};
      x.method = method::get;
      x.range  = std::pair<std::uint64_t, std::uint64_t>{
        static_cast<std::uint64_t>(d.io_rng.offset),
        static_cast<std::uint64_t>(d.io_rng.offset + d.io_rng.size - 1U)};
      x.expected_total_size = obj.size();
      x.target              = net::body_target::sink;
      x.sink                = d.iovecs;
      x.accept_status       = 0;
      x.require_length      = true;
      x.fresh_connection    = d.fresh;
      d.fresh               = false;

      if (auto const expected = obj.etag(); !expected.empty()) {
        x.if_match      = std::string{expected};
        x.expected_etag = std::string{expected};
      }
      // Data-plane GETs use the stall detector only (never a fixed wall-clock request_timeout_s).
      if (cfg.stall_speed_limit_bytes > 0 && cfg.stall_time_s > 0) {
        x.stall_bytes_per_s = static_cast<std::uint64_t>(cfg.stall_speed_limit_bytes);
        x.stall_time        = std::chrono::seconds{cfg.stall_time_s};
      }

      if (obj.origin_kind() == RemoteObjectImpl::OriginKind::S3) {
        if (cfg.authorizer == nullptr) {
          throw CredentialError("kvikio: s3:// request requires HttpOptions::authorizer");
        }
        auto auth      = authorize([&] {
          return cfg.authorizer->authorize(obj.s3_ref(), HttpMethod::GET, presign_ttl(cfg));
        });
        auto validated = validate_authorized_s3_request(obj.static_headers(), auth);
        x.url          = std::move(auth.url);
        append_headers_to_exchange(validated.headers, x.headers);
        if (!obj.s3_ref().bucket.empty()) { last_s3_bucket = obj.s3_ref().bucket; }
      } else {
        if (cfg.authorizer != nullptr) {
          auto auth = authorize([&] {
            return cfg.authorizer->authorize_url(obj.path(), HttpMethod::GET, presign_ttl(cfg));
          });
          auto validated =
            validate_authorized_direct_request(obj.direct_binding(), obj.static_headers(), auth);
          x.url = std::move(auth.url);
          append_headers_to_exchange(validated.headers, x.headers);
        } else {
          x.url = std::string{obj.path()};
          append_headers_to_exchange(obj.static_headers(), x.headers);
        }
      }

      if (!reactor.is_accepting() || !d.owner->should_continue()) {
        fail_data(slot.data, canceled_error());
        return;
      }
      transport->submit(idx, std::move(x));
      ++inflight;
      stats.max_inflight = std::max<std::uint64_t>(stats.max_inflight, inflight);
    } catch (...) {
      fail_data(slot.data, std::current_exception());
      release_slot(idx);
    }
  }

  bool start_control(std::size_t idx, std::shared_ptr<HttpControlJob> job)
  {
    bool const is_warm = (job->kind == HttpControlJob::Kind::WARM);
    if (job->canceled.load(std::memory_order_acquire)) {
      if (!is_warm) {
        ++stats.failures;
        job->error = make_canceled_exception("kvikio: HTTP control request canceled");
      }
      complete_control_job(job);
      return false;
    }
    auto& slot = slots[idx];
    slot.ctl   = job;
    try {
      net::exchange x{};
      x.timeout             = control_timeout(cfg);
      x.fresh_connection    = job->fresh_connection;
      x.capture_full_etag   = job->capture_full_etag;
      job->fresh_connection = false;

      if (job->kind == HttpControlJob::Kind::HEAD) {
        x.method        = method::head;
        x.target        = net::body_target::discard;
        x.accept_status = 200;
      } else if (job->kind == HttpControlJob::Kind::PROBE) {
        x.method         = method::get;
        x.suffix_bytes   = job->probe_bytes;
        x.target         = net::body_target::buffer;
        x.buffer_limit   = job->probe_bytes;
        x.accept_status  = 206;
        x.require_length = true;
      } else if (job->kind == HttpControlJob::Kind::LIST) {
        x.method         = method::get;
        x.target         = net::body_target::buffer;
        x.buffer_limit   = std::size_t{256} << 20;
        x.accept_status  = 200;
        x.require_length = false;
      } else if (job->kind == HttpControlJob::Kind::WARM) {
        x.method         = method::get;
        x.target         = net::body_target::discard;
        x.buffer_limit   = 0;
        x.accept_status  = 0;
        x.require_length = false;
      } else {
        throw std::logic_error("kvikio: unsupported HTTP control job kind");
      }

      if (job->kind == HttpControlJob::Kind::LIST || job->kind == HttpControlJob::Kind::WARM) {
        if (cfg.authorizer == nullptr) {
          if (is_warm) {
            release_slot(idx);
            complete_control_job(job);
            return false;
          }
          throw CredentialError("kvikio: s3:// list request requires HttpOptions::authorizer");
        }
        auto auth = authorize([&] {
          return cfg.authorizer->authorize_list(job->bucket, job->query, presign_ttl(cfg));
        });
        if (is_warm) {
          std::string reason;
          auto validated = try_validate_authorized_s3_request(job->static_headers, auth, &reason);
          if (!validated.has_value()) {
            try {
              KVIKIO_LOG_WARN("kvikio: skipping S3 warmup/upkeep request for '%s': %s",
                              job->redacted_path.c_str(),
                              reason.c_str());
            } catch (...) {
            }
            release_slot(idx);
            complete_control_job(job);
            return false;
          }
          x.url = std::move(auth.url);
          append_headers_to_exchange(validated->headers, x.headers);
        } else {
          auto validated = validate_authorized_s3_request(job->static_headers, auth);
          x.url          = std::move(auth.url);
          append_headers_to_exchange(validated.headers, x.headers);
        }
        if (!job->bucket.empty()) { last_s3_bucket = job->bucket; }
      } else if (job->origin == RemoteObjectImpl::OriginKind::S3) {
        if (cfg.authorizer == nullptr) {
          throw CredentialError("kvikio: s3:// control request requires HttpOptions::authorizer");
        }
        HttpMethod const http_method =
          (job->kind == HttpControlJob::Kind::HEAD) ? HttpMethod::HEAD : HttpMethod::GET;
        auto auth = authorize(
          [&] { return cfg.authorizer->authorize(job->s3_ref, http_method, presign_ttl(cfg)); });
        auto validated = validate_authorized_s3_request(job->static_headers, auth);
        x.url          = std::move(auth.url);
        append_headers_to_exchange(validated.headers, x.headers);
        if (!job->s3_ref.bucket.empty()) { last_s3_bucket = job->s3_ref.bucket; }
      } else {
        HttpMethod const http_method =
          (job->kind == HttpControlJob::Kind::HEAD) ? HttpMethod::HEAD : HttpMethod::GET;
        if (cfg.authorizer != nullptr) {
          auto auth = authorize([&] {
            return cfg.authorizer->authorize_url(job->direct_url, http_method, presign_ttl(cfg));
          });
          auto validated =
            validate_authorized_direct_request(*job->direct_binding, job->static_headers, auth);
          x.url = std::move(auth.url);
          append_headers_to_exchange(validated.headers, x.headers);
        } else {
          x.url = job->direct_url;
          append_headers_to_exchange(job->static_headers, x.headers);
        }
      }

      if (!reactor.is_accepting() || job->canceled.load(std::memory_order_acquire)) {
        release_slot(idx);
        if (!is_warm) {
          ++stats.failures;
          job->error = make_canceled_exception("kvikio: HTTP control request canceled");
        }
        complete_control_job(job);
        return false;
      }
      transport->submit(idx, std::move(x));
      return true;
    } catch (std::exception const& e) {
      if (is_warm) {
        try {
          auto const safe_msg = redact_urls_in_text(e.what());
          KVIKIO_LOG_WARN("kvikio: skipping S3 warmup/upkeep request for '%s': %s",
                          job->redacted_path.c_str(),
                          safe_msg.c_str());
          (void)safe_msg;
        } catch (...) {
        }
        release_slot(idx);
        complete_control_job(job);
        return false;
      }
      ++stats.failures;
      job->error = std::current_exception();
      release_slot(idx);
      complete_control_job(job);
      return false;
    } catch (...) {
      if (is_warm) {
        try {
          KVIKIO_LOG_WARN("kvikio: skipping S3 warmup/upkeep request for '%s': unknown error",
                          job->redacted_path.c_str());
        } catch (...) {
        }
        release_slot(idx);
        complete_control_job(job);
        return false;
      }
      ++stats.failures;
      job->error = std::current_exception();
      release_slot(idx);
      complete_control_job(job);
      return false;
    }
  }

  void submit()
  {
    // A signer or receiver can refill a synchronously failed slot inline. Yield after
    // one window of attempts even if no exchange made it as far as the kernel.
    for (std::size_t left = slots.size(); left && reactor.is_accepting(); --left) {
      int slot = pick_slot();
      if (slot < 0) { break; }
      auto w = next_work(free_slots());
      if (!w) {
        if (!ingest_intake()) { break; }
        w = next_work(free_slots());
        if (!w) { break; }
      }
      if (!reactor.is_accepting()) {
        fail_work(w, canceled_error(), make_canceled_exception("kvikio: HTTP reactor shut down"));
        break;
      }
      if ((w.data != nullptr && w.data->fresh) || (w.ctl != nullptr && w.ctl->fresh_connection)) {
        if (int const empty = pick_empty_slot(); empty >= 0) { slot = empty; }
      }
      auto const idx = static_cast<std::size_t>(slot);
      if (w.ctl != nullptr) {
        start_control(idx, std::move(w.ctl));
        continue;
      }
      if (!w.data->owner->should_continue()) {
        fail_data(w.data, canceled_error());
        continue;
      }
      start_data(idx, std::move(w.data));
    }
  }

  void abort_canceled() noexcept
  {
    // Immediately fail stopped/canceled work waiting in retry heap, ready, pending, and active.
    // Allocation-free: compact `retry_heap` in-place so `noexcept` can never throw `bad_alloc`.
    if (!retry_heap.empty()) {
      bool changed = false;
      for (std::size_t i = 0; i < retry_heap.size();) {
        auto& entry = retry_heap[i];
        bool const data_canceled =
          entry.work.data != nullptr && !entry.work.data->owner->should_continue();
        bool const ctl_canceled =
          entry.work.ctl != nullptr && entry.work.ctl->canceled.load(std::memory_order_acquire);
        if (data_canceled || ctl_canceled) {
          auto removed = std::move(entry);
          if (i + 1U < retry_heap.size()) { entry = std::move(retry_heap.back()); }
          retry_heap.pop_back();
          if (removed.work.data != nullptr) {
            --delayed_data;
            fail_data(removed.work.data, canceled_error());
          } else if (removed.work.ctl != nullptr) {
            ++stats.failures;
            removed.work.ctl->error =
              make_canceled_exception("kvikio: HTTP control request canceled");
            complete_control_job(removed.work.ctl);
          }
          changed = true;
        } else {
          ++i;
        }
      }
      if (changed) {
        std::make_heap(retry_heap.begin(), retry_heap.end(), retry_later);
        arm_retry_timer();
      }
    }

    // Move survivors forward once. Erasing individual middle entries is quadratic.
    auto compact_ops = [&](auto& queue, bool counted) noexcept {
      auto out = queue.begin();
      for (auto it = queue.begin(); it != queue.end(); ++it) {
        if ((*it)->owner->should_continue()) {
          if (out != it) { *out = std::move(*it); }
          ++out;
        } else {
          // Stop can race this sweep. Unbind only on the decision that removes the head.
          if (dynamic_partition != nullptr && &queue == &staging_wait && it == queue.begin()) {
            dynamic_partition->cancel_parked_head();
          }
          if (counted) {
            reactor._queued_bytes.fetch_sub((*it)->logical_bytes, std::memory_order_relaxed);
          }
          fail_data(*it, canceled_error());
        }
      }
      queue.erase(out, queue.end());
    };
    compact_ops(ready_data, false);
    compact_ops(staging_wait, true);
    if (dynamic_partition != nullptr && staging_wait.empty()) {
      dynamic_partition->flush_unused_reservation();
    }
    compact_ops(pending, true);

    if (active_high != nullptr && !active_high->owner->should_continue()) {
      cancel_incoming_node(active_high, canceled_error());
    }
    if (active_low != nullptr && !active_low->owner->should_continue()) {
      cancel_incoming_node(active_low, canceled_error());
    }

    // Compact worker-private queues in a single O(N) out-of-lock pass (partition before firing
    // any user callback). Any reentrant enqueue-then-stop lands in `_intake_mutex` queues and
    // schedules another abort pass on the next iteration.
    auto compact_nodes = [&](IntrusiveNodeQueue& q) noexcept {
      IntrusiveNodeQueue kept{};
      IntrusiveNodeQueue canceled{};
      std::size_t visited = 0;
      while (auto* node = q.pop_front()) {
        ++visited;
        if (!node->owner->should_continue()) {
          canceled.push_back(node);
        } else {
          kept.push_back(node);
        }
      }
      q = kept;
      if (visited != 0U) { record_intake_observer(0U, visited); }
      while (auto* node = canceled.pop_front()) {
        cancel_incoming_node(node, canceled_error());
      }
    };
    compact_nodes(private_high.staged);
    compact_nodes(private_high.unstaged);
    compact_nodes(private_high.deferred);
    compact_nodes(private_low.staged);
    compact_nodes(private_low.unstaged);
    compact_nodes(private_low.deferred);

    auto compact_control = [&](IntrusiveControlQueue& queue) noexcept {
      IntrusiveControlQueue kept{};
      IntrusiveControlQueue canceled{};
      std::size_t visited = 0;
      while (auto job = queue.pop_front()) {
        ++visited;
        if (job->canceled.load(std::memory_order_acquire)) {
          canceled.push_back(std::move(job));
        } else {
          kept.push_back(std::move(job));
        }
      }
      queue.append_from(kept);
      if (visited != 0U) { record_intake_observer(0U, visited); }
      while (auto job = canceled.pop_front()) {
        ++stats.failures;
        job->error = make_canceled_exception("kvikio: HTTP control request canceled");
        complete_control_job(job);
      }
    };
    compact_control(ready_control);
    compact_control(control_private);

    // A queued completion can stop a peer or close the context. Scan live slots last,
    // before poll() can turn a successful CONNECT into a SEND.
    if (reactor.is_accepting()) { abort_active(); }
  }

  void abort_active() noexcept
  {
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (slots[i].data != nullptr && !slots[i].data->owner->should_continue()) {
        transport->abort(i);
      } else if (slots[i].ctl != nullptr &&
                 slots[i].ctl->canceled.load(std::memory_order_acquire)) {
        transport->abort(i);
      }
    }
  }

  void count_status(unsigned status) noexcept
  {
    switch (status / 100U) {
      case 2U: ++stats.responses_2xx; break;
      case 3U: ++stats.responses_3xx; break;
      case 4U: ++stats.responses_4xx; break;
      case 5U: ++stats.responses_5xx; break;
      default: break;
    }
  }

  void retry_data(std::unique_ptr<HttpDataOp> op,
                  net::exchange_result const& result,
                  bool is_auth,
                  std::string const& reason) noexcept
  {
    WorkItem w{std::move(op), {}};
    try {
      auto& d          = *w.data;
      auto const& path = d.object->redacted_path();
      if (!reactor.is_accepting() || !d.owner->should_continue()) {
        auto const error = independent_error(result);
        fail_data(w.data, error ? error : canceled_error());
        return;
      }
      auto const status       = result.meta.status;
      bool const within_total = (d.total_attempts + 1U < cfg.max_retry_attempts);
      bool const within_auth  = (!is_auth) || (d.auth_attempts + 1U < cfg.max_auth_retry_attempts);
      if (!within_total || !within_auth) {
        if (is_auth) {
          fail_data(w.data,
                    std::make_exception_ptr(CredentialError("kvikio: authorization failed (" +
                                                            reason + ") for " + path)));
        } else if (!result.ec && (status == 429U || status == 503U)) {
          fail_data(w.data,
                    std::make_exception_ptr(std::system_error(
                      make_error_code(errc::throttled),
                      "kvikio: throttled after retries (" + reason + ") for " + path)));
        } else {
          fail_data(w.data,
                    std::make_exception_ptr(
                      std::system_error(make_error_code(errc::retries_exhausted),
                                        "kvikio: exhausted retries (" + reason + ") for " + path)));
        }
        return;
      }

      auto const delay = compute_backoff(d.total_attempts, result.meta, cfg);
      try {
        KVIKIO_LOG_WARN("kvikio: retrying HTTP GET for '%s' after %s (attempt %zu/%zu)",
                        path.c_str(),
                        reason.c_str(),
                        d.total_attempts + 1U,
                        cfg.max_retry_attempts);
      } catch (...) {
      }
      ++d.total_attempts;
      if (is_auth) { ++d.auth_attempts; }
      schedule_retry(w, delay);
      if (is_auth) { ++stats.auth_retries; }
    } catch (...) {
      auto const err = std::current_exception();
      fail_work(w, err, err);
    }
  }

  void release_held_slot(ParkedCopy& pc) noexcept
  {
    if (pc.held_slot != ParkedCopy::no_slot) {
      assert(pc.held_slot < slots.size());
      slots[pc.held_slot].held = false;
      pc.held_slot             = ParkedCopy::no_slot;
    }
  }

  CUresult release_copy_event(ParkedCopy& pc,
                              bool destroy_event = false,
                              bool driver_dead   = false) noexcept
  {
    CUevent const ev = std::exchange(pc.copy_event, nullptr);
    if (ev == nullptr || driver_dead) { return CUDA_SUCCESS; }
    if (!destroy_event && !pc.copy_event_owned) {
      int const device_id = pc.copy_device_id >= 0 ? pc.copy_device_id : 0;
      event_pool.release(device_id, ev);
      return CUDA_SUCCESS;
    }
    if (pc.copy_ctx != nullptr) {
      auto const bind_res = cuda_ctx_cache.bind_context(pc.copy_ctx, pc.copy_device_id);
      if (bind_res.rc != CUDA_SUCCESS) { return bind_res.rc; }
    }
    try {
      return kvikio::cudaAPI::instance().EventDestroy(ev);
    } catch (...) {
      return CUDA_ERROR_UNKNOWN;
    }
  }

  CUresult release_copy_context(ParkedCopy& pc, bool driver_dead) noexcept
  {
    if (driver_dead) { cuda_ctx_cache.clear_cache_without_release(); }
    if (!std::exchange(pc.owns_primary_ctx, false)) { return CUDA_SUCCESS; }
    CUcontext const ctx = std::exchange(pc.copy_ctx, nullptr);
    if (driver_dead) { return CUDA_SUCCESS; }
    return cuda_ctx_cache.release_slot_primary(ctx, pc.copy_device);
  }

  void build_h2d_segments(HttpDataOp const& op) noexcept
  {
    auto const& slice            = op.owner->request_slices()[op.slice_index];
    auto const effective_dev_rng = slice.device_range.value_or(slice.range);
    auto* const dev_base         = static_cast<std::uint8_t*>(slice.device_buffer);
    assert(dev_base != nullptr);

    copy_dsts.clear();
    copy_srcs.clear();
    copy_sizes.clear();

    assert(op.device_copy_range.offset >= op.io_rng.offset);
    assert(op.device_copy_range.offset >= effective_dev_rng.offset);
    std::size_t skip      = op.device_copy_range.offset - op.io_rng.offset;
    std::size_t remaining = op.device_copy_range.size;
    std::size_t dst_off   = op.device_copy_range.offset - effective_dev_rng.offset;

    for (auto const& iov : op.iovecs) {
      if (remaining == 0U) { break; }
      if (skip >= iov.iov_len) {
        skip -= iov.iov_len;
        continue;
      }
      auto const avail = iov.iov_len - skip;
      auto const take  = std::min(avail, remaining);
      copy_dsts.push_back(dev_base + dst_off);
      copy_srcs.push_back(static_cast<std::uint8_t const*>(iov.iov_base) + skip);
      copy_sizes.push_back(take);
      dst_off += take;
      remaining -= take;
      skip = 0U;
    }
    assert(remaining == 0U && !copy_dsts.empty());
  }

  void finish_copy_success(ParkedCopy& pc) noexcept
  {
    assert(pc.op != nullptr);
    ++stats.h2d_copies;
    auto op = std::move(pc.op);
    release_held_slot(pc);
    release_staging(*op);

    bool notify_device = false;
    if (op->observer != nullptr && op->needs_h2d) {
      if (op->progress != nullptr && op->progress->track_device) {
        assert(op->device_copy_range.size <= op->progress->device_remaining);
        op->progress->device_remaining -= op->device_copy_range.size;
        notify_device = !op->progress->device_suppressed && (op->progress->device_remaining == 0U);
      } else {
        notify_device = true;
      }
    }

    op->publish_ready_chunks(/*emit_host=*/op->has_host_target, notify_device, ready_scratch);
    auto* const owner = op->owner;
    op.reset();
    owner->on_complete();
    cuda_ctx_cache.mark_user_callback_ran();
  }

  // Stop siblings on first failure, but keep this copy's credit until DMA has stopped.
  // Repeated poll failures must not allocate an exception on every tick.
  bool record_copy_error(ParkedCopy& pc, CUresult rc, char const* context) noexcept
  {
    if (rc == CUDA_SUCCESS) { return false; }
    bool const fatal = is_fatal_report_cuda_error(rc);
    if (pc.copy_error != CUDA_SUCCESS && (!fatal || is_fatal_report_cuda_error(pc.copy_error))) {
      return false;
    }
    pc.copy_error = rc;
    suppress_op_device(*pc.op);
    pc.op->owner->record_error(make_cuda_error(rc, context), fatal);
    return true;
  }

  // Notify only while the copy is still outstanding, outside the coordinator's error lock.
  // A user callback may change the worker's CUDA context. Rebind before the next CUDA query.
  bool report_pending_fault(ParkedCopy& pc, CUresult rc, char const* context) noexcept
  {
    if (!record_copy_error(pc, rc, context)) { return false; }
    auto const& callback = reactor._config.on_cuda_fault;
    if (callback.invoke == nullptr) { return false; }
    callback.invoke(pc.copy_device_id, rc, callback.user_data);
    cuda_ctx_cache.mark_user_callback_ran();
    return true;
  }

  /// Called before any DMA, or once the target event, stream or driver proves DMA has stopped.
  /// Merge cleanup errors before publishing DEVICE or retiring the final credit.
  void settle_device_copy(ParkedCopy& pc, CUresult rc, char const* context) noexcept
  {
    assert(pc.op != nullptr);
    record_copy_error(pc, rc, context);
    bool const driver_dead = is_driver_dead_cuda_error(rc);
    bool const destroy     = pc.copy_error != CUDA_SUCCESS;
    auto const event_rc    = release_copy_event(pc, destroy, driver_dead);
    record_copy_error(pc, event_rc, "release copy event");
    auto const detach_rc =
      release_copy_context(pc, driver_dead || is_driver_dead_cuda_error(event_rc));
    record_copy_error(pc, detach_rc, "release slot CUDA context");
    if (pc.copy_error == CUDA_SUCCESS) {
      finish_copy_success(pc);
      return;
    }

    auto op = std::move(pc.op);
    release_held_slot(pc);
    release_staging(*op);

    if (op->has_host_target) {
      op->publish_ready_chunks(/*emit_host=*/true, /*notify_device=*/false, ready_scratch);
    }

    ++stats.failures;
    publish_stats();
    auto* const owner = op->owner;
    op.reset();
    owner->on_complete();
    cuda_ctx_cache.mark_user_callback_ran();
  }

  void finish_copy_invalid_arg(ParkedCopy& pc, char const* msg) noexcept
  {
    assert(pc.op != nullptr);
    suppress_op_device(*pc.op);
    (void)release_copy_event(pc);
    auto const detach_rc = release_copy_context(pc, /*driver_dead=*/false);

    auto op = std::move(pc.op);
    release_held_slot(pc);
    release_staging(*op);

    if (op->has_host_target) {
      op->publish_ready_chunks(/*emit_host=*/true, /*notify_device=*/false, ready_scratch);
    }

    ++stats.failures;
    publish_stats();
    auto* const owner = op->owner;
    op.reset();
    if (is_fatal_report_cuda_error(detach_rc)) {
      owner->report_error(make_cuda_error(detach_rc, "release slot CUDA context"),
                          /*fatal=*/true);
    } else {
      owner->report_error(make_invalid_arg_error(msg));
    }
    cuda_ctx_cache.mark_user_callback_ran();
  }

  void start_device_copy(std::size_t idx, std::unique_ptr<HttpDataOp> op) noexcept
  {
    assert(op != nullptr && op->needs_h2d);
    if (!reactor.is_accepting() || !op->owner->should_continue()) {
      suppress_op_device(*op);
      release_staging(*op);
      if (op->has_host_target) {
        op->publish_ready_chunks(/*emit_host=*/true, /*notify_device=*/false, ready_scratch);
      }
      ++stats.failures;
      publish_stats();
      auto* const owner = op->owner;
      op.reset();
      owner->report_error(canceled_error());
      cuda_ctx_cache.mark_user_callback_ran();
      return;
    }

    // Pre-reserve all copy scratch vectors AND `copying` BEFORE touching CUDA so no post-launch
    // `std::bad_alloc` can ever orphan an active DMA.
    try {
      auto const iov_count = op->iovecs.size();
      if (copy_dsts.capacity() < iov_count) { copy_dsts.reserve(iov_count); }
      if (copy_srcs.capacity() < iov_count) { copy_srcs.reserve(iov_count); }
      if (copy_sizes.capacity() < iov_count) { copy_sizes.reserve(iov_count); }
      if (copy_dst_scratch.size() < iov_count) { copy_dst_scratch.resize(iov_count); }
      if (copy_src_scratch.size() < iov_count) { copy_src_scratch.resize(iov_count); }
      reserve_one_more(copying);
    } catch (...) {
      auto const err = std::current_exception();
      suppress_op_device(*op);
      release_staging(*op);
      if (op->has_host_target) {
        op->publish_ready_chunks(/*emit_host=*/true, /*notify_device=*/false, ready_scratch);
      }
      ++stats.failures;
      publish_stats();
      auto* const owner = op->owner;
      op.reset();
      owner->report_error(err);
      cuda_ctx_cache.mark_user_callback_ran();
      return;
    }

    ParkedCopy pc{};
    pc.op             = std::move(op);
    pc.copy_device_id = pc.op->device_id >= 0 ? pc.op->device_id : 0;
    pc.copy_stream    = pc.op->stream;

    int const device_id   = pc.copy_device_id;
    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      settle_device_copy(pc, CUDA_ERROR_NO_DEVICE, "cudaAPI");
      return;
    }

    // Pre-launch: bind target device primary context and validate stream/capture/pinnedness.
    auto const primary = cuda_ctx_cache.acquire_primary(device_id);
    if (primary.rc != CUDA_SUCCESS) {
      settle_device_copy(pc, primary.rc, "cuDevicePrimaryCtxRetain");
      return;
    }

    bool const named_stream = !kvikio::is_default_cuda_stream(pc.copy_stream);
    pc.copy_ctx             = primary.ctx;
    pc.copy_device          = primary.device;
    pc.owns_primary_ctx     = primary.slot_owned;
    // Keep the number of pooled loans bounded. Overflow events must go through the
    // checked destroy path rather than the event pool's best-effort eviction.
    pc.copy_event_owned = primary.slot_owned || copying.size() >= max_events_per_bucket;
    auto const bind_res =
      cuda_ctx_cache.bind_context(primary.ctx, device_id, /*verify_current=*/!named_stream);
    if (bind_res.rc != CUDA_SUCCESS) {
      settle_device_copy(pc, bind_res.rc, "bind worker CUDA context");
      return;
    }

    if (named_stream) {
      CUcontext stream_ctx{nullptr};
      auto const ctx_rc = cuda->StreamGetCtx(pc.copy_stream, &stream_ctx);
      if (ctx_rc != CUDA_SUCCESS) {
        settle_device_copy(pc, ctx_rc, "cuStreamGetCtx");
        return;
      }
      if (stream_ctx != primary.ctx) {
        settle_device_copy(
          pc,
          CUDA_ERROR_INVALID_CONTEXT,
          "cuStreamGetCtx: named stream must belong to target device primary context");
        return;
      }
    }

    if (auto const cap_rc = check_stream_not_capturing(*cuda, pc.copy_stream);
        cap_rc != CUDA_SUCCESS) {
      settle_device_copy(pc, cap_rc, "cuStreamIsCapturing");
      return;
    }

    build_h2d_segments(*pc.op);
    if (pc.op->has_host_target) {
      if (auto const pin_rc = check_h2d_srcs_pinned(*cuda, copy_srcs, copy_sizes);
          pin_rc != CUDA_SUCCESS) {
        if (pin_rc == CUDA_ERROR_INVALID_VALUE) {
          finish_copy_invalid_arg(
            pc, "kvikio: dual-target slice requires CUDA page-locked (pinned) host memory");
        } else {
          settle_device_copy(pc, pin_rc, "cuMemHostGetFlags");
        }
        return;
      }
    }

    CUevent ev{nullptr};
    CUresult const ev_rc = pc.copy_event_owned ? cuda->EventCreate(&ev, CU_EVENT_DISABLE_TIMING)
                                               : event_pool.acquire(device_id, ev);
    if (ev_rc != CUDA_SUCCESS) {
      settle_device_copy(pc, ev_rc, "cuEventCreate");
      return;
    }

    // Alias translation may fail before the first driver copy. Only a copy attempt can leave
    // this copy's buffers in use, including a partially submitted batch on the fallback path.
    pc.copy_event = ev;
    bool attempted{};
    auto copy_rc = kvikio::detail::submit_memcpy_batch(copy_dsts,
                                                       copy_srcs,
                                                       copy_sizes,
                                                       pc.copy_stream,
                                                       copy_dst_scratch,
                                                       copy_src_scratch,
                                                       attempted,
                                                       primary.needs_host_alias);
    if (!attempted) {
      settle_device_copy(pc, copy_rc, "prepare CUDA copy");
      return;
    }
    char const* copy_op = "cuMemcpyBatchAsync";
    if (copy_rc == CUDA_SUCCESS) {
      copy_op = "cuEventRecord";
      try {
        copy_rc = cuda->EventRecord(ev, pc.copy_stream);
      } catch (...) {
        copy_rc = CUDA_ERROR_UNKNOWN;
      }
    }
    if (copy_rc == CUDA_SUCCESS) {
      pc.poll_mode = CopyPollMode::EVENT_QUERY;
    } else {
      if (is_fatal_cuda_error(copy_rc)) {
        settle_device_copy(pc, copy_rc, copy_op);
        return;
      }
      if (copy_rc == CUDA_ERROR_INVALID_CONTEXT) { cuda_ctx_cache.mark_user_callback_ran(); }
      pc.poll_mode = CopyPollMode::STREAM_QUERY;
      report_pending_fault(pc, copy_rc, copy_op);
    }

    if (cfg.hold_slot_during_copy) {
      slots[idx].held = true;
      pc.held_slot    = idx;
    }
    assert(copying.size() < copying.capacity());
    copying.push_back(std::move(pc));
  }

  [[nodiscard]] bool try_complete_copy(ParkedCopy& pc) noexcept
  {
    // Another copy or callback can consume the worker-wide dirty flag between polls of this event.
    bool const verify_current =
      kvikio::is_default_cuda_stream(pc.copy_stream) || pc.poll_mode == CopyPollMode::RECHECK_EVENT;
    auto const bind_res =
      cuda_ctx_cache.bind_context(pc.copy_ctx, pc.copy_device_id, verify_current);
    if (bind_res.rc != CUDA_SUCCESS) {
      // A failed switch can report an asynchronous error from the previous context.
      // Only driver-wide death proves that this copy's DMA has stopped here.
      if (bind_res.driver_dead) {
        settle_device_copy(pc, bind_res.rc, "bind worker CUDA context");
        return true;
      }
      report_pending_fault(pc, bind_res.rc, "bind worker CUDA context");
      return false;
    }

    kvikio::cudaAPI* cuda = nullptr;
    try {
      cuda = &kvikio::cudaAPI::instance();
    } catch (...) {
      return false;
    }

    if (pc.poll_mode != CopyPollMode::STREAM_QUERY) {
      pc.poll_mode     = CopyPollMode::EVENT_QUERY;
      auto const ev_rc = cuda->EventQuery(pc.copy_event);
      if (ev_rc == CUDA_ERROR_NOT_READY) { return false; }
      if (ev_rc == CUDA_SUCCESS || is_fatal_cuda_error(ev_rc)) {
        settle_device_copy(pc, ev_rc, "cuEventQuery");
        return true;
      }
      if (ev_rc == CUDA_ERROR_INVALID_CONTEXT) {
        cuda_ctx_cache.mark_user_callback_ran();
        if (!bind_res.freshly_bound) {
          pc.poll_mode = CopyPollMode::RECHECK_EVENT;
          return false;
        }
      }
      // Keep polling the recorded event. The stream may contain unrelated later work.
      // If the event keeps failing, a successful query of the same stream also proves safety.
      if (report_pending_fault(pc, ev_rc, "cuEventQuery")) { return false; }
    }

    auto const stream_rc = cuda->StreamQuery(pc.copy_stream);
    if (stream_rc == CUDA_SUCCESS || is_fatal_cuda_error(stream_rc)) {
      settle_device_copy(pc, stream_rc, "cuStreamQuery");
      return true;
    }
    if (stream_rc != CUDA_ERROR_NOT_READY) { report_pending_fault(pc, stream_rc, "cuStreamQuery"); }
    if (stream_rc == CUDA_ERROR_INVALID_CONTEXT) { cuda_ctx_cache.mark_user_callback_ran(); }
    return false;
  }

  void poll_copy_completions() noexcept
  {
    if (copying.empty()) { return; }
    std::size_t write_idx = 0;
    for (std::size_t read_idx = 0; read_idx < copying.size(); ++read_idx) {
      if (!try_complete_copy(copying[read_idx])) {
        if (write_idx != read_idx) { copying[write_idx] = std::move(copying[read_idx]); }
        ++write_idx;
      }
    }
    copying.resize(write_idx);
  }

  void finish_data(std::size_t idx, net::exchange_result& r)
  {
    auto& slot        = slots[idx];
    auto& d           = *slot.data;
    auto const& obj   = *d.object;
    auto const ec     = r.ec;
    auto const status = static_cast<unsigned>(r.meta.status);
    auto const io_rng = d.io_rng;

    // 1. Free retry on stale keep-alive connection that closed before any response byte.
    if (ec == make_error_code(errc::stale_connection) && !d.stale_retried) {
      if (!reactor.is_accepting() || !d.owner->should_continue()) {
        if (auto const raw = independent_error(r); raw) {
          fail_data(slot.data,
                    std::make_exception_ptr(std::system_error(
                      raw, "kvikio: " + raw.message() + " for " + obj.redacted_path())));
        } else {
          fail_data(slot.data, canceled_error());
        }
        return;
      }
      d.stale_retried = true;
      d.fresh         = true;
      ++stats.stale_retries;
      push_ready(WorkItem{std::move(slot.data), {}}, /*front=*/true);
      return;
    }

    auto const expected_etag = obj.etag();
    auto observed_etag_str   = [&]() -> std::string {
      if (r.meta.etag_match == etag_match_state::matched) { return std::string{expected_etag}; }
      if (!r.full_etag.empty()) { return r.full_etag; }
      return std::string{r.meta.etag.view()};
    };

    // 3. HTTP 412 Precondition Failed (including stalled error body): terminal ObjectChangedError.
    if (!ec && status == 412U) {
      fail_data(slot.data,
                std::make_exception_ptr(ObjectChangedError(
                  std::string{obj.path()}, std::string{expected_etag}, observed_etag_str())));
      return;
    }

    bool const full_object   = (io_rng.offset == 0 && io_rng.size == obj.size());
    bool const range_status  = (status == 206U) || (status == 200U && full_object);
    bool const complete_body = r.body_complete && r.body_bytes == io_rng.size;

    // A complete length-framed head remains authoritative even if the body transfer failed.
    bool const have_head = !ec || r.meta.body == framing::length;

    // 4. 206 Partial Content Content-Range validation.
    if (have_head && status == 206U) {
      auto const& cr        = r.meta.range;
      auto const want_first = static_cast<std::uint64_t>(io_rng.offset);
      auto const want_last  = want_first + io_rng.size - 1U;
      if (!cr.has_value() || cr->unsatisfied) {
        fail_data(slot.data,
                  std::make_exception_ptr(std::system_error(
                    make_error_code(errc::content_range_mismatch),
                    "kvikio: 206 missing or unsatisfied Content-Range (" +
                      describe_content_range(r.meta) + ") for " + obj.redacted_path())));
        return;
      }
      if (cr->complete != unknown_length && cr->complete != obj.size()) {
        fail_data(slot.data,
                  std::make_exception_ptr(ObjectChangedError(
                    std::string{obj.path()}, std::string{expected_etag}, observed_etag_str())));
        return;
      }
      if (cr->complete == unknown_length || cr->first != want_first || cr->last != want_last ||
          cr->complete != obj.size()) {
        fail_data(
          slot.data,
          std::make_exception_ptr(std::system_error(
            make_error_code(errc::content_range_mismatch),
            "kvikio: 206 Content-Range mismatch (got '" + describe_content_range(r.meta) +
              "', requested bytes " + std::to_string(want_first) + "-" + std::to_string(want_last) +
              "/" + std::to_string(obj.size()) + ") for " + obj.redacted_path())));
        return;
      }
      if (!r.meta.content_length.has_value() || *r.meta.content_length != io_rng.size) {
        fail_data(
          slot.data,
          std::make_exception_ptr(std::system_error(
            make_error_code(errc::http_length_mismatch),
            "kvikio: 206 Content-Length mismatch (got " +
              (r.meta.content_length.has_value() ? std::to_string(*r.meta.content_length)
                                                 : std::string{"<missing>"}) +
              ", expected " + std::to_string(io_rng.size) + ") for " + obj.redacted_path())));
        return;
      }
    }

    // 5. 200 OK validation: only valid for full-object reads with matching total length.
    if (have_head && status == 200U) {
      if (!full_object) {
        fail_data(slot.data,
                  std::make_exception_ptr(std::system_error(
                    make_error_code(errc::range_ignored),
                    "kvikio: server ignored Range header for " + obj.redacted_path())));
        return;
      }
      if (!r.meta.content_length.has_value()) {
        fail_data(slot.data,
                  std::make_exception_ptr(std::system_error(
                    make_error_code(errc::http_length_mismatch),
                    "kvikio: 200 response missing Content-Length for " + obj.redacted_path())));
        return;
      }
      if (*r.meta.content_length != obj.size()) {
        fail_data(slot.data,
                  std::make_exception_ptr(ObjectChangedError(
                    std::string{obj.path()}, std::string{expected_etag}, observed_etag_str())));
        return;
      }
    }

    // 6. Strong ETag validation on 206/200 (in-place untruncated match via `response_parser`).
    if (have_head && range_status && !expected_etag.empty() &&
        r.meta.etag_match != etag_match_state::matched) {
      fail_data(slot.data,
                std::make_exception_ptr(ObjectChangedError(
                  std::string{obj.path()}, std::string{expected_etag}, observed_etag_str())));
      return;
    }

    if (ec == std::errc::operation_canceled || ec == make_error_code(errc::operation_canceled)) {
      fail_data(slot.data, canceled_error());
      return;
    }

    // 7. Full acceptance -> launch async H2D if needed, else publish ready chunks and settle
    // credit.
    if (!ec && range_status && complete_body) {
      ++stats.gets;
      stats.get_bytes += io_rng.size;
      if (d.needs_h2d) {
        auto op = std::move(slot.data);
        start_device_copy(idx, std::move(op));
        return;
      }
      d.publish_ready_chunks(/*emit_host=*/true, /*notify_device=*/false, ready_scratch);
      auto* const owner = d.owner;
      release_staging(d);
      slot.data.reset();
      owner->on_complete();
      cuda_ctx_cache.mark_user_callback_ran();
      return;
    }

    // 8. Retry classification (single unified total cap + auth sub-cap).
    bool const short_read = (!ec && range_status && !complete_body);
    bool const transient_retriable =
      short_read || (ec && is_retriable(ec)) || (!ec && is_retriable_status(status));
    bool auth_retriable = false;
    if (!ec && (status == 401U || status == 403U)) {
      auth_retriable = obj.origin_kind() == RemoteObjectImpl::OriginKind::S3;
      if (!auth_retriable && cfg.authorizer != nullptr) {
        cuda_ctx_cache.mark_user_callback_ran();
        auth_retriable = cfg.authorizer->handles_url_auth();
      }
    }
    auto const reason = ec           ? ec.message()
                        : short_read ? std::string{"short read"}
                                     : ("HTTP " + std::to_string(status));

    // 9. If stopped, suppress retries while preserving independent primary I/O errors (e.g.
    //    `ECONNRESET`) and terminal HTTP failures (`404`/`400`/`416`/`3xx`) over cancellation;
    //    retriable timeouts, short reads, and retriable HTTP status responses settle as canceled.
    if (!reactor.is_accepting() || !d.owner->should_continue()) {
      auto const stop_ec = independent_error(r);
      if (stop_ec) {
        fail_data(slot.data,
                  std::make_exception_ptr(std::system_error(
                    stop_ec, "kvikio: " + stop_ec.message() + " for " + obj.redacted_path())));
      } else if (is_cancelable_local_ec(ec) || short_read || transient_retriable ||
                 auth_retriable || status == 0U) {
        fail_data(slot.data, canceled_error());
      } else {
        fail_data(slot.data,
                  std::make_exception_ptr(std::system_error(
                    make_http_error(status),
                    "kvikio: HTTP " + std::to_string(status) + " for " + obj.redacted_path())));
      }
      return;
    }

    if (transient_retriable) {
      retry_data(std::move(slot.data), r, /*is_auth=*/false, reason);
      return;
    }
    if (auth_retriable) {
      retry_data(std::move(slot.data), r, /*is_auth=*/true, reason);
      return;
    }

    // 10. Non-retriable failure.
    if (ec) {
      fail_data(slot.data,
                std::make_exception_ptr(std::system_error(
                  ec, "kvikio: " + ec.message() + " for " + obj.redacted_path())));
    } else if (status != 0U) {
      fail_data(slot.data,
                std::make_exception_ptr(std::system_error(
                  make_http_error(status),
                  "kvikio: HTTP " + std::to_string(status) + " for " + obj.redacted_path())));
    } else {
      fail_data(slot.data,
                std::make_exception_ptr(std::runtime_error("kvikio: HTTP GET failed (" + reason +
                                                           ") for " + obj.redacted_path())));
    }
  }

  void finish_control(std::size_t idx, net::exchange_result& r) noexcept
  {
    WorkItem w{{}, std::move(slots[idx].ctl)};
    release_slot(idx);
    // poll() retains its returned vector until the next pass, which may be after a long
    // idle wait. Drop failed attempts before notifying the caller or reusing a probe lease.
    if (r.ec || is_retriable_status(r.meta.status)) { std::vector<char>{}.swap(r.body); }
    try {
      auto& job = *w.ctl;
      if (job.kind == HttpControlJob::Kind::WARM) {
        if ((r.ec || r.meta.status != 200U) && reactor.is_accepting()) {
          try {
            KVIKIO_LOG_WARN("kvikio: S3 warmup/upkeep failed for '%s' (HTTP %u, error %d)",
                            job.redacted_path.c_str(),
                            static_cast<unsigned>(r.meta.status),
                            r.ec.value());
          } catch (...) {
          }
        }
        complete_control_job(w.ctl);
        return;
      }
      if (r.ec == make_error_code(errc::stale_connection) && !job.stale_retried) {
        if (!reactor.is_accepting() || job.canceled.load(std::memory_order_acquire)) {
          ++stats.failures;
          if (auto const raw = independent_error(r); raw) {
            r.ec       = raw;
            job.ec     = raw;
            job.result = std::move(r);
          } else {
            job.error = make_canceled_exception("kvikio: HTTP control request canceled");
          }
          complete_control_job(w.ctl);
          return;
        }
        job.stale_retried    = true;
        job.fresh_connection = true;
        ++stats.stale_retries;
        push_ready(std::move(w), /*front=*/true);
        return;
      }

      if (r.ec == std::errc::operation_canceled ||
          r.ec == make_error_code(errc::operation_canceled)) {
        ++stats.failures;
        job.error = make_canceled_exception("kvikio: HTTP control request canceled");
        complete_control_job(w.ctl);
        return;
      }

      // Control plane retries stale keep-alive (1x free above) and transient failures only.
      // 401/403 surface immediately as HTTP status errors (never auth-retried or rewritten to
      // CredentialError).
      auto const status    = static_cast<unsigned>(r.meta.status);
      bool const transient = (r.ec && is_retriable(r.ec)) || (!r.ec && is_retriable_status(status));
      if (transient) {
        if (!reactor.is_accepting() || job.canceled.load(std::memory_order_acquire)) {
          ++stats.failures;
          auto const stop_ec = independent_error(r);
          if (stop_ec) {
            r.ec       = stop_ec;
            job.ec     = stop_ec;
            job.result = std::move(r);
          } else {
            job.error = make_canceled_exception("kvikio: HTTP control request canceled");
          }
          complete_control_job(w.ctl);
          return;
        }
        job.last_error = r.ec ? r.ec.message() : ("HTTP " + std::to_string(status));
        if (job.attempt + 1U < cfg.max_retry_attempts) {
          try {
            KVIKIO_LOG_WARN("kvikio: retrying HTTP control request for '%s' after %s (%zu/%zu)",
                            job.redacted_path.c_str(),
                            job.last_error.c_str(),
                            job.attempt + 1U,
                            cfg.max_retry_attempts);
          } catch (...) {
          }
          auto const delay = compute_backoff(job.attempt, r.meta, cfg);
          ++job.attempt;
          schedule_retry(w, delay);
          return;
        }
        job.exhausted = true;
      }

      if (job.exhausted) {
        ++stats.failures;
        if (!r.ec && (status == 429U || status == 503U)) {
          job.ec    = make_error_code(errc::throttled);
          job.error = std::make_exception_ptr(std::system_error(
            job.ec,
            "kvikio: throttled after retries (" + job.last_error + ") for " + job.redacted_path));
        } else {
          job.ec    = make_error_code(errc::retries_exhausted);
          job.error = std::make_exception_ptr(std::system_error(
            job.ec, "kvikio: exhausted retries (" + job.last_error + ") for " + job.redacted_path));
        }
        job.result = std::move(r);
        complete_control_job(w.ctl);
        return;
      }

      bool ok = false;
      if (job.kind == HttpControlJob::Kind::HEAD) {
        ok = !r.ec && status == 200U;
      } else if (job.kind == HttpControlJob::Kind::LIST) {
        ok = !r.ec && status == 200U;
      } else if (job.kind == HttpControlJob::Kind::PROBE) {
        ok = !r.ec && (status == 206U || status == 200U || status == 416U);
      }
      if (ok) {
        if (job.kind == HttpControlJob::Kind::HEAD) { ++stats.heads; }
        ++stats.control_requests;
      } else {
        ++stats.failures;
      }
      job.ec     = r.ec;
      job.result = std::move(r);
      complete_control_job(w.ctl);
    } catch (...) {
      auto const err = std::current_exception();
      fail_work(w, err, err);
    }
  }

  void process_completions()
  {
    auto& completed = transport->poll();
    // An unaccepted submission failed with the ring, not a retryable per-request failure.
    // Keep the slots owned by drain(), including any still in the kernel.
    if (transport->ring_faulted()) { return; }
    if (transport->take_watch_events()) { drain_event_or_timer_fd(reactor._wakeup_fd); }
    for (auto& c : completed) {
      auto& slot = slots[c.slot];
      count_status(c.result.meta.status);
      if (slot.data != nullptr) {
        assert(inflight > 0);
        --inflight;
        try {
          finish_data(c.slot, c.result);
        } catch (...) {
          fail_data(slot.data, std::current_exception());
        }
        release_slot(c.slot);
      } else if (slot.ctl != nullptr) {
        finish_control(c.slot, c.result);
      }
    }
  }

  [[nodiscard]] bool has_immediate_local_work() const noexcept
  {
    bool const free_slot = (pick_slot() >= 0);
    if (!free_slot) { return false; }
    if (!ready_data.empty() || has_runnable_active_data() || has_runnable_private_data()) {
      return true;
    }
    if (ready_control.empty() && control_private.empty()) { return false; }
    return !has_any_waiting_data() ||
           active_control_slots() < std::max<std::size_t>(1U, slots.size() / 2U);
  }

  void maybe_warm() noexcept
  {
    std::string bucket;
    {
      std::lock_guard lock{reactor._intake_mutex};
      if (!reactor._warm_requested) { return; }
      reactor._warm_requested = false;
      bucket                  = std::move(reactor._warm_bucket);
      reactor._warm_bucket.clear();
      if (has_incoming_data_locked()) { return; }
    }
    if (bucket.empty() || cfg.authorizer == nullptr || has_retry() || !pending.empty() ||
        !staging_wait.empty() || active_high != nullptr || active_low != nullptr ||
        !private_high.empty() || !private_low.empty()) {
      return;
    }
    try {
      if (auto const violation = check_s3_static_headers(cfg.default_headers);
          violation.has_value()) {
        KVIKIO_LOG_WARN(
          "kvikio: skipping S3 warmup for 's3://%s/': %s", bucket.c_str(), violation->c_str());
        return;
      }

      last_s3_bucket = bucket;

      auto const static_hdrs = merge_headers(cfg.default_headers, {});

      // Keep the most recently used idle connection available for demand. A speculative
      // LIST can stall indefinitely when control timeouts are disabled.
      auto const now = clock_type::now();
      auto reserve   = slots.size();
      auto available = slots.size();
      for (std::size_t i = 0; i < slots.size(); ++i) {
        if (!slots[i].free() || transport->busy(i)) { continue; }
        available = i;
        if (transport->established(i) &&
            (reserve == slots.size() ||
             transport->idle_since(i) > transport->idle_since(reserve))) {
          reserve = i;
        }
      }
      // A GET can close the reserved connection while a prior LIST is still in flight.
      // Preserve a disconnected slot in that case, but allow a full cold-start warmup.
      if (reserve == slots.size() && active_control_slots() != 0U) { reserve = available; }
      for (std::size_t i = 0; i < slots.size(); ++i) {
        // Signing the previous warmup may itself have enqueued a read.
        if (reactor.queued_bytes() != 0U || !reactor.is_accepting()) { break; }
        if (i == reserve || !slots[i].free() || transport->busy(i)) { continue; }
        bool const established = transport->established(i);
        if (established && !transport->connection_aging(i, now)) { continue; }
        try {
          auto job               = std::make_shared<HttpControlJob>();
          job->kind              = HttpControlJob::Kind::WARM;
          job->origin            = RemoteObjectImpl::OriginKind::S3;
          job->bucket            = bucket;
          job->query             = "list-type=2&max-keys=0";
          job->redacted_path     = "s3://" + bucket + "/";
          job->static_headers    = static_hdrs;
          job->capture_full_etag = false;
          job->fresh_connection  = established;
          if (!start_control(i, std::move(job))) { break; }
          ++stats.warmups;
        } catch (...) {
          break;
        }
      }
    } catch (...) {
    }
  }

  // An overdue idle slot must not force zero-time waits when upkeep is suppressed.
  [[nodiscard]] bool upkeep_eligible() const noexcept
  {
    return cfg.upkeep_http1 && cfg.upkeep_interval.count() > 0 && !last_s3_bucket.empty() &&
           cfg.authorizer != nullptr && !has_retry() && !has_runnable_active_data() &&
           private_high.empty() && private_low.empty() && reactor.queued_bytes() == 0U &&
           reactor.is_accepting() &&
           (slots.size() == 1U || active_control_slots() + 1U < slots.size());
  }

  void maybe_upkeep() noexcept
  {
    if (!upkeep_eligible()) { return; }
    auto const now = clock_type::now();
    if (now < upkeep_retry_after) { return; }
    try {
      if (auto const violation = check_s3_static_headers(cfg.default_headers);
          violation.has_value()) {
        try {
          KVIKIO_LOG_WARN("kvikio: skipping S3 upkeep_http1 for 's3://%s/': %s",
                          last_s3_bucket.c_str(),
                          violation->c_str());
        } catch (...) {
        }
        upkeep_retry_after = now + cfg.upkeep_interval;
        return;
      }

      std::size_t const n = slots.size();
      for (std::size_t step = 0; step < n; ++step) {
        std::size_t const idx = (upkeep_cursor + step) % n;
        if (!slots[idx].free() || transport->busy(idx) || !transport->established(idx)) {
          continue;
        }
        auto const idle_age = now - transport->idle_since(idx);
        if (idle_age < cfg.upkeep_interval) { continue; }

        upkeep_cursor          = (idx + 1U) % n;
        auto job               = std::make_shared<HttpControlJob>();
        job->kind              = HttpControlJob::Kind::WARM;
        job->origin            = RemoteObjectImpl::OriginKind::S3;
        job->bucket            = last_s3_bucket;
        job->query             = "list-type=2&max-keys=0";
        job->redacted_path     = "s3://" + last_s3_bucket + "/";
        job->static_headers    = merge_headers(cfg.default_headers, {});
        job->capture_full_etag = false;
        if (start_control(idx, std::move(job))) {
          ++stats.upkeeps;
        } else {
          upkeep_retry_after = now + cfg.upkeep_interval;
        }
        break;
      }
    } catch (...) {
      upkeep_retry_after = now + cfg.upkeep_interval;
    }
  }

  [[nodiscard]] std::chrono::microseconds upkeep_timeout_us() const noexcept
  {
    if (!upkeep_eligible()) { return std::chrono::microseconds{-1}; }
    auto const now = clock_type::now();
    std::optional<clock_type::time_point> earliest;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      if (!slots[i].free() || transport->busy(i) || !transport->established(i)) { continue; }
      auto const due = std::max(transport->idle_since(i) + cfg.upkeep_interval, upkeep_retry_after);
      if (!earliest.has_value() || due < *earliest) { earliest = due; }
    }
    if (!earliest.has_value()) { return std::chrono::microseconds{-1}; }
    if (*earliest <= now) { return std::chrono::microseconds{0}; }
    return std::max(std::chrono::microseconds{1},
                    std::chrono::duration_cast<std::chrono::microseconds>(*earliest - now));
  }

  void wait_for_events()
  {
    maybe_reclaim_idle_staging();
    auto const snapshot      = snapshot_stats();
    bool abort_pending       = false;
    bool should_sleep        = !has_immediate_local_work();
    bool const free_slot     = should_sleep && (pick_slot() >= 0);
    bool stopped_before_wait = false;
    {
      std::lock_guard lock{reactor._intake_mutex};
      reactor._published_stats = snapshot;
      // Both EPOLL flush() and URING wait(0) would submit a still-revocable SEND.
      if (reactor._stop_requested) {
        stopped_before_wait = true;
      } else {
        abort_pending = reactor._abort_requested;
        bool const reclaim_pending =
          dynamic_partition != nullptr && dynamic_partition->has_unhandled_reclaim_request();
        if (!should_sleep || abort_pending || reactor._warm_requested || reclaim_pending) {
          should_sleep = false;
        } else if (free_slot &&
                   (!reactor._control_incoming.empty() || has_incoming_data_locked())) {
          should_sleep = false;
        } else {
          reactor._sleeping = true;
        }
      }
    }
    record_intake_observer(1U, 0U);
    if (stopped_before_wait) { return; }

    auto clear_sleeping = [&]() noexcept {
      if (should_sleep) {
        std::lock_guard lock{reactor._intake_mutex};
        reactor._sleeping = false;
      }
    };

    // Revoke stopped slots first. Keep flushing other slots even under continuous aborts.
    if (abort_pending) { abort_active(); }
    if (!uring_wait) {
      transport->flush();
      if (transport->ring_faulted()) {
        clear_sleeping();
        return;
      }
    }
    if (!should_sleep) {
      if (uring_wait && reactor.is_accepting()) { transport->wait(std::chrono::microseconds{0}); }
      return;
    }

    std::chrono::microseconds timeout_us = transport->timeout_us();
    if (!copying.empty()) {
      auto const poll_us = std::max(std::chrono::microseconds{1}, cfg.copy_poll_interval);
      timeout_us         = (timeout_us.count() < 0) ? poll_us : std::min(timeout_us, poll_us);
    }
    if (auto const upkeep_us = upkeep_timeout_us(); upkeep_us.count() >= 0) {
      timeout_us = (timeout_us.count() < 0) ? upkeep_us : std::min(timeout_us, upkeep_us);
    }
    // Bound EPOLL too, in case the sandbox allows creating but not arming the retry timer.
    if (!retry_heap.empty()) {
      auto const now = clock_type::now();
      auto const due =
        retry_heap.front().due > now
          ? std::chrono::duration_cast<std::chrono::microseconds>(retry_heap.front().due - now)
          : std::chrono::microseconds{0};
      timeout_us = (timeout_us.count() < 0) ? due : std::min(timeout_us, due);
    }
    if (dynamic_partition != nullptr && dynamic_partition->has_pending_reclaim_timer()) {
      auto const rem = dynamic_partition->time_until_reclaim(clock_type::now());
      if (rem.has_value()) {
        if (*rem <= std::chrono::nanoseconds{0}) {
          clear_sleeping();
          maybe_reclaim_idle_staging();
          return;
        }
        auto const rem_us = std::max(std::chrono::microseconds{1},
                                     std::chrono::duration_cast<std::chrono::microseconds>(*rem));
        timeout_us        = (timeout_us.count() < 0) ? rem_us : std::min(timeout_us, rem_us);
      }
    }
    if (dynamic_partition != nullptr && dynamic_partition->is_peer_waiting()) {
      auto const rem = dynamic_partition->time_until_peer_wait_recheck(clock_type::now());
      if (rem.has_value()) {
        if (*rem <= std::chrono::nanoseconds{0}) {
          clear_sleeping();
          return;
        }
        auto const rem_us = std::max(std::chrono::microseconds{1},
                                     std::chrono::duration_cast<std::chrono::microseconds>(*rem));
        timeout_us        = (timeout_us.count() < 0) ? rem_us : std::min(timeout_us, rem_us);
      }
    }

    ++stats.waits;
    if (uring_wait) {
      if (auto const obs = g_uring_wait_observer.load(std::memory_order_acquire); obs != nullptr) {
        constexpr std::int64_t k_max_us_for_ns = std::numeric_limits<std::int64_t>::max() / 1'000LL;
        auto const obs_ns =
          timeout_us.count() < 0
            ? -1LL
            : (std::min<std::int64_t>(timeout_us.count(), k_max_us_for_ns) * 1'000LL);
        obs(obs_ns);
      }
      transport->wait(timeout_us);
      clear_sleeping();
      return;
    }

    if (timeout_us.count() == 0) {
      clear_sleeping();
      return;
    }

    timespec ts{};
    timespec const* tsp = nullptr;
    if (timeout_us.count() > 0) {
      ts.tv_sec  = timeout_us.count() / 1'000'000LL;
      ts.tv_nsec = (timeout_us.count() % 1'000'000LL) * 1000LL;
      tsp        = &ts;
    }
    std::array<epoll_event, 8> events{};
    int const n           = epoll_wait_precise(epoll_fd.get(), events, tsp);
    int const saved_errno = (n < 0) ? errno : 0;
    clear_sleeping();
    if (n < 0 && saved_errno != EINTR) {
      throw std::system_error(saved_errno, std::generic_category(), "kvikio: epoll_pwait2 failed");
    }
    for (int i = 0; i < n; ++i) {
      int const fd = events[static_cast<std::size_t>(i)].data.fd;
      if (fd == reactor._wakeup_fd || fd == retry_timer_fd.get()) { drain_event_or_timer_fd(fd); }
    }
  }

  [[nodiscard]] HttpTransportStats snapshot_stats() const noexcept
  {
    auto s = stats;
    if (transport != nullptr) {
      auto const& t            = transport->counters();
      s.established            = transport->established_count();
      s.connects               = t.connects;
      s.connect_failures       = t.connect_failures;
      s.handshakes             = t.handshakes;
      s.ktls_sessions          = t.ktls_sessions;
      s.userspace_tls_sessions = t.userspace_tls_sessions;
      s.ktls_fallbacks         = t.ktls_fallbacks;
      s.reused                 = t.reused;
      s.closed                 = t.closed;
      s.idle_closes            = t.idle_closes;
      s.dead_closes            = t.dead_closes;
      s.stale_failures         = t.stale_failures;
      s.sends                  = t.sends;
      s.recvs                  = t.recvs;
      s.bytes_sent             = t.bytes_sent;
      s.recv_direct_bytes      = t.recv_direct_bytes;
      s.recv_scratch_bytes     = t.recv_scratch_bytes;
      s.timeouts               = t.timeouts;
      s.stalls                 = t.stalls;
      s.net_errors             = t.errors;
      s.control_records        = t.control_records;
      s.mtu_rejects            = t.mtu_rejects;
      s.mtu_fallbacks          = t.mtu_fallbacks;
      s.mss_min                = t.mss_min;
      s.mss_max                = t.mss_max;
    }

    return s;
  }

  // Cold synchronous completions need their snapshot before notifying the caller.
  void publish_stats() noexcept
  {
    auto const snapshot = snapshot_stats();
    std::lock_guard lock{reactor._intake_mutex};
    reactor._published_stats = snapshot;
  }

  // shutdown() discards CQE results. Cancel through the ordinary completion path first so
  // independent errors and already received terminal headers survive concurrent close().
  void drain_exchanges()
  {
    transport->abort_all();
    auto backoff = std::chrono::microseconds{500};
    while (inflight != 0 || active_control_slots() != 0) {
      transport->flush();
      if (auto const hook = g_transport_test_hook.load(std::memory_order_acquire)) {
        (void)hook(*transport, /*is_init=*/false);
      }
      auto const before = inflight + active_control_slots() + copying.size();
      process_completions();
      poll_copy_completions();
      if (transport->ring_faulted()) {
        throw std::system_error(transport->ring_fault_error(), "kvikio: HTTP drain failed");
      }
      if (inflight == 0 && active_control_slots() == 0) { break; }
      if (inflight + active_control_slots() + copying.size() < before) {
        backoff = std::chrono::microseconds{500};
      }
      transport->wait(backoff);
      backoff = std::min(backoff * 2, std::chrono::microseconds{50'000});
    }
  }

  void drain(std::exception_ptr failure) noexcept
  {
    {
      std::lock_guard lock{reactor._intake_mutex};
      reactor._accepting = false;
      reactor._accepting_hint.store(false, std::memory_order_release);
      if (failure != nullptr && reactor._fatal_error == nullptr) { reactor._fatal_error = failure; }
    }

    if (!failure) {
      try {
        drain_exchanges();
      } catch (...) {
        failure = std::current_exception();
      }
    }
    // A faulted ring must never submit again. Keep polling pending copies while the
    // transport reaps accepted SQEs, without making CUDA progress depend on the last CQE.
    if (transport->ring_faulted()) {
      auto backoff = std::chrono::microseconds{500};
      while (!copying.empty()) {
        auto const before = copying.size();
        poll_copy_completions();
        if (copying.empty()) { break; }
        try {
          auto const count = transport->poll().size();
          if (count != 0 || copying.size() < before) { backoff = std::chrono::microseconds{500}; }
        } catch (...) {
          break;
        }
        bool net_busy = false;
        for (std::size_t i = 0; i < slots.size(); ++i) {
          if (transport->busy(i)) {
            net_busy = true;
            break;
          }
        }
        if (!net_busy) { break; }
        transport->wait(backoff);
        backoff = std::min(backoff * 2, std::chrono::microseconds{50'000});
      }
    }
    transport->shutdown();
    ErrorType const data_error =
      failure != nullptr ? ErrorType{failure} : ErrorType{canceled_error()};
    std::exception_ptr const control_error =
      failure != nullptr ? failure : make_canceled_exception("kvikio: HTTP reactor shut down");

    for (auto& s : slots) {
      if (s.data != nullptr) { fail_data(s.data, data_error); }
      if (s.ctl != nullptr) {
        if (s.ctl->kind != HttpControlJob::Kind::WARM) {
          ++stats.failures;
          s.ctl->error = control_error;
        }
        complete_control_job(s.ctl);
        s.ctl.reset();
      }
    }
    inflight = 0;

    for (auto& entry : retry_heap) {
      fail_work(entry.work, data_error, control_error);
    }
    retry_heap.clear();
    delayed_data = 0;

    for (auto& op : ready_data) {
      fail_data(op, data_error);
    }
    ready_data.clear();

    if (dynamic_partition != nullptr) { dynamic_partition->cancel_parked_head(); }
    for (auto& op : staging_wait) {
      if (op == nullptr) { continue; }
      reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
      fail_data(op, data_error);
    }
    staging_wait.clear();

    for (auto& op : pending) {
      if (op == nullptr) { continue; }
      reactor._queued_bytes.fetch_sub(op->logical_bytes, std::memory_order_relaxed);
      fail_data(op, data_error);
    }
    pending.clear();

    cancel_incoming_node(active_high, data_error);
    cancel_incoming_node(active_low, data_error);

    auto drain_node_list = [&](RequestNode* head) noexcept {
      while (head != nullptr) {
        auto* const next = head->next;
        head->next       = nullptr;
        auto* curr       = head;
        cancel_incoming_node(curr, data_error);
        head = next;
      }
    };
    drain_node_list(private_high.staged.take_all());
    drain_node_list(private_high.unstaged.take_all());
    drain_node_list(private_high.deferred.take_all());
    drain_node_list(private_low.staged.take_all());
    drain_node_list(private_low.unstaged.take_all());
    drain_node_list(private_low.deferred.take_all());

    auto drain_control_queue = [&](IntrusiveControlQueue& q) noexcept {
      while (auto rem_job = q.pop_front()) {
        ++stats.failures;
        rem_job->error = control_error;
        complete_control_job(rem_job);
      }
    };
    drain_control_queue(ready_control);
    drain_control_queue(control_private);

    RequestNode* rem_high = nullptr;
    RequestNode* rem_low  = nullptr;
    IntrusiveControlQueue rem_control{};
    {
      std::lock_guard lock{reactor._intake_mutex};
      rem_high = reactor._high_incoming.take_all();
      rem_low  = reactor._low_incoming.take_all();
      rem_control.append_from(reactor._control_incoming);
    }
    record_intake_observer(1U, 0U);
    drain_node_list(rem_high);
    drain_node_list(rem_low);
    drain_control_queue(rem_control);

    // Drain every already-launched GPU H2D copy BEFORE returning staging blocks, destroying CUDA
    // events, releasing cached primary contexts, or allowing `~HttpTransport()` to free staging.
    constexpr std::chrono::microseconds max_copy_backoff{100'000};
    auto const init_backoff =
      std::clamp(cfg.copy_poll_interval, std::chrono::microseconds{1}, max_copy_backoff);
    auto copy_backoff = init_backoff;
    while (!copying.empty()) {
      auto const before = copying.size();
      poll_copy_completions();
      if (!copying.empty()) {
        if (copying.size() < before) {
          copy_backoff = init_backoff;
        } else {
          std::this_thread::sleep_for(copy_backoff);
          copy_backoff = std::min(copy_backoff * 2, max_copy_backoff);
        }
      }
    }

    assert(inflight == 0U && copying.empty());
    if (dynamic_partition != nullptr) {
      dynamic_partition->on_worker_exit();
      cuda_ctx_cache.mark_user_callback_ran();
    } else {
      assert(staging_free.size() == staging_blocks.size());
    }
    for (auto& s : slots) {
      assert(!s.held);
      s.held = false;
    }

    event_pool.destroy_all(cuda_ctx_cache);
    cuda_ctx_cache.release_all();
  }

  void run()
  {
    if (dynamic_partition != nullptr) { dynamic_partition->on_worker_start(clock_type::now()); }
    std::exception_ptr failure;
    try {
      for (;;) {
        bool stop_now  = false;
        bool abort_now = false;
        ingest_intake(&stop_now, &abort_now);
        if (stop_now) { break; }
        // Apply stop before poll() can advance a successful CONNECT or classify a reset
        // on a reused socket as a stale connection.
        if (abort_now) {
          abort_canceled();
          if (!reactor.is_accepting()) { break; }
        }
        process_completions();
        poll_copy_completions();
        if (transport->ring_faulted()) {
          throw std::system_error(transport->ring_fault_error(),
                                  "kvikio: fatal HTTP io_uring ring error");
        }
        if (transport->watch_failed()) {
          throw std::system_error(transport->watch_error(),
                                  "kvikio: fatal HTTP io_uring watch_fd poll error");
        }
        collect_due_retries();
        submit();
        if (!reactor.is_accepting()) { break; }
        maybe_warm();
        maybe_upkeep();
        maybe_reclaim_idle_staging();

        if (transport->ring_faulted()) {
          throw std::system_error(transport->ring_fault_error(),
                                  "kvikio: fatal HTTP io_uring ring error");
        }
        ++stats.passes;
        auto const hook = g_transport_test_hook.load(std::memory_order_acquire);
        if (hook == nullptr || !hook(*transport, /*is_init=*/false)) { wait_for_events(); }
      }
    } catch (...) {
      failure = std::current_exception();
      try {
        std::rethrow_exception(failure);
      } catch (std::exception const& e) {
        try {
          auto const safe_msg = redact_urls_in_text(e.what());
          KVIKIO_LOG_ERROR("kvikio: HTTP reactor worker fault: %s", safe_msg.c_str());
          (void)safe_msg;
        } catch (...) {
        }
      } catch (...) {
      }
    }
    drain(failure);
    publish_stats();
  }
};

// -------------------------------------------------------------------------------------------------
// HttpReactor

HttpReactor::HttpReactor(HttpReactorConfig config) : _config{std::move(config)}
{
  assert(_config.options != nullptr);
  assert(_config.services != nullptr);
  assert(_config.plan != nullptr);
  _wakeup_fd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
  if (_wakeup_fd < 0) {
    throw std::system_error(errno, std::generic_category(), "kvikio: HTTP reactor eventfd failed");
  }
}

HttpReactor::~HttpReactor()
{
  shutdown();
  if (_wakeup_fd >= 0) {
    ::close(_wakeup_fd);
    _wakeup_fd = -1;
  }
}

void HttpReactor::write_wakeup() noexcept
{
  if (_wakeup_fd < 0) { return; }
  std::uint64_t const one = 1;
  while (::write(_wakeup_fd, &one, sizeof(one)) < 0 && errno == EINTR) {}
}

void HttpReactor::start()
{
  std::mutex start_mutex;
  std::condition_variable start_cv;
  bool start_done = false;
  std::exception_ptr start_error;

  _worker = std::thread([this, &start_mutex, &start_cv, &start_done, &start_error]() noexcept {
    worker_entry(start_mutex, start_cv, start_done, start_error);
  });

  {
    std::unique_lock lock{start_mutex};
    start_cv.wait(lock, [&] { return start_done; });
  }
  if (start_error != nullptr) {
    if (_worker.joinable()) { _worker.join(); }
    std::rethrow_exception(start_error);
  }
}

void HttpReactor::worker_entry(std::mutex& start_mutex,
                               std::condition_variable& start_cv,
                               bool& start_done,
                               std::exception_ptr& start_error) noexcept
{
  struct WorkerIdGuard {
    std::atomic<std::thread::id>& slot;
    ~WorkerIdGuard() noexcept { slot.store(std::thread::id{}, std::memory_order_release); }
  } const worker_id_guard{_worker_id};
  _worker_id.store(std::this_thread::get_id(), std::memory_order_release);
  ScopedReactorWorkerMarker const worker_flag_guard{};

  if (!_config.thread_name.empty()) {
    char name[16]{};
    _config.thread_name.copy(name, sizeof(name) - 1);
    (void)::pthread_setname_np(::pthread_self(), name);
  }

  std::unique_ptr<WorkerState> state;
  try {
    auto const placement = apply_reactor_thread_placement(
      *_config.plan, _config.reactor_index, _config.options->raise_reactor_priority);
    if (!_config.options->cpus.empty() && !placement.pinned) {
      throw std::runtime_error("kvikio: cannot apply HTTP reactor CPU mask");
    }
    state = std::make_unique<WorkerState>(*this, placement.iowq_cpus);
  } catch (...) {
    std::lock_guard lock{start_mutex};
    start_error = std::current_exception();
    start_done  = true;
    start_cv.notify_one();
    return;
  }

  {
    std::lock_guard lock{start_mutex};
    start_done = true;
    start_cv.notify_one();
  }

  struct ExitNotifier {
    WorkerExitListener* listener{nullptr};
    ~ExitNotifier() noexcept
    {
      if (listener != nullptr) { listener->worker_exited(); }
    }
  } const exit_notifier{_config.on_exit};

  state->run();
  state.reset();
}

void HttpReactor::enqueue(RequestNode* node, bool heap_owned) noexcept
{
  assert(node != nullptr);
  bool accepted    = false;
  bool wake_needed = false;
  std::exception_ptr reject_error;
  {
    std::lock_guard lock{_intake_mutex};
    // A saturated worker can consume the abort wake before this partition is published.
    if (_accepting && node->owner->should_continue()) {
      set_http_node_flags(node, heap_owned);
      auto& queue = (node->priority() == IoPriority::LOW) ? _low_incoming : _high_incoming;
      queue.push_back(node);
      _queued_bytes.fetch_add(node->remaining_bytes(), std::memory_order_relaxed);
      _intake_pending.store(true, std::memory_order_release);
      accepted    = true;
      wake_needed = _sleeping;
    } else {
      reject_error = _fatal_error;
    }
  }
  record_intake_observer(1U, 0U);
  if (!accepted) {
    auto* const owner = node->owner;
    if (heap_owned) { delete node; }
    if (reject_error != nullptr) {
      owner->report_error(reject_error);
    } else {
      owner->report_error(canceled_error());
    }
    return;
  }
  if (wake_needed) { write_wakeup(); }
}

bool HttpReactor::post_control(std::shared_ptr<HttpControlJob> job,
                               std::exception_ptr& fatal_out) noexcept
{
  assert(job != nullptr);
  fatal_out = nullptr;
  {
    std::lock_guard lock{_intake_mutex};
    if (!_accepting || job->canceled.load(std::memory_order_acquire)) {
      fatal_out = _fatal_error;
      return false;
    }
    _control_incoming.push_back(std::move(job));
    _intake_pending.store(true, std::memory_order_release);
  }
  record_intake_observer(1U, 0U);
  write_wakeup();
  return true;
}

void HttpReactor::wake_for_abort() noexcept
{
  bool wake = false;
  {
    std::lock_guard lock{_intake_mutex};
    _abort_requested = true;
    wake             = _sleeping;
  }
  if (wake) { write_wakeup(); }
}

void HttpReactor::warmup(std::string bucket) noexcept
{
  {
    std::lock_guard lock{_intake_mutex};
    if (!_accepting || _stop_requested) { return; }
    _warm_bucket    = std::move(bucket);
    _warm_requested = true;
  }
  write_wakeup();
}

void HttpReactor::request_idle_staging_reclaim() noexcept
{
  if (_config.dynamic_staging == nullptr || !is_accepting()) { return; }
  _config.dynamic_staging->request_immediate_reclaim();
  // Like warmup, signal unconditionally. The nonblocking eventfd outlives the worker and
  // preserves a request racing sleep publication without taking the intake lock.
  write_wakeup();
}

void HttpReactor::request_stop() noexcept
{
  {
    std::lock_guard lock{_intake_mutex};
    _stop_requested = true;
    _accepting      = false;
    _accepting_hint.store(false, std::memory_order_release);
  }
  write_wakeup();
}

void HttpReactor::shutdown() noexcept
{
  request_stop();
  if (_worker.joinable()) { _worker.join(); }
}

bool HttpReactor::on_worker_thread() const noexcept
{
  return std::this_thread::get_id() == _worker_id.load(std::memory_order_acquire);
}

HttpTransportStats HttpReactor::stats() const noexcept
{
  std::lock_guard lock{_intake_mutex};
  return _published_stats;
}

}  // namespace kvikio::experimental::detail::http
