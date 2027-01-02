/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#include <kvikio/experimental/io_types.hpp>
#include <kvikio/logger.hpp>

#include "experimental/async_utils.hpp"
#include "experimental/http/codec/message.hpp"
#include "experimental/http/errc.hpp"
#include "experimental/http/header_validation.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/http_reactor.hpp"
#include "experimental/http/http_transport.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/http/s3/object_store_lister.hpp"
#include "experimental/http/uri_parser.hpp"
#include "experimental/io_context_impl.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {

namespace http {

/// Thread-safe, stop-aware byte budget for `resolve_footer_objects()` payload leases.
/// Shared via `std::shared_ptr` so already-delivered leases may safely outlive `IoContext`.
class FooterBudget {
 public:
  explicit FooterBudget(std::size_t capacity) noexcept : _capacity{capacity} {}

  [[nodiscard]] bool try_acquire(std::size_t bytes) noexcept
  {
    if (bytes == 0U) { return true; }
    std::lock_guard lock{_mutex};
    if (_reserved > _capacity || (_capacity - _reserved) < bytes) { return false; }
    _reserved += bytes;
    if (_reserved > _peak) { _peak = _reserved; }
    return true;
  }

  [[nodiscard]] bool acquire(std::size_t bytes, std::stop_token const& stop) noexcept
  {
    if (bytes == 0U) { return true; }
    if (stop.stop_requested()) { return false; }
    // Declare `wake_on_stop` BEFORE `lock` so: (1) synchronous callback invocation on a pre-stopped
    // token does not self-deadlock on `_mutex`, and (2) `~lock()` unlocks `_mutex` BEFORE
    // `~wake_on_stop()` waits for any concurrent callback invocation to finish.
    std::stop_callback const wake_on_stop{stop, [this]() noexcept {
                                            {
                                              std::lock_guard lock{_mutex};
                                            }
                                            _cv.notify_all();
                                          }};
    std::unique_lock lock{_mutex};
    _cv.wait(lock, [&] {
      return stop.stop_requested() || (_reserved <= _capacity && (_capacity - _reserved) >= bytes);
    });
    if (stop.stop_requested()) { return false; }
    _reserved += bytes;
    if (_reserved > _peak) { _peak = _reserved; }
    return true;
  }

  void shrink(std::size_t old_bytes, std::size_t new_bytes) noexcept
  {
    if (new_bytes >= old_bytes) { return; }
    release(old_bytes - new_bytes);
  }

  void release(std::size_t bytes) noexcept
  {
    if (bytes == 0U) { return; }
    {
      std::lock_guard lock{_mutex};
      assert(_reserved >= bytes);
      _reserved -= bytes;
    }
    _cv.notify_all();
  }

  [[nodiscard]] std::size_t reserved_bytes() const noexcept
  {
    std::lock_guard lock{_mutex};
    return _reserved;
  }

  [[nodiscard]] std::size_t peak_bytes() const noexcept
  {
    std::lock_guard lock{_mutex};
    return _peak;
  }

  [[nodiscard]] std::size_t capacity() const noexcept { return _capacity; }

 private:
  std::size_t _capacity{0};
  mutable std::mutex _mutex;
  std::condition_variable _cv;
  std::size_t _reserved{0};
  std::size_t _peak{0};
};

/// Owns probed footer tail bytes together with a `FooterBudget` reservation.
struct LeasedByteStorage {
  std::vector<char> bytes;
  std::shared_ptr<FooterBudget> budget;
  std::size_t reserved{0};

  LeasedByteStorage(std::vector<char> data, std::shared_ptr<FooterBudget> b, std::size_t r) noexcept
    : bytes{std::move(data)}, budget{std::move(b)}, reserved{r}
  {
  }

  ~LeasedByteStorage() noexcept
  {
    // Free payload memory before returning budget credit to waiting acquirers.
    std::vector<char>{}.swap(bytes);
    if (budget != nullptr && reserved > 0U) { budget->release(reserved); }
  }

  LeasedByteStorage(LeasedByteStorage const&)            = delete;
  LeasedByteStorage& operator=(LeasedByteStorage const&) = delete;
};

}  // namespace http

namespace {

struct BudgetLeaseGuard {
  std::shared_ptr<http::FooterBudget> budget;
  std::size_t reserved{0};

  BudgetLeaseGuard() = default;
  BudgetLeaseGuard(std::shared_ptr<http::FooterBudget> b, std::size_t r) noexcept
    : budget{std::move(b)}, reserved{r}
  {
  }

  BudgetLeaseGuard(BudgetLeaseGuard&& o) noexcept
    : budget{std::move(o.budget)}, reserved{std::exchange(o.reserved, 0U)}
  {
  }

  BudgetLeaseGuard& operator=(BudgetLeaseGuard&& o) noexcept
  {
    if (this != &o) {
      release();
      budget   = std::move(o.budget);
      reserved = std::exchange(o.reserved, 0U);
    }
    return *this;
  }

  ~BudgetLeaseGuard() noexcept { release(); }

  BudgetLeaseGuard(BudgetLeaseGuard const&)            = delete;
  BudgetLeaseGuard& operator=(BudgetLeaseGuard const&) = delete;

  void shrink_to(std::size_t actual_bytes) noexcept
  {
    if (budget != nullptr && actual_bytes < reserved) {
      budget->shrink(reserved, actual_bytes);
      reserved = actual_bytes;
    }
  }

  void release() noexcept
  {
    if (budget != nullptr && reserved > 0U) {
      budget->release(reserved);
      reserved = 0U;
    }
  }

  [[nodiscard]] std::size_t detach() noexcept { return std::exchange(reserved, 0U); }
};

enum class ProbeOutcome : std::uint8_t {
  USABLE_SUFFIX_206,
  FALLBACK_TO_HEAD,
  DIRECT_ERROR,
};

struct VerifiedSuffixProbe {
  std::size_t object_size{0};
  std::size_t window_lo{0};
};

[[nodiscard]] bool verify_strict_suffix_206(net::exchange_result const& r,
                                            std::size_t probe_bytes,
                                            VerifiedSuffixProbe& out) noexcept
{
  if (r.ec || r.meta.status != 206U) { return false; }
  if (r.truncated || !r.body_complete) { return false; }
  if (!r.meta.range.has_value()) { return false; }
  auto const& cr = *r.meta.range;
  if (cr.unsatisfied || cr.complete == http::unknown_length || cr.complete == 0U) { return false; }
  if (cr.complete > std::numeric_limits<std::size_t>::max()) { return false; }
  if (cr.first > cr.last || cr.last != cr.complete - 1U) { return false; }
  auto const expected_len   = std::min<std::uint64_t>(probe_bytes, cr.complete);
  auto const expected_first = cr.complete - expected_len;
  if (cr.first != expected_first) { return false; }
  auto const range_len = cr.last - cr.first + 1U;
  if (!r.meta.content_length.has_value() || *r.meta.content_length != range_len) { return false; }
  if (r.body.size() != range_len) { return false; }
  out.object_size = static_cast<std::size_t>(cr.complete);
  out.window_lo   = static_cast<std::size_t>(cr.first);
  return true;
}

[[nodiscard]] ProbeOutcome classify_probe_job(http::HttpControlJob const& job,
                                              std::size_t probe_bytes,
                                              VerifiedSuffixProbe& out) noexcept
{
  if (job.error != nullptr) { return ProbeOutcome::DIRECT_ERROR; }
  if (job.ec) { return ProbeOutcome::DIRECT_ERROR; }
  auto const status = job.result.meta.status;
  if (status == 206U) {
    if (verify_strict_suffix_206(job.result, probe_bytes, out)) {
      return ProbeOutcome::USABLE_SUFFIX_206;
    }
    return ProbeOutcome::FALLBACK_TO_HEAD;
  }
  if (status == 200U || status == 416U) { return ProbeOutcome::FALLBACK_TO_HEAD; }
  return ProbeOutcome::DIRECT_ERROR;
}

[[nodiscard]] std::string extract_raw_etag(net::exchange_result& r)
{
  return !r.full_etag.empty() ? std::move(r.full_etag) : std::string{r.meta.etag.view()};
}

[[nodiscard]] std::exception_ptr make_control_error(http::HttpControlJob const& job,
                                                    char const* verb)
{
  if (job.error != nullptr) { return job.error; }
  if (job.ec) {
    return std::make_exception_ptr(std::system_error(
      job.ec, std::string{"kvikio: "} + verb + " failed for " + job.redacted_path));
  }
  return std::make_exception_ptr(
    std::system_error(http::make_http_error(job.result.meta.status),
                      std::string{"kvikio: "} + verb + " returned HTTP " +
                        std::to_string(job.result.meta.status) + " for " + job.redacted_path));
}

[[nodiscard]] std::size_t validate_head_job(http::HttpControlJob const& job)
{
  if (job.error != nullptr) { std::rethrow_exception(job.error); }
  if (job.ec) { throw std::system_error(job.ec, "kvikio: HEAD failed for " + job.redacted_path); }
  if (job.result.meta.status != 200U) {
    throw std::system_error(http::make_http_error(job.result.meta.status),
                            "kvikio: HEAD returned HTTP " + std::to_string(job.result.meta.status) +
                              " for " + job.redacted_path);
  }
  if (!job.result.meta.content_length.has_value()) {
    throw std::system_error(
      http::make_error_code(http::errc::http_bad_message),
      "kvikio: HEAD response missing Content-Length for " + job.redacted_path);
  }
  if (*job.result.meta.content_length > std::numeric_limits<std::size_t>::max()) {
    throw std::system_error(
      http::make_error_code(http::errc::http_bad_message),
      "kvikio: HEAD Content-Length overflows size_t for " + job.redacted_path);
  }
  return static_cast<std::size_t>(*job.result.meta.content_length);
}

[[nodiscard]] std::size_t compute_footer_budget_capacity(HttpOptions const& options,
                                                         std::size_t max_inflight) noexcept
{
  if (max_inflight == 0U) { return 0U; }
  if (options.footer_resolve_stash_budget != HttpOptions::footer_resolve_auto) {
    return options.footer_resolve_stash_budget;
  }
  if (options.footer_probe_bytes == 0U) { return 0U; }
  constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  if (max_inflight > max_sz / 2U) { return max_sz; }
  std::size_t const factor = 2U * max_inflight;
  if (options.footer_probe_bytes > max_sz / factor) { return max_sz; }
  return factor * options.footer_probe_bytes;
}

struct BatchMailbox {
  std::mutex mutex;
  std::condition_variable cv;
  std::vector<std::shared_ptr<http::HttpControlJob>> done;
  std::vector<std::shared_ptr<http::HttpControlJob>> active;
  bool stopped{false};

  explicit BatchMailbox(std::size_t max_inflight)
  {
    done.reserve(max_inflight);
    active.resize(max_inflight);
  }
};

struct SlicePartition {
  std::size_t begin{0};
  std::size_t end{0};
  std::size_t bytes{0};
  std::size_t non_empty{0};
};

/// Partition `[first, last)` (trimmed so both endpoints are non-empty) into `out.size()` non-empty
/// contiguous sub-ranges balancing total byte volume.
void partition_slices(std::span<ReadSlice const> slices,
                      std::size_t first,
                      std::size_t last,
                      std::size_t total_bytes,
                      std::size_t non_empty_slices,
                      std::span<SlicePartition> out) noexcept
{
  auto const parts = out.size();
  assert(parts >= 1U && parts <= non_empty_slices);

  if (parts == 1U) {
    out[0] = SlicePartition{first, last, total_bytes, non_empty_slices};
    return;
  }

  if (parts == 2U) {
    std::size_t prefix_bytes     = 0;
    std::size_t prefix_non_empty = 0;
    std::size_t best_mid         = first + 1U;
    std::size_t best_left_bytes  = 0;
    std::size_t best_left_count  = 0;
    std::size_t best_peak        = total_bytes;

    for (std::size_t i = first; i < last; ++i) {
      auto const len = slices[i].range.size;
      if (len == 0) { continue; }
      prefix_bytes += len;
      ++prefix_non_empty;
      if (prefix_non_empty == non_empty_slices) { break; }
      auto const peak = std::max(prefix_bytes, total_bytes - prefix_bytes);
      if (best_left_count == 0 || peak < best_peak) {
        best_peak       = peak;
        best_mid        = i + 1U;
        best_left_bytes = prefix_bytes;
        best_left_count = prefix_non_empty;
      }
    }

    auto left_end = best_mid;
    while (left_end > first && slices[left_end - 1U].range.size == 0) {
      --left_end;
    }
    auto right_begin = best_mid;
    while (right_begin < last && slices[right_begin].range.size == 0) {
      ++right_begin;
    }
    out[0] = SlicePartition{first, left_end, best_left_bytes, best_left_count};
    out[1] = SlicePartition{
      right_begin, last, total_bytes - best_left_bytes, non_empty_slices - best_left_count};
    return;
  }

  // General `parts >= 3`: balanced contiguous greedy partitioning preserving >= 1 non-empty slice
  // per remaining partition.
  std::size_t cursor        = first;
  std::size_t rem_bytes     = total_bytes;
  std::size_t rem_non_empty = non_empty_slices;
  for (std::size_t p = 0; p < parts; ++p) {
    while (cursor < last && slices[cursor].range.size == 0) {
      ++cursor;
    }
    if (p + 1U == parts) {
      auto end = last;
      while (end > cursor && slices[end - 1U].range.size == 0) {
        --end;
      }
      out[p] = SlicePartition{cursor, end, rem_bytes, rem_non_empty};
      break;
    }

    std::size_t const rem_parts = parts - p;
    std::size_t const target    = rem_bytes / rem_parts;
    std::size_t const max_take  = rem_non_empty - (rem_parts - 1U);
    std::size_t part_begin      = cursor;
    std::size_t part_end        = cursor;
    std::size_t part_bytes      = 0;
    std::size_t part_non_empty  = 0;

    while (cursor < last && part_non_empty < max_take) {
      auto const len = slices[cursor].range.size;
      if (len == 0) {
        ++cursor;
        continue;
      }
      if (part_non_empty > 0 && part_bytes >= target) { break; }
      part_bytes += len;
      ++part_non_empty;
      part_end = cursor + 1U;
      ++cursor;
      // Stop right after crossing target if adding another slice would overshoot further.
      if (part_bytes >= target) { break; }
    }

    out[p] = SlicePartition{part_begin, part_end, part_bytes, part_non_empty};
    rem_bytes -= part_bytes;
    rem_non_empty -= part_non_empty;
  }
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// HttpTransport

HttpTransport::HttpTransport(HttpOptions options,
                             http::http_pool_placement placement,
                             std::shared_ptr<HostStagingAllocator> host_staging_allocator,
                             CudaFaultCallback on_cuda_fault,
                             WorkerExitListener* on_exit,
                             std::stop_token close_stop)
  : _options{std::move(options)},
    _placement{std::move(placement)},
    _on_cuda_fault{on_cuda_fault},
    _close_stop{std::move(close_stop)}
{
  auto const num_reactors = _placement.plan.num_reactors;
  assert(num_reactors > 0);

  // Create per-context pinned host staging pool or dynamic domain (empty/disabled = 0 CUDA calls)
  // before starting DNS/TLS or reactor threads so any staging failure rolls back cleanly.
  if (host_staging_allocator != nullptr) {
    HostStagingDomainSpec const spec{HostStagingTransportKind::HTTP, -1, num_reactors};
    auto const plan = host_staging_allocator->plan_domain(spec);
    if (plan.enabled && !_options.hold_slot_during_copy) {
      throw std::invalid_argument(
        "kvikio: host_staging_allocator requires http->hold_slot_during_copy to be true when HTTP "
        "dynamic staging is enabled");
    }
    std::size_t max_single_alloc_blocks = 64U;
    if (plan.enabled && plan.block_bytes != 0U) {
      max_single_alloc_blocks = std::max(max_single_alloc_blocks,
                                         1U + (_options.max_segment_bytes - 1U) / plan.block_bytes);
    }
    _dynamic_staging = DynamicStagingDomain::create(
      std::move(host_staging_allocator), spec, max_single_alloc_blocks);
  } else {
    _staging = HostStagingPool::create(_options.host_staging,
                                       num_reactors,
                                       /*device_id=*/-1,
                                       _placement.plan.pin_cpus,
                                       /*validate_intervals=*/false);
  }

  // Eagerly construct context-wide OpenSSL TLS provider and DNS resolver thread so any trust-store,
  // TLS config, or thread-start failure propagates immediately and rolls back cleanly.
  _services = std::make_unique<net::shared_services>(http::make_tls_config(_options.tls),
                                                     http::make_dns_options(_options));

  _reactors.reserve(num_reactors);
  for (std::size_t i = 0; i < num_reactors; ++i) {
    http::HttpReactorConfig rcfg{};
    rcfg.options       = &_options;
    rcfg.services      = _services.get();
    rcfg.plan          = &_placement.plan;
    rcfg.reactor_index = i;
    rcfg.thread_name   = "kvikio-http-" + std::to_string(i);
    rcfg.on_cuda_fault = _on_cuda_fault;
    rcfg.on_exit       = on_exit;
    if (_dynamic_staging != nullptr) {
      rcfg.dynamic_staging = &_dynamic_staging->partition(i);
    } else if (!_staging.empty()) {
      rcfg.staging_blocks      = _staging.blocks_for_reactor(i);
      rcfg.staging_block_bytes = _staging.block_bytes();
    }
    _reactors.push_back(std::make_unique<http::HttpReactor>(std::move(rcfg)));
  }

  // Created once before starting reactor threads and never reassigned: delivered
  // `FooterResolveResult::owner` leases retain a shared_ptr copy so they remain readable and
  // release cleanly even after `~IoContext()`, and an OOM here avoids starting/joining workers.
  if (std::size_t const inflight = effective_footer_resolve_max_inflight(); inflight > 0U) {
    _footer_budget =
      std::make_shared<http::FooterBudget>(compute_footer_budget_capacity(_options, inflight));
  }

  try {
    for (auto& reactor : _reactors) {
      reactor->start();
    }
  } catch (...) {
    for (auto& reactor : _reactors) {
      reactor->shutdown();
    }
    _reactors.clear();
    throw;
  }

  try {
    auto const desc = http::describe_http_pool(_placement.plan, _placement.nic, {});
    KVIKIO_LOG_INFO("%s", desc.c_str());
    (void)desc;
  } catch (...) {
  }
}

HttpTransport::~HttpTransport()
{
  request_stop();
  join();
  _reactors.clear();
}

std::size_t HttpTransport::effective_footer_resolve_max_inflight() const noexcept
{
  if (_reactors.empty()) { return 0U; }
  if (_options.footer_resolve_max_inflight == HttpOptions::footer_resolve_auto) {
    return std::max<std::size_t>(1U, _options.max_connections);
  }
  return _options.footer_resolve_max_inflight;
}

bool HttpTransport::should_warn_weak_etag(std::string_view raw_etag,
                                          std::string_view redacted_path) noexcept
{
  if (raw_etag.empty() || http::is_strong_etag(raw_etag)) { return false; }
  try {
    std::lock_guard lock{_weak_etag_mtx};
    constexpr std::size_t k_max_tracked = 4096U;
    std::string key{redacted_path};
    if (_warned_weak_etag_paths.contains(key)) { return false; }
    if (_warned_weak_etag_paths.size() >= k_max_tracked) { return false; }
    _warned_weak_etag_paths.insert(std::move(key));
    return true;
  } catch (...) {
    return false;
  }
}

bool HttpTransport::accepts(ObjectImpl const& object) const noexcept
{
  return object.kind() == ObjectImpl::Kind::REMOTE_OBJECT &&
         dynamic_cast<http::RemoteObjectImpl const*>(&object) != nullptr;
}

void HttpTransport::validate_read_direct_io(DirectIoPolicy policy) const
{
  switch (policy) {
    case DirectIoPolicy::AUTO:
    case DirectIoPolicy::BUFFERED:
    case DirectIoPolicy::PREFER: return;
    case DirectIoPolicy::REQUIRE:
      throw std::system_error(
        ENOTSUP,
        std::generic_category(),
        "kvikio: DirectIoPolicy::REQUIRE is not supported for remote HTTP/S3 objects");
    default: throw_invalid("unknown DirectIoPolicy value");
  }
}

http::HttpReactor* HttpTransport::pick_control_reactor() noexcept
{
  if (_reactors.empty()) { return nullptr; }
  auto const count        = _reactors.size();
  auto const start        = _next_control_reactor.fetch_add(1U, std::memory_order_relaxed) % count;
  http::HttpReactor* best = nullptr;
  std::size_t best_bytes  = std::numeric_limits<std::size_t>::max();
  for (std::size_t i = 0; i < count; ++i) {
    auto* const r = _reactors[(start + i) % count].get();
    if (!r->is_accepting()) { continue; }
    auto const q = r->queued_bytes();
    if (best == nullptr || q < best_bytes) {
      best       = r;
      best_bytes = q;
    }
  }
  return best != nullptr ? best : _reactors[start].get();
}

void HttpTransport::run_control_blocking(std::shared_ptr<http::HttpControlJob> const& job)
{
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: blocking HTTP control operation cannot be called from a reactor worker thread");
  }
  if (_close_stop.stop_requested()) {
    throw std::system_error(canceled_error(), "kvikio: IoContext closed during HTTP control op");
  }
  auto* const reactor = pick_control_reactor();
  if (reactor == nullptr) {
    throw std::system_error(canceled_error(), "kvikio: HTTP transport has no active reactors");
  }

  std::stop_callback const close_cb{_close_stop, [&]() noexcept {
                                      job->canceled.store(true, std::memory_order_release);
                                      reactor->wake_for_abort();
                                    }};

  std::exception_ptr fatal_error;
  if (!reactor->post_control(job, fatal_error)) {
    if (fatal_error != nullptr) { std::rethrow_exception(fatal_error); }
    throw std::system_error(canceled_error(), "kvikio: HTTP reactor stopped before control op");
  }
  job->wait();
}

std::shared_ptr<ObjectImpl const> HttpTransport::open(std::string_view path,
                                                      OpenOptions const& options)
{
  if (!options.known_size.has_value() && current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: blocking IoContext::open() cannot be called from a reactor worker thread");
  }
  if (options.write_mode.has_value()) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: remote objects are read-only");
  }
  if (options.open_hint != OpenHint::NONE && options.open_hint != OpenHint::PARQUET_FOOTER_PROBE) {
    throw_invalid("unknown OpenHint value");
  }
  if (options.known_size.has_value() && options.open_hint == OpenHint::PARQUET_FOOTER_PROBE) {
    throw_invalid("OpenOptions::known_size cannot be combined with OpenHint::PARQUET_FOOTER_PROBE");
  }
  if (!options.etag.empty() && !options.known_size.has_value()) {
    throw_invalid("OpenOptions::etag requires OpenOptions::known_size");
  }

  auto const scheme = http::classify_uri(path);
  if (scheme == http::uri_scheme_kind::s3) {
    if (_options.authorizer == nullptr) {
      throw CredentialError("kvikio: opening an s3:// URI requires HttpOptions::authorizer");
    }
    auto ref = http::parse_s3_uri(path);
    http::validate_s3_static_headers(_options.default_headers);
    http::validate_s3_static_headers(options.headers);
    auto const redacted = http::redact_url_for_log(path);

    if (options.known_size.has_value()) {
      bool const warn_weak = should_warn_weak_etag(options.etag, redacted);
      return http::RemoteObjectImpl::make_s3(std::string{path},
                                             std::move(ref),
                                             *options.known_size,
                                             options.etag,
                                             _options.default_headers,
                                             options.headers,
                                             {},
                                             {},
                                             0U,
                                             warn_weak);
    }

    auto merged_headers = http::merge_headers(_options.default_headers, options.headers);

    if (options.open_hint == OpenHint::PARQUET_FOOTER_PROBE && _options.footer_probe_bytes > 0U) {
      auto probe_job               = std::make_shared<http::HttpControlJob>();
      probe_job->kind              = http::HttpControlJob::Kind::PROBE;
      probe_job->origin            = http::RemoteObjectImpl::OriginKind::S3;
      probe_job->s3_ref            = ref;
      probe_job->redacted_path     = redacted;
      probe_job->static_headers    = merged_headers;
      probe_job->probe_bytes       = _options.footer_probe_bytes;
      probe_job->capture_full_etag = true;

      run_control_blocking(probe_job);

      VerifiedSuffixProbe verified{};
      auto const outcome = classify_probe_job(*probe_job, _options.footer_probe_bytes, verified);
      if (outcome == ProbeOutcome::DIRECT_ERROR) {
        std::rethrow_exception(make_control_error(*probe_job, "footer probe"));
      }
      if (outcome == ProbeOutcome::USABLE_SUFFIX_206) {
        std::string raw_etag = extract_raw_etag(probe_job->result);
        bool const warn_weak = should_warn_weak_etag(raw_etag, redacted);
        auto stash = std::make_shared<std::vector<char>>(std::move(probe_job->result.body));
        auto const stash_span = std::span<std::uint8_t const>{
          reinterpret_cast<std::uint8_t const*>(stash->data()), stash->size()};
        return http::RemoteObjectImpl::make_s3(std::string{path},
                                               std::move(ref),
                                               verified.object_size,
                                               std::move(raw_etag),
                                               _options.default_headers,
                                               options.headers,
                                               std::move(stash),
                                               stash_span,
                                               verified.window_lo,
                                               warn_weak);
      }
      // `FALLBACK_TO_HEAD`: release probe buffer and fall through to a single ordinary HEAD.
    }

    auto job               = std::make_shared<http::HttpControlJob>();
    job->kind              = http::HttpControlJob::Kind::HEAD;
    job->origin            = http::RemoteObjectImpl::OriginKind::S3;
    job->s3_ref            = ref;
    job->redacted_path     = redacted;
    job->static_headers    = std::move(merged_headers);
    job->capture_full_etag = true;

    run_control_blocking(job);

    auto const size      = validate_head_job(*job);
    std::string raw_etag = extract_raw_etag(job->result);
    bool const warn_weak = should_warn_weak_etag(raw_etag, redacted);
    return http::RemoteObjectImpl::make_s3(std::string{path},
                                           std::move(ref),
                                           size,
                                           std::move(raw_etag),
                                           _options.default_headers,
                                           options.headers,
                                           {},
                                           {},
                                           0U,
                                           warn_weak);
  }

  if (scheme == http::uri_scheme_kind::http || scheme == http::uri_scheme_kind::https) {
    auto binding = http::make_direct_http_binding(path, _options.default_headers, options.headers);
    bool const dynamic_url_auth =
      (_options.authorizer != nullptr && _options.authorizer->handles_url_auth());
    auto const redacted = http::redact_url_for_log(path);

    if (options.known_size.has_value()) {
      bool const warn_weak = should_warn_weak_etag(options.etag, redacted);
      return http::RemoteObjectImpl::make_direct(std::string{path},
                                                 std::move(binding),
                                                 *options.known_size,
                                                 options.etag,
                                                 _options.default_headers,
                                                 options.headers,
                                                 dynamic_url_auth,
                                                 {},
                                                 {},
                                                 0U,
                                                 warn_weak);
    }

    auto merged_headers = http::merge_headers(_options.default_headers, options.headers);

    if (options.open_hint == OpenHint::PARQUET_FOOTER_PROBE && _options.footer_probe_bytes > 0U) {
      auto probe_job               = std::make_shared<http::HttpControlJob>();
      probe_job->kind              = http::HttpControlJob::Kind::PROBE;
      probe_job->origin            = http::RemoteObjectImpl::OriginKind::DIRECT_HTTP;
      probe_job->direct_url        = std::string{path};
      probe_job->redacted_path     = redacted;
      probe_job->direct_binding    = binding;
      probe_job->static_headers    = merged_headers;
      probe_job->probe_bytes       = _options.footer_probe_bytes;
      probe_job->capture_full_etag = true;

      run_control_blocking(probe_job);

      VerifiedSuffixProbe verified{};
      auto const outcome = classify_probe_job(*probe_job, _options.footer_probe_bytes, verified);
      if (outcome == ProbeOutcome::DIRECT_ERROR) {
        std::rethrow_exception(make_control_error(*probe_job, "footer probe"));
      }
      if (outcome == ProbeOutcome::USABLE_SUFFIX_206) {
        std::string raw_etag = extract_raw_etag(probe_job->result);
        bool const warn_weak = should_warn_weak_etag(raw_etag, redacted);
        auto stash = std::make_shared<std::vector<char>>(std::move(probe_job->result.body));
        auto const stash_span = std::span<std::uint8_t const>{
          reinterpret_cast<std::uint8_t const*>(stash->data()), stash->size()};
        return http::RemoteObjectImpl::make_direct(std::string{path},
                                                   std::move(binding),
                                                   verified.object_size,
                                                   std::move(raw_etag),
                                                   _options.default_headers,
                                                   options.headers,
                                                   dynamic_url_auth,
                                                   std::move(stash),
                                                   stash_span,
                                                   verified.window_lo,
                                                   warn_weak);
      }
      // `FALLBACK_TO_HEAD`: release probe buffer and fall through to a single ordinary HEAD.
    }

    auto job               = std::make_shared<http::HttpControlJob>();
    job->kind              = http::HttpControlJob::Kind::HEAD;
    job->origin            = http::RemoteObjectImpl::OriginKind::DIRECT_HTTP;
    job->direct_url        = std::string{path};
    job->redacted_path     = redacted;
    job->direct_binding    = binding;
    job->static_headers    = std::move(merged_headers);
    job->capture_full_etag = true;

    run_control_blocking(job);

    auto const size      = validate_head_job(*job);
    std::string raw_etag = extract_raw_etag(job->result);
    bool const warn_weak = should_warn_weak_etag(raw_etag, redacted);
    return http::RemoteObjectImpl::make_direct(std::string{path},
                                               std::move(binding),
                                               size,
                                               std::move(raw_etag),
                                               _options.default_headers,
                                               options.headers,
                                               dynamic_url_auth,
                                               {},
                                               {},
                                               0U,
                                               warn_weak);
  }

  throw_invalid("URI is not a supported HTTP or S3 remote path");
}

void HttpTransport::submit(RequestCore& owner,
                           ObjectImpl const& object,
                           SliceObserver* observer,
                           std::span<ReadSlice const> slices,
                           std::size_t total_bytes,
                           std::size_t non_empty_slices,
                           IoPriority requested_priority,
                           std::span<RequestNode> inline_nodes,
                           int device_id,
                           CUstream stream,
                           bool has_device_target)
{
  assert(non_empty_slices != 0 && total_bytes != 0);
  if (has_device_target && _staging.empty() && _dynamic_staging == nullptr) {
    throw std::system_error(
      ENOTSUP,
      std::generic_category(),
      "kvikio: device reads require a host staging pool (configure HttpOptions::host_staging or "
      "IoContextOptions::host_staging_allocator)");
  }
  if (_reactors.empty()) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: HTTP transport has no read reactors");
  }

  auto const priority =
    requested_priority == IoPriority::AUTO ? IoPriority::HIGH : requested_priority;

  // Trim leading and trailing empty slices.
  std::size_t first = 0;
  while (first < slices.size() && slices[first].range.size == 0) {
    ++first;
  }
  std::size_t last = slices.size();
  while (last > first && slices[last - 1U].range.size == 0) {
    --last;
  }
  assert(first < last);

  // Select up to `effective_fan_out` least-backlogged accepting reactors (rotating tie-breaker),
  // using stack storage for common reactor counts to avoid hot-path heap allocations.
  auto const count = _reactors.size();
  auto const start = _next_reactor.fetch_add(1U, std::memory_order_relaxed) % count;
  auto const effective_fan_out =
    std::min({std::max<std::size_t>(1U, _options.fan_out), count, non_empty_slices});

  constexpr std::size_t k_stack_rank_cap = 32;
  std::array<std::pair<std::size_t, std::size_t>, k_stack_rank_cap> ranked_stack{};
  std::vector<std::pair<std::size_t, std::size_t>> ranked_heap;
  std::pair<std::size_t, std::size_t>* ranked_data = ranked_stack.data();
  std::size_t num_parts                            = 0;

  if (effective_fan_out <= 2U) {
    // Select both inline partitions in one pass, even on hosts with more than 32 reactors.
    for (std::size_t dist = 0; dist < count; ++dist) {
      auto const& reactor = *_reactors[(start + dist) % count];
      if (!reactor.is_accepting()) { continue; }
      auto const candidate = std::pair{reactor.queued_bytes(), dist};
      if (num_parts < effective_fan_out) {
        ranked_stack[num_parts++] = candidate;
      } else if (candidate < ranked_stack[num_parts - 1]) {
        ranked_stack[num_parts - 1] = candidate;
      }
      if (num_parts == 2 && ranked_stack[1] < ranked_stack[0]) {
        std::swap(ranked_stack[0], ranked_stack[1]);
      }
    }
    if (num_parts == 0) { num_parts = 1; }
  } else {
    if (count > k_stack_rank_cap) {
      ranked_heap.resize(count);
      ranked_data = ranked_heap.data();
    }
    std::size_t accepting_count = 0;
    for (std::size_t dist = 0; dist < count; ++dist) {
      auto const& r = *_reactors[(start + dist) % count];
      if (!r.is_accepting()) { continue; }
      ranked_data[accepting_count++] = {r.queued_bytes(), dist};
    }
    if (accepting_count == 0U) {
      ranked_data[0] = {0U, 0U};
      num_parts      = 1U;
    } else {
      num_parts = std::min(accepting_count, effective_fan_out);
      std::partial_sort(ranked_data,
                        ranked_data + static_cast<std::ptrdiff_t>(num_parts),
                        ranked_data + static_cast<std::ptrdiff_t>(accepting_count));
    }
  }

  std::array<SlicePartition, k_stack_rank_cap> parts_stack{};
  std::vector<SlicePartition> parts_heap;
  SlicePartition* parts_data = parts_stack.data();
  if (num_parts > k_stack_rank_cap) {
    parts_heap.resize(num_parts);
    parts_data = parts_heap.data();
  }
  std::span<SlicePartition> const parts{parts_data, num_parts};
  partition_slices(slices, first, last, total_bytes, non_empty_slices, parts);
  assert(num_parts >= 1U);

  // Pre-allocate heap nodes when `num_parts > inline_nodes.size()` BEFORE setting initial tasks so
  // any `std::bad_alloc` leaves zero credits published and rolls back cleanly.
  std::size_t const inline_cap = inline_nodes.size();
  std::vector<std::unique_ptr<RequestNode>> heap_nodes;
  if (num_parts > inline_cap) {
    heap_nodes.reserve(num_parts - inline_cap);
    for (std::size_t i = inline_cap; i < num_parts; ++i) {
      heap_nodes.push_back(std::make_unique<RequestNode>());
    }
  }

  for (std::size_t p = 0; p < num_parts; ++p) {
    auto* const node = (p < inline_cap) ? &inline_nodes[p] : heap_nodes[p - inline_cap].get();
    node->init(owner,
               object,
               observer,
               slices.data(),
               parts[p].begin,
               parts[p].end,
               parts[p].bytes,
               parts[p].non_empty,
               priority,
               device_id,
               stream);
  }

  owner.set_initial_tasks(num_parts);

  for (std::size_t p = 0; p < num_parts; ++p) {
    auto* const reactor   = _reactors[(start + ranked_data[p].second) % count].get();
    bool const heap_owned = (p >= inline_cap);
    auto* node            = heap_owned ? heap_nodes[p - inline_cap].release() : &inline_nodes[p];
    // noexcept enqueue owns the node and its task credit even on synchronous rejection.
    reactor->enqueue(node, heap_owned);
  }
}

void HttpTransport::wake() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->wake_for_abort();
  }
}

void HttpTransport::reclaim_idle_staging() noexcept
{
  if (_dynamic_staging == nullptr) { return; }
  for (auto& reactor : _reactors) {
    reactor->request_idle_staging_reclaim();
  }
}

bool HttpTransport::has_pending_staging_reclaim() const noexcept
{
  return _dynamic_staging != nullptr && _dynamic_staging->has_pending_reclaim_request();
}

void HttpTransport::request_stop() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->request_stop();
  }
}

void HttpTransport::join() noexcept
{
  for (auto& reactor : _reactors) {
    reactor->shutdown();
  }
}

bool HttpTransport::on_worker_thread() const noexcept
{
  return std::any_of(_reactors.begin(), _reactors.end(), [](auto const& reactor) {
    return reactor->on_worker_thread();
  });
}

HttpTransportStats HttpTransport::stats() const noexcept
{
  HttpTransportStats total{};
  for (auto const& reactor : _reactors) {
    total.merge(reactor->stats());
  }
  return total;
}

std::size_t HttpTransport::footer_stash_reserved_bytes() const noexcept
{
  return _footer_budget != nullptr ? _footer_budget->reserved_bytes() : 0U;
}

std::size_t HttpTransport::footer_stash_reserved_peak_bytes() const noexcept
{
  return _footer_budget != nullptr ? _footer_budget->peak_bytes() : 0U;
}

void HttpTransport::warmup(std::string_view bucket_url) noexcept
{
  try {
    if (_close_stop.stop_requested() || _reactors.empty() || _options.authorizer == nullptr) {
      return;
    }
    if (http::classify_uri(bucket_url) != http::uri_scheme_kind::s3) { return; }
    std::string bucket;
    try {
      bucket = http::parse_s3_bucket(bucket_url);
    } catch (...) {
      return;
    }
    if (auto const violation = http::check_s3_static_headers(_options.default_headers);
        violation.has_value()) {
      try {
        KVIKIO_LOG_WARN(
          "kvikio: skipping S3 warmup for 's3://%s/': %s", bucket.c_str(), violation->c_str());
      } catch (...) {
      }
      return;
    }

    // Let a repeated scan of the same bucket reach the idle-slot refresh at half age.
    auto const throttle =
      _options.conn_max_age.count() > 0
        ? std::chrono::duration_cast<std::chrono::milliseconds>(_options.conn_max_age) / 2
        : std::chrono::seconds{60};
    {
      std::lock_guard lock{_warm_mtx};
      auto const now = std::chrono::steady_clock::now();
      auto const it  = _last_warm.find(bucket);
      if (it != _last_warm.end() && (now - it->second) < throttle) { return; }
      if (_last_warm.size() >= 1024U) {
        std::erase_if(_last_warm, [&](auto const& kv) { return (now - kv.second) >= throttle; });
        // Warmup is best effort. Do not evict a live throttle and sign the same
        // bucket twice within the throttle interval during a burst of distinct buckets.
        if (_last_warm.size() >= 1024U) { return; }
      }
      _last_warm[bucket] = now;
    }

    for (auto const& reactor : _reactors) {
      reactor->warmup(bucket);
    }
  } catch (std::exception const& e) {
    try {
      auto const safe_msg = http::redact_urls_in_text(e.what());
      KVIKIO_LOG_WARN("kvikio: warmup failed: %s", safe_msg.c_str());
      (void)safe_msg;
    } catch (...) {
    }
  } catch (...) {
  }
}

void HttpTransport::list_objects_paged(std::string_view bucket,
                                       std::string_view prefix,
                                       std::size_t page_size,
                                       std::function<bool(ListObjectsV2Page const&)> const& sink,
                                       std::optional<std::size_t> max_scanned)
{
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: list_objects_paged() cannot be called from a reactor worker thread");
  }
  if (bucket.empty()) { throw_invalid("list_objects_paged bucket must not be empty"); }
  if (!sink) { throw_invalid("list_objects_paged sink must not be empty"); }
  if (max_scanned.has_value() && *max_scanned == 0U) {
    throw_invalid("list_objects_paged max_scanned must be > 0");
  }
  http::validate_s3_static_headers(_options.default_headers);
  if (_options.authorizer == nullptr) {
    throw CredentialError("kvikio: list_objects_paged() requires HttpOptions::authorizer");
  }

  auto const static_headers = http::merge_headers(_options.default_headers, {});
  auto const fetcher        = [this, &static_headers](std::string_view b,
                                               std::string_view /*p*/,
                                               std::string_view query) -> std::string {
    auto job               = std::make_shared<http::HttpControlJob>();
    job->kind              = http::HttpControlJob::Kind::LIST;
    job->origin            = http::RemoteObjectImpl::OriginKind::S3;
    job->bucket            = std::string{b};
    job->query             = std::string{query};
    job->redacted_path     = "s3://" + std::string{b} + "/";
    job->static_headers    = static_headers;
    job->capture_full_etag = false;

    run_control_blocking(job);

    if (job->error != nullptr) { std::rethrow_exception(job->error); }
    if (job->ec) {
      throw std::system_error(job->ec, "kvikio: LIST failed for " + job->redacted_path);
    }
    if (job->result.meta.status != 200U) {
      throw std::system_error(http::make_http_error(job->result.meta.status),
                              "kvikio: LIST returned HTTP " +
                                std::to_string(job->result.meta.status) + " for " +
                                job->redacted_path);
    }
    if (job->result.truncated || !job->result.body_complete) {
      throw std::system_error(
        http::make_error_code(http::errc::http_bad_message),
        "kvikio: LIST returned truncated or incomplete XML body for " + job->redacted_path);
    }
    return std::string{job->result.body.data(), job->result.body.size()};
  };

  http::s3::object_store_lister lister{
    fetcher, _options.list_max_scanned, _options.list_max_matches, "kvikio: list_objects_paged"};
  lister.list_objects_paged(bucket, prefix, page_size, sink, max_scanned);
}

std::vector<ListEntry> HttpTransport::list_objects(std::string_view bucket,
                                                   std::string_view prefix,
                                                   std::size_t page_size,
                                                   std::optional<std::size_t> max_keys,
                                                   std::optional<std::size_t> max_scanned)
{
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error("kvikio: list_objects() cannot be called from a reactor worker thread");
  }
  if (bucket.empty()) { throw_invalid("list_objects bucket must not be empty"); }
  if (max_keys.has_value() && *max_keys == 0U) {
    throw_invalid("list_objects max_keys must be > 0");
  }
  if (max_scanned.has_value() && *max_scanned == 0U) {
    throw_invalid("list_objects max_scanned must be > 0");
  }
  http::validate_s3_static_headers(_options.default_headers);
  if (_options.authorizer == nullptr) {
    throw CredentialError("kvikio: list_objects() requires HttpOptions::authorizer");
  }

  std::size_t const keys_cap = max_keys.value_or(_options.list_max_matches);
  std::vector<ListEntry> out;
  list_objects_paged(
    bucket,
    prefix,
    page_size,
    [&](ListObjectsV2Page const& page) {
      if (page.entries.size() > keys_cap - out.size()) {
        throw std::runtime_error("kvikio: list_objects: more than " + std::to_string(keys_cap) +
                                 " objects under s3://" + std::string{bucket} + "/" +
                                 std::string{prefix} + " — narrow the prefix");
      }
      out.insert(out.end(), page.entries.begin(), page.entries.end());
      return true;
    },
    max_scanned);
  return out;
}

void HttpTransport::resolve_footer_objects(
  std::uint64_t owner_id,
  std::span<std::string const> paths,
  std::function<void(FooterResolveResult)> const& on_result,
  std::stop_token stop)
{
  if (current_thread_in_footer_resolve_callback()) {
    throw std::logic_error(
      "kvikio: resolve_footer_objects() cannot be called re-entrantly from inside an on_result "
      "callback");
  }
  if (current_thread_in_reactor_worker()) {
    throw std::logic_error(
      "kvikio: resolve_footer_objects() cannot be called from a reactor worker thread");
  }
  if (paths.empty()) { throw_invalid("resolve_footer_objects paths must not be empty"); }
  if (!on_result) { throw_invalid("resolve_footer_objects callback must not be empty"); }
  if (_reactors.empty()) {
    throw std::system_error(
      ENOTSUP, std::generic_category(), "kvikio: HTTP transport has no active reactors");
  }

  std::size_t const max_inflight = effective_footer_resolve_max_inflight();
  if (max_inflight == 0U || _footer_budget == nullptr) {
    throw_invalid("resolve_footer_objects is disabled (footer_resolve_max_inflight == 0)");
  }
  std::size_t const probe_bytes = _options.footer_probe_bytes;
  if (probe_bytes > 0U && _footer_budget->capacity() < probe_bytes) {
    throw_invalid("footer_resolve_stash_budget must be >= footer_probe_bytes");
  }

  // Up-front allocation & parsing BEFORE FIFO admission or any callback delivery so any setup
  // `std::bad_alloc` leaves zero callbacks delivered and zero reservations taken, and any later
  // cancellation sweep completes without allocating.
  struct ParseErrorEntry {
    std::size_t index{0};
    std::string path{};
    std::exception_ptr error{};
  };

  struct ValidEntry {
    std::size_t index{0};
    std::string path{};
    std::string redacted_path{};
    http::RemoteObjectImpl::OriginKind origin{http::RemoteObjectImpl::OriginKind::S3};
    ObjectRef s3_ref{};
    std::optional<http::direct_http_binding> direct_binding{};
    BudgetLeaseGuard lease{};
  };

  auto const canceled = std::make_exception_ptr(
    std::system_error(canceled_error(), "kvikio: resolve_footer_objects canceled"));
  auto const oom_err = std::make_exception_ptr(std::bad_alloc{});

  auto const merged_default_headers = http::merge_headers(_options.default_headers, {});
  auto const s3_static_violation    = http::check_s3_static_headers(_options.default_headers);
  bool const dynamic_url_auth =
    (_options.authorizer != nullptr && _options.authorizer->handles_url_auth());

  std::vector<ParseErrorEntry> parse_errors;
  std::vector<ValidEntry> valid_entries;
  parse_errors.reserve(paths.size());
  valid_entries.reserve(paths.size());

  for (std::size_t i = 0; i < paths.size(); ++i) {
    std::string copied_path = paths[i];
    auto const scheme       = http::classify_uri(copied_path);
    if (scheme == http::uri_scheme_kind::s3) {
      if (_options.authorizer == nullptr) {
        parse_errors.push_back(ParseErrorEntry{
          i,
          std::move(copied_path),
          std::make_exception_ptr(CredentialError(
            "kvikio: resolve_footer_objects s3:// entry requires HttpOptions::authorizer"))});
        continue;
      }
      if (s3_static_violation.has_value()) {
        parse_errors.push_back(
          ParseErrorEntry{i,
                          std::move(copied_path),
                          std::make_exception_ptr(std::invalid_argument(*s3_static_violation))});
        continue;
      }
      try {
        auto ref      = http::parse_s3_uri(copied_path);
        auto redacted = http::redact_url_for_log(copied_path);
        ValidEntry entry{};
        entry.index         = i;
        entry.path          = std::move(copied_path);
        entry.redacted_path = std::move(redacted);
        entry.origin        = http::RemoteObjectImpl::OriginKind::S3;
        entry.s3_ref        = std::move(ref);
        valid_entries.push_back(std::move(entry));
      } catch (std::bad_alloc const&) {
        throw;
      } catch (...) {
        parse_errors.push_back(
          ParseErrorEntry{i, std::move(copied_path), std::current_exception()});
      }
      continue;
    }

    if (scheme == http::uri_scheme_kind::http || scheme == http::uri_scheme_kind::https) {
      try {
        auto binding  = http::make_direct_http_binding(copied_path, _options.default_headers, {});
        auto redacted = http::redact_url_for_log(copied_path);
        ValidEntry entry{};
        entry.index          = i;
        entry.path           = std::move(copied_path);
        entry.redacted_path  = std::move(redacted);
        entry.origin         = http::RemoteObjectImpl::OriginKind::DIRECT_HTTP;
        entry.direct_binding = std::move(binding);
        valid_entries.push_back(std::move(entry));
      } catch (std::bad_alloc const&) {
        throw;
      } catch (...) {
        parse_errors.push_back(
          ParseErrorEntry{i, std::move(copied_path), std::current_exception()});
      }
      continue;
    }

    parse_errors.push_back(
      ParseErrorEntry{i,
                      std::move(copied_path),
                      std::make_exception_ptr(std::invalid_argument(
                        "kvikio: resolve_footer_objects requires an s3:// or http(s):// URI"))});
  }

  auto const effective_inflight = std::max<std::size_t>(
    1U, std::min(max_inflight, std::max<std::size_t>(1U, valid_entries.size())));
  auto mailbox = std::make_shared<BatchMailbox>(effective_inflight);
  std::vector<std::shared_ptr<http::HttpControlJob>> local_done;
  local_done.reserve(effective_inflight);
  std::vector<std::size_t> slot_entries(effective_inflight, 0U);
  std::vector<std::size_t> free_slots;
  free_slots.reserve(effective_inflight);
  for (std::size_t s = 0; s < effective_inflight; ++s) {
    free_slots.push_back(effective_inflight - 1U - s);
  }

  // Unified batch stop token: fires on either caller cancellation or `IoContext::close()`.
  std::stop_source batch_stop_source;
  auto const batch_stop = batch_stop_source.get_token();
  std::stop_callback const close_forward{_close_stop,
                                         [&]() noexcept { batch_stop_source.request_stop(); }};
  std::stop_callback const caller_forward{stop,
                                          [&]() noexcept { batch_stop_source.request_stop(); }};

  std::exception_ptr callback_error;
  bool callback_aborted = false;

  auto deliver_guarded = [&](FooterResolveResult res) noexcept {
    try {
      ScopedFooterResolveCallbackGuard const cb_guard{};
      // Completed jobs can still be waiting in the mailbox when an earlier callback stops
      // the batch. Do not hand out a new lease after stop or overwrite an independent error.
      if (batch_stop.stop_requested() && !res.error) {
        res.object = {};
        res.footer = {};
        res.owner.reset();
        res.window_lo = 0;
        res.error     = canceled;
      }
      on_result(std::move(res));
    } catch (...) {
      if (callback_error == nullptr) { callback_error = std::current_exception(); }
      callback_aborted = true;
      batch_stop_source.request_stop();
    }
  };

  auto deliver_error = [&](std::size_t index, std::string&& path, std::exception_ptr err) noexcept {
    FooterResolveResult res{};
    res.index = index;
    res.path  = std::move(path);
    res.error = std::move(err);
    deliver_guarded(std::move(res));
  };

  auto cancel_from = [&](std::size_t parse_pos, std::size_t valid_pos) noexcept {
    for (std::size_t p = parse_pos; p < parse_errors.size(); ++p) {
      deliver_error(parse_errors[p].index, std::move(parse_errors[p].path), canceled);
    }
    for (std::size_t v = valid_pos; v < valid_entries.size(); ++v) {
      valid_entries[v].lease.release();
      deliver_error(valid_entries[v].index, std::move(valid_entries[v].path), canceled);
    }
  };

  // FIFO serialization per context (stop-aware for both caller `stop` and `_close_stop`).
  {
    std::unique_lock lk{_footer_resolve_mutex};
    std::uint64_t const ticket = _footer_resolve_next_ticket++;
    _footer_resolve_queue.push_back(ticket);
    bool const admitted = _footer_resolve_cv.wait(lk, batch_stop, [&] {
      return !_footer_resolve_active && !_footer_resolve_queue.empty() &&
             _footer_resolve_queue.front() == ticket;
    });
    if (!admitted) {
      std::erase(_footer_resolve_queue, ticket);
      lk.unlock();
      _footer_resolve_cv.notify_all();
      cancel_from(0U, 0U);
      if (callback_error != nullptr) { std::rethrow_exception(callback_error); }
      return;
    }
    _footer_resolve_active = true;
    _footer_resolve_queue.pop_front();
  }

  struct FifoReleaseGuard {
    HttpTransport* self;
    ~FifoReleaseGuard() noexcept
    {
      {
        std::lock_guard lk{self->_footer_resolve_mutex};
        self->_footer_resolve_active = false;
      }
      self->_footer_resolve_cv.notify_all();
    }
  } const fifo_guard{this};

  // Deliver per-entry parse / policy errors first.
  for (std::size_t p = 0; p < parse_errors.size(); ++p) {
    if (callback_aborted || batch_stop.stop_requested()) {
      cancel_from(p, 0U);
      if (callback_error != nullptr) { std::rethrow_exception(callback_error); }
      return;
    }
    deliver_error(
      parse_errors[p].index, std::move(parse_errors[p].path), std::move(parse_errors[p].error));
  }

  if (valid_entries.empty()) {
    if (callback_error != nullptr) { std::rethrow_exception(callback_error); }
    return;
  }

  if (callback_aborted || batch_stop.stop_requested()) {
    cancel_from(parse_errors.size(), 0U);
    if (callback_error != nullptr) { std::rethrow_exception(callback_error); }
    return;
  }

  auto* const reactor = pick_control_reactor();
  if (reactor == nullptr) {
    cancel_from(parse_errors.size(), 0U);
    if (callback_error != nullptr) { std::rethrow_exception(callback_error); }
    return;
  }

  std::stop_callback const abort_cb{batch_stop, [mailbox, reactor]() noexcept {
                                      {
                                        std::lock_guard lk{mailbox->mutex};
                                        mailbox->stopped = true;
                                        for (auto const& j : mailbox->active) {
                                          if (j != nullptr) {
                                            j->canceled.store(true, std::memory_order_release);
                                          }
                                        }
                                      }
                                      mailbox->cv.notify_all();
                                      reactor->wake_for_abort();
                                    }};

  auto make_job_for =
    [&](ValidEntry const& entry, http::HttpControlJob::Kind kind, std::size_t slot_idx) {
      auto job               = std::make_shared<http::HttpControlJob>();
      job->kind              = kind;
      job->origin            = entry.origin;
      job->redacted_path     = entry.redacted_path;
      job->static_headers    = merged_default_headers;
      job->probe_bytes       = (kind == http::HttpControlJob::Kind::PROBE) ? probe_bytes : 0U;
      job->tag               = slot_idx;
      job->capture_full_etag = true;
      if (entry.origin == http::RemoteObjectImpl::OriginKind::S3) {
        job->s3_ref = entry.s3_ref;
      } else {
        job->direct_url     = entry.path;
        job->direct_binding = entry.direct_binding;
      }
      job->on_done = [mailbox](std::shared_ptr<http::HttpControlJob> completed) noexcept {
        {
          std::lock_guard lk{mailbox->mutex};
          assert(mailbox->done.size() < mailbox->done.capacity());
          mailbox->done.push_back(std::move(completed));
        }
        mailbox->cv.notify_one();
      };
      return job;
    };

  auto make_stashless_object =
    [&](ValidEntry const& entry, std::size_t size, std::string raw_etag) -> IoObject {
    bool const warn_weak = should_warn_weak_etag(raw_etag, entry.redacted_path);
    std::shared_ptr<ObjectImpl const> impl;
    if (entry.origin == http::RemoteObjectImpl::OriginKind::S3) {
      impl = http::RemoteObjectImpl::make_s3(entry.path,
                                             entry.s3_ref,
                                             size,
                                             std::move(raw_etag),
                                             _options.default_headers,
                                             {},
                                             {},
                                             {},
                                             0U,
                                             warn_weak);
    } else {
      impl = http::RemoteObjectImpl::make_direct(entry.path,
                                                 *entry.direct_binding,
                                                 size,
                                                 std::move(raw_etag),
                                                 _options.default_headers,
                                                 {},
                                                 dynamic_url_auth,
                                                 {},
                                                 {},
                                                 0U,
                                                 warn_weak);
    }
    return IoContextImpl::make_object(std::move(impl), owner_id);
  };

  auto safe_control_error = [&](http::HttpControlJob const& job,
                                char const* verb) noexcept -> std::exception_ptr {
    try {
      return make_control_error(job, verb);
    } catch (std::bad_alloc const&) {
      return oom_err;
    } catch (...) {
      return std::current_exception();
    }
  };

  std::size_t next_idx = 0U;
  std::size_t inflight = 0U;

  while (next_idx < valid_entries.size() || inflight > 0U) {
    // Submit as many entries as concurrency cap and stash budget permit.
    while (next_idx < valid_entries.size() && inflight < effective_inflight && !callback_aborted &&
           !batch_stop.stop_requested()) {
      auto& entry = valid_entries[next_idx];
      if (probe_bytes > 0U) {
        if (_footer_budget->try_acquire(probe_bytes)) {
          entry.lease = BudgetLeaseGuard{_footer_budget, probe_bytes};
        } else if (inflight > 0U) {
          // Wait for an in-flight probe to finish and release or shrink its lease.
          break;
        } else {
          // No in-flight probes: block until an external `owner` drops or `batch_stop` fires.
          if (!_footer_budget->acquire(probe_bytes, batch_stop)) { break; }
          entry.lease = BudgetLeaseGuard{_footer_budget, probe_bytes};
        }
      }

      std::size_t const slot_idx = free_slots.back();
      free_slots.pop_back();

      std::exception_ptr submit_err;
      bool posted = false;
      try {
        auto const kind =
          (probe_bytes > 0U) ? http::HttpControlJob::Kind::PROBE : http::HttpControlJob::Kind::HEAD;
        auto job             = make_job_for(entry, kind, slot_idx);
        bool already_stopped = false;
        {
          std::lock_guard lk{mailbox->mutex};
          already_stopped = mailbox->stopped;
          if (!already_stopped) { mailbox->active[slot_idx] = job; }
        }
        if (already_stopped) {
          entry.lease.release();
          free_slots.push_back(slot_idx);
          break;
        }
        std::exception_ptr fatal_err;
        if (reactor->post_control(job, fatal_err)) {
          posted = true;
        } else {
          {
            std::lock_guard lk{mailbox->mutex};
            mailbox->active[slot_idx].reset();
          }
          submit_err = (fatal_err != nullptr) ? fatal_err : canceled;
        }
      } catch (std::bad_alloc const&) {
        {
          std::lock_guard lk{mailbox->mutex};
          mailbox->active[slot_idx].reset();
        }
        submit_err = oom_err;
      } catch (...) {
        {
          std::lock_guard lk{mailbox->mutex};
          mailbox->active[slot_idx].reset();
        }
        submit_err = std::current_exception();
      }

      if (posted) {
        slot_entries[slot_idx] = next_idx;
        ++next_idx;
        ++inflight;
      } else {
        entry.lease.release();
        free_slots.push_back(slot_idx);
        deliver_error(entry.index, std::move(entry.path), std::move(submit_err));
        ++next_idx;
      }
    }

    if (inflight == 0U) { break; }

    local_done.clear();
    {
      std::unique_lock lk{mailbox->mutex};
      mailbox->cv.wait(lk, [&] { return !mailbox->done.empty(); });
      for (auto& j : mailbox->done) {
        local_done.push_back(std::move(j));
      }
      mailbox->done.clear();
    }

    for (auto& job : local_done) {
      std::size_t const slot_idx  = job->tag;
      std::size_t const entry_idx = slot_entries[slot_idx];
      auto& entry                 = valid_entries[entry_idx];
      {
        std::lock_guard lk{mailbox->mutex};
        mailbox->active[slot_idx].reset();
      }

      if (callback_aborted) {
        std::vector<char>{}.swap(job->result.body);
        entry.lease.release();
        --inflight;
        free_slots.push_back(slot_idx);
        deliver_error(entry.index, std::move(entry.path), canceled);
        continue;
      }

      if (job->kind == http::HttpControlJob::Kind::PROBE) {
        VerifiedSuffixProbe verified{};
        auto const outcome = classify_probe_job(*job, probe_bytes, verified);
        if (outcome == ProbeOutcome::USABLE_SUFFIX_206) {
          FooterResolveResult res{};
          std::exception_ptr build_err;
          try {
            std::string raw_etag = extract_raw_etag(job->result);
            auto obj  = make_stashless_object(entry, verified.object_size, std::move(raw_etag));
            auto body = std::move(job->result.body);
            std::size_t const len = body.size();
            auto storage =
              std::make_shared<http::LeasedByteStorage>(std::move(body), _footer_budget, 0U);
            // Shrink and disarm `entry.lease` only AFTER `LeasedByteStorage` allocation succeeds.
            entry.lease.shrink_to(len);
            storage->reserved = entry.lease.detach();
            auto const* ptr   = reinterpret_cast<std::byte const*>(storage->bytes.data());
            std::shared_ptr<std::byte const> owner{std::move(storage), ptr};

            res.index     = entry.index;
            res.path      = std::move(entry.path);
            res.object    = std::move(obj);
            res.owner     = std::move(owner);
            res.footer    = std::span<std::byte const>{ptr, len};
            res.window_lo = verified.window_lo;
          } catch (std::bad_alloc const&) {
            std::vector<char>{}.swap(job->result.body);
            entry.lease.release();
            build_err = oom_err;
          } catch (...) {
            std::vector<char>{}.swap(job->result.body);
            entry.lease.release();
            build_err = std::current_exception();
          }

          --inflight;
          free_slots.push_back(slot_idx);
          if (build_err != nullptr) {
            deliver_error(entry.index, std::move(entry.path), std::move(build_err));
          } else {
            deliver_guarded(std::move(res));
          }
          continue;
        }

        if (outcome == ProbeOutcome::FALLBACK_TO_HEAD) {
          // Free probe payload before releasing stash lease prior to issuing the single HEAD
          // fallback.
          std::vector<char>{}.swap(job->result.body);
          entry.lease.release();
          if (callback_aborted || batch_stop.stop_requested()) {
            --inflight;
            free_slots.push_back(slot_idx);
            deliver_error(entry.index, std::move(entry.path), canceled);
            continue;
          }

          std::exception_ptr head_submit_err;
          bool head_posted = false;
          try {
            auto head_job        = make_job_for(entry, http::HttpControlJob::Kind::HEAD, slot_idx);
            bool already_stopped = false;
            {
              std::lock_guard lk{mailbox->mutex};
              already_stopped = mailbox->stopped;
              if (!already_stopped) { mailbox->active[slot_idx] = head_job; }
            }
            if (already_stopped) {
              head_submit_err = canceled;
            } else {
              std::exception_ptr fatal_err;
              if (reactor->post_control(head_job, fatal_err)) {
                head_posted = true;
              } else {
                {
                  std::lock_guard lk{mailbox->mutex};
                  mailbox->active[slot_idx].reset();
                }
                head_submit_err = (fatal_err != nullptr) ? fatal_err : canceled;
              }
            }
          } catch (std::bad_alloc const&) {
            {
              std::lock_guard lk{mailbox->mutex};
              mailbox->active[slot_idx].reset();
            }
            head_submit_err = oom_err;
          } catch (...) {
            {
              std::lock_guard lk{mailbox->mutex};
              mailbox->active[slot_idx].reset();
            }
            head_submit_err = std::current_exception();
          }

          if (!head_posted) {
            --inflight;
            free_slots.push_back(slot_idx);
            deliver_error(entry.index, std::move(entry.path), std::move(head_submit_err));
          }
          // When `head_posted`, `slot_idx` and `inflight` remain owned by `entry`.
          continue;
        }

        // `ProbeOutcome::DIRECT_ERROR`
        std::vector<char>{}.swap(job->result.body);
        entry.lease.release();
        --inflight;
        free_slots.push_back(slot_idx);
        deliver_error(entry.index, std::move(entry.path), safe_control_error(*job, "footer probe"));
        continue;
      }

      // `HttpControlJob::Kind::HEAD` (direct when `footer_probe_bytes == 0` or after fallback).
      std::vector<char>{}.swap(job->result.body);
      entry.lease.release();
      --inflight;
      free_slots.push_back(slot_idx);

      FooterResolveResult res{};
      std::exception_ptr head_err;
      try {
        auto const size      = validate_head_job(*job);
        std::string raw_etag = extract_raw_etag(job->result);
        auto obj             = make_stashless_object(entry, size, std::move(raw_etag));
        res.index            = entry.index;
        res.path             = std::move(entry.path);
        res.object           = std::move(obj);
      } catch (std::bad_alloc const&) {
        head_err = oom_err;
      } catch (...) {
        head_err = std::current_exception();
      }
      if (head_err != nullptr) {
        deliver_error(entry.index, std::move(entry.path), std::move(head_err));
      } else {
        deliver_guarded(std::move(res));
      }
    }
    local_done.clear();
  }

  // Deliver cancellation for any entries that were never submitted.
  if (next_idx < valid_entries.size()) { cancel_from(parse_errors.size(), next_idx); }

  if (callback_error != nullptr) { std::rethrow_exception(callback_error); }
}

std::unique_ptr<Transport> make_http_transport(
  HttpOptions const& options,
  http::http_pool_placement const& placement,
  std::shared_ptr<HostStagingAllocator> host_staging_allocator,
  CudaFaultCallback on_cuda_fault,
  WorkerExitListener* on_exit,
  std::stop_token close_stop)
{
  return std::make_unique<HttpTransport>(options,
                                         placement,
                                         std::move(host_staging_allocator),
                                         on_cuda_fault,
                                         on_exit,
                                         std::move(close_stop));
}

}  // namespace kvikio::experimental::detail
