/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>

#include "experimental/http/header_validation.hpp"
#include "experimental/http/http_object.hpp"
#include "experimental/http/net/shared_services.hpp"
#include "experimental/http/net/uring_transport.hpp"
#include "experimental/http/placement/reactor_placement.hpp"
#include "experimental/request.hpp"
#include "experimental/transport.hpp"

namespace kvikio::experimental::detail {
class DynamicStagingPartition;
}  // namespace kvikio::experimental::detail

namespace kvikio::experimental::detail::http {

/**
 * @brief One control-plane HTTP exchange (`HEAD`, and later `PROBE`/`LIST`/`WARM`) routed through
 * an `HttpReactor` worker thread.
 */
struct HttpControlJob {
  enum class Kind : std::uint8_t {
    HEAD,
    PROBE,
    LIST,
    WARM,
  };

  /// Optional caller-owned lease/budget object; declared first so it outlives `result`.
  std::shared_ptr<void> retained{};

  Kind kind{Kind::HEAD};
  RemoteObjectImpl::OriginKind origin{RemoteObjectImpl::OriginKind::S3};
  ObjectRef s3_ref{};
  std::string direct_url{};
  std::string redacted_path{};
  std::optional<direct_http_binding> direct_binding{};
  std::vector<HttpHeader> static_headers{};
  std::string bucket{};
  std::string query{};
  std::size_t probe_bytes{0};
  std::size_t tag{0};
  bool fresh_connection{false};
  bool capture_full_etag{true};

  std::size_t attempt{0};
  bool stale_retried{false};
  std::atomic<bool> canceled{false};

  // Outcome published by the worker before setting `done = true`.
  net::exchange_result result{};
  std::error_code ec{};
  bool exhausted{false};
  std::string last_error{};
  std::exception_ptr error{};

  /// Optional completion callback invoked on the worker thread after `done = true`.
  std::function<void(std::shared_ptr<HttpControlJob> const&)> on_done{};

  /// Intrusive FIFO link used only while queued in `_control_incoming` / worker private queue.
  std::shared_ptr<HttpControlJob> intake_next{};

  std::mutex mutex;
  std::condition_variable cv;
  bool done{false};

  void wait()
  {
    std::unique_lock lock{mutex};
    cv.wait(lock, [this] { return done; });
  }
};

/// Startup configuration for one `HttpReactor`.
struct HttpReactorConfig {
  HttpOptions const* options{nullptr};
  net::shared_services* services{nullptr};
  http_pool_plan const* plan{nullptr};
  std::size_t reactor_index{0};
  std::string thread_name{};
  CudaFaultCallback on_cuda_fault{};
  WorkerExitListener* on_exit{nullptr};
  std::span<void* const> staging_blocks{};
  std::size_t staging_block_bytes{0};
  DynamicStagingPartition* dynamic_staging{nullptr};
};

/**
 * @brief Single-threaded HTTP/1.1 + TLS io_uring reactor worker.
 *
 * Owns its own `net::uring_transport`, connection slots, retry timer/heap, and 2-tier priority
 * intake queue protected by `_intake_mutex`. Supports both `HttpWaitMode::EPOLL` and
 * `HttpWaitMode::URING`.
 */
class HttpReactor final {
 public:
  explicit HttpReactor(HttpReactorConfig config);
  ~HttpReactor();

  HttpReactor(HttpReactor const&)            = delete;
  HttpReactor& operator=(HttpReactor const&) = delete;

  /// Spawn the worker thread and wait until ring setup, `watch_fd` probe (in URING mode), and
  /// placement finish. Propagates any startup error after joining the thread cleanly.
  void start();

  /// Enqueue a `RequestNode` onto the 2-tier priority intake queue. If `heap_owned` is true, the
  /// reactor deletes `node` once all slices in the node are expanded or canceled.
  /// If the reactor is no longer accepting, deletes `node` (when `heap_owned`) and settles its
  /// credit with an error/cancellation directly.
  void enqueue(RequestNode* node, bool heap_owned) noexcept;

  /// Post a control-plane job (`HEAD`, etc.). Returns `false` (leaving `job` untouched) if the
  /// reactor is no longer accepting; when rejected due to a fatal worker fault, stores that
  /// exception in @p fatal_out (otherwise resets @p fatal_out to null).
  [[nodiscard]] bool post_control(std::shared_ptr<HttpControlJob> job,
                                  std::exception_ptr& fatal_out) noexcept;

  /// Wake the worker immediately to scan for stopped data requests and canceled control jobs.
  void wake_for_abort() noexcept;

  /// Request asynchronous best-effort warm-up of idle connection slots for @p bucket.
  void warmup(std::string bucket) noexcept;

  /// Request immediate reclaim of idle dynamic staging blocks on this reactor (non-blocking).
  void request_idle_staging_reclaim() noexcept;

  /// Stop accepting new work and wake the worker to cancel and drain all in-flight operations.
  void request_stop() noexcept;

  /// Request stop and join the worker thread.
  void shutdown() noexcept;

  [[nodiscard]] bool on_worker_thread() const noexcept;
  [[nodiscard]] bool is_accepting() const noexcept
  {
    return _accepting_hint.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t queued_bytes() const noexcept
  {
    return _queued_bytes.load(std::memory_order_relaxed);
  }
  [[nodiscard]] HttpTransportStats stats() const noexcept;

 private:
  struct IntrusiveNodeQueue {
    RequestNode* head{nullptr};
    RequestNode* tail{nullptr};

    [[nodiscard]] bool empty() const noexcept { return head == nullptr; }

    void push_back(RequestNode* node) noexcept
    {
      node->next = nullptr;
      if (tail != nullptr) {
        tail->next = node;
      } else {
        head = node;
      }
      tail = node;
    }

    void push_front(RequestNode* node) noexcept
    {
      node->next = head;
      head       = node;
      if (tail == nullptr) { tail = node; }
    }

    [[nodiscard]] RequestNode* pop_front() noexcept
    {
      auto* const node = head;
      if (node == nullptr) { return nullptr; }
      head       = node->next;
      node->next = nullptr;
      if (head == nullptr) { tail = nullptr; }
      return node;
    }

    [[nodiscard]] RequestNode* take_all() noexcept
    {
      auto* const h = head;
      head          = nullptr;
      tail          = nullptr;
      return h;
    }
  };

  struct IntrusiveControlQueue {
    std::shared_ptr<HttpControlJob> head{};
    HttpControlJob* tail{nullptr};

    IntrusiveControlQueue()                                        = default;
    IntrusiveControlQueue(IntrusiveControlQueue const&)            = delete;
    IntrusiveControlQueue& operator=(IntrusiveControlQueue const&) = delete;
    ~IntrusiveControlQueue() noexcept { clear(); }

    [[nodiscard]] bool empty() const noexcept { return head == nullptr; }

    void push_front(std::shared_ptr<HttpControlJob> job) noexcept
    {
      if (!head) { tail = job.get(); }
      job->intake_next = std::move(head);
      head             = std::move(job);
    }

    void push_back(std::shared_ptr<HttpControlJob> job) noexcept
    {
      job->intake_next.reset();
      auto* const raw = job.get();
      if (tail != nullptr) {
        tail->intake_next = std::move(job);
      } else {
        head = std::move(job);
      }
      tail = raw;
    }

    [[nodiscard]] std::shared_ptr<HttpControlJob> pop_front() noexcept
    {
      if (head == nullptr) { return {}; }
      auto job = std::move(head);
      head     = std::move(job->intake_next);
      if (head == nullptr) { tail = nullptr; }
      return job;
    }

    void append_from(IntrusiveControlQueue& other) noexcept
    {
      if (other.head == nullptr) { return; }
      if (tail != nullptr) {
        tail->intake_next = std::move(other.head);
      } else {
        head = std::move(other.head);
      }
      tail       = other.tail;
      other.tail = nullptr;
    }

    void clear() noexcept
    {
      while (head != nullptr) {
        auto job = std::move(head);
        head     = std::move(job->intake_next);
      }
      tail = nullptr;
    }
  };

  struct WorkerState;

  void write_wakeup() noexcept;
  void worker_entry(std::mutex& start_mutex,
                    std::condition_variable& start_cv,
                    bool& start_done,
                    std::exception_ptr& start_error) noexcept;

  HttpReactorConfig _config;
  int _wakeup_fd{-1};

  mutable std::mutex _intake_mutex;
  IntrusiveNodeQueue _high_incoming{};
  IntrusiveNodeQueue _low_incoming{};
  IntrusiveControlQueue _control_incoming{};
  bool _abort_requested{false};
  bool _warm_requested{false};
  std::string _warm_bucket{};
  bool _stop_requested{false};
  bool _accepting{true};
  bool _sleeping{false};
  std::exception_ptr _fatal_error{};

  alignas(64) std::atomic<std::size_t> _queued_bytes{0};
  std::atomic<bool> _accepting_hint{true};
  // Only a scheduling hint between grants. Sleep/wakeup still checks the queues under the lock.
  std::atomic<bool> _intake_pending{false};

  HttpTransportStats _published_stats{};

  std::thread _worker;
  std::atomic<std::thread::id> _worker_id{};
};

/// Convert public `HttpTlsOptions` to internal `tls::config`.
[[nodiscard]] tls::config make_tls_config(HttpTlsOptions const& opts);

/// Build `net::dns_options` from `HttpOptions`.
[[nodiscard]] net::dns_options make_dns_options(HttpOptions const& opts) noexcept;

/// White-box test observer invoked inside `epoll_wait_precise` when the `epoll_pwait2` syscall
/// path executes (passing the exact `timespec` sent to the kernel, syscall rc, and errno).
using EpollPwait2Observer = void (*)(timespec const* timeout, int rc, int err) noexcept;

/// Install or clear a process-wide white-box observer for `epoll_pwait2` waits.
void set_epoll_pwait2_observer_for_testing(EpollPwait2Observer observer) noexcept;

/// White-box test observer invoked on every `HttpWaitMode::URING` reactor wait right before
/// `uring_transport::wait()` (`timeout_ns < 0` means infinite).
using UringWaitObserver = void (*)(std::int64_t timeout_ns) noexcept;

/// Install or clear a process-wide white-box observer for `URING` reactor waits.
void set_uring_wait_observer_for_testing(UringWaitObserver observer) noexcept;

/// White-box test toggle: bypasses the pure-device `hard_max` staging clamp so tests can exercise
/// deterministic `ENOMEM` exhaustion when zero blocks are held in flight.
void set_disable_staging_hard_cap_for_testing(bool disable) noexcept;

/// White-box test hook invoked on the HTTP reactor worker right after constructing its
/// `net::uring_transport` (`is_init == true`) and right before blocking in `wait_for_events()`
/// (`is_init == false`; returning `true` skips the blocking wait to drain synthetic CQEs).
using TransportTestHook = bool (*)(net::uring_transport& transport, bool is_init) noexcept;

/// Install or clear a process-wide white-box transport lifecycle hook for HTTP reactors.
void set_transport_test_hook_for_testing(TransportTestHook hook) noexcept;

/// White-box test observer invoked after `_intake_mutex` O(1) intake steps (`lock_held_steps`)
/// and worker-private queue node visits (`private_visits`).
using IntakeObserver = void (*)(std::size_t lock_held_steps, std::size_t private_visits) noexcept;

/// Install or clear a process-wide white-box intake queue complexity observer for HTTP reactors.
void set_intake_observer_for_testing(IntakeObserver observer) noexcept;

}  // namespace kvikio::experimental::detail::http
