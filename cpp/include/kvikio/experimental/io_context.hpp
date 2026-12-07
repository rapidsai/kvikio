/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <exec/async_scope.hpp>
#include <stdexec/execution.hpp>

#include <cstddef>
#include <exception>
#include <future>
#include <memory>
#include <span>
#include <utility>

#include <kvikio/detail/posix_io.hpp>
#include <kvikio/threadpool_wrapper.hpp>

namespace kvikio::experimental {

/** A host destination and byte offset in a borrowed POSIX file. */
struct read_request {
  int fd;
  std::span<std::byte> destination;
  std::size_t offset = 0;
  int direct_fd      = -1;
};

struct read_options {
  ThreadPool* pool = nullptr;  ///< Override the context's default pool.
};

namespace detail {

inline std::size_t read_host(
  int fd, void* buffer, std::size_t size, std::size_t offset, int direct_fd)
{
  return kvikio::detail::posix_host_read<kvikio::detail::PartialIO::NO>(
    fd, buffer, size, offset, direct_fd);
}

// A queued task retains the right to complete the operation. If it is discarded,
// report stopped so the legacy future gets the same broken-promise error as submit_task.
template <class Receiver>
struct pool_operation {
  using operation_state_concept = stdexec::operation_state_tag;

  ThreadPool* pool;
  Receiver receiver;

  struct queued_task {
    explicit queued_task(pool_operation* op) : op{op} {}
    queued_task(queued_task const&)            = delete;
    queued_task& operator=(queued_task const&) = delete;

    ~queued_task()
    {
      if (op != nullptr) { stdexec::set_stopped(std::move(op->receiver)); }
    }

    void run() noexcept
    {
      auto* current = std::exchange(op, nullptr);
      stdexec::set_value(std::move(current->receiver));
    }

    pool_operation* op;
  };

  void start() noexcept
  {
    std::shared_ptr<queued_task> pending;
    try {
      pending = std::make_shared<queued_task>(this);
      pool->detach_task([pending]() noexcept { pending->run(); });
    } catch (...) {
      if (pending) { pending->op = nullptr; }
      stdexec::set_error(std::move(receiver), std::current_exception());
    }
  }
};

struct pool_sender {
  using sender_concept = stdexec::sender_tag;
  using completion_signatures =
    stdexec::completion_signatures<stdexec::set_value_t(),
                                   stdexec::set_error_t(std::exception_ptr),
                                   stdexec::set_stopped_t()>;

  ThreadPool* pool;

  template <class Receiver>
  pool_operation<Receiver> connect(Receiver receiver) const
  {
    return {pool, std::move(receiver)};
  }
};

template <class Read>
auto prepare_read(ThreadPool& pool, Read read)
{
  return pool_sender{&pool} | stdexec::then(std::move(read));
}

template <class Sender>
class future_operation {
  struct receiver {
    using receiver_concept = stdexec::receiver_tag;
    future_operation* owner;

    stdexec::env<> get_env() const noexcept { return {}; }

    void set_value(std::size_t value) noexcept
    {
      std::unique_ptr<future_operation> state{owner};
      state->promise_.set_value(value);
    }

    void set_error(std::exception_ptr error) noexcept
    {
      std::unique_ptr<future_operation> state{owner};
      state->promise_.set_exception(std::move(error));
    }

    void set_stopped() noexcept
    {
      // Destroy the unsatisfied promise. A caller whose pool purges the task
      // observes future_errc::broken_promise, as with ThreadPool::submit_task().
      std::unique_ptr<future_operation> state{owner};
    }
  };

 public:
  explicit future_operation(Sender sender)
    : operation_{stdexec::connect(std::move(sender), receiver{this})}
  {
  }

  static std::future<std::size_t> start(Sender sender)
  {
    auto state  = std::make_unique<future_operation>(std::move(sender));
    auto future = state->promise_.get_future();
    // Start queues the read before returning. Terminal completion owns the
    // operation state from here on, including when completion is synchronous.
    auto* operation = &state.release()->operation_;
    stdexec::start(*operation);
    return future;
  }

 private:
  std::promise<std::size_t> promise_;
  stdexec::connect_result_t<Sender, receiver> operation_;
};

template <class Sender>
std::future<std::size_t> to_future(Sender sender)
{
  return future_operation<Sender>::start(std::move(sender));
}

}  // namespace detail

/**
 * @brief Experimental eager single-range read context.
 *
 * Pools, file descriptors, and destination memory are borrowed through
 * completion. Keep the context alive while observing results, and destroy it
 * outside any borrowed pool's workers. Wait for pending reads before resetting
 * or purging a borrowed pool. Completion may run on an I/O worker.
 */
class io_context {
 public:
  explicit io_context(ThreadPool& pool) : pool_{pool} {}

  io_context(io_context const&)            = delete;
  io_context& operator=(io_context const&) = delete;
  ~io_context() { (void)stdexec::sync_wait(scope_.on_empty()); }

  /**
   * @brief Queue a read immediately and return a sender that observes its result.
   *
   * Completion reports the byte count or an error after the destination is no
   * longer in use. A short read is an error. The pool can be selected per request.
   */
  [[nodiscard]] stdexec::sender auto read(read_request request, read_options options = {})
  {
    auto& pool = options.pool == nullptr ? pool_ : *options.pool;
    return scope_.spawn_future(detail::prepare_read(pool, [request] {
      return detail::read_host(request.fd,
                               request.destination.data(),
                               request.destination.size(),
                               request.offset,
                               request.direct_fd);
    }));
  }

 private:
  ThreadPool& pool_;
  exec::async_scope scope_;
};

}  // namespace kvikio::experimental
