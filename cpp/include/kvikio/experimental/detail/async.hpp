/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#if defined(__CUDACC__) && defined(__CUDACC_VER_MAJOR__) && \
  (__CUDACC_VER_MAJOR__ < 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ < 5))
#error \
  "kvikio/experimental async headers require a host C++20 compiler (or nvcc >= 13.5) because stdexec v0.11.0 is unsupported by older nvcc frontends; include <kvikio/experimental/io_types.hpp> for pure data types"
#endif

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

#include <cuda.h>

// GCC 15 at -O1 can emit a false-positive -Wmaybe-uninitialized inside stdexec v0.11.0's variant
// destructor when consumers instantiate algorithms over stdexec headers from a non-system prefix.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <stdexec/execution.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <kvikio/experimental/io_types.hpp>
#include <kvikio/shim/utils.hpp>

/**
 * @file async.hpp
 * @brief Lazy sender types, opaque SBO operation states, and intrusive waiter interface.
 *
 * Local ops carry a request descriptor by value and construct their concrete state in place inside
 * `BasicSender::Operation` at `connect()` (see `io_context.hpp` for allocation bounds); shared or
 * large-state ops (`close()`, remote backends) fall back at call time to ref-counted `AsyncSource`.
 */

namespace kvikio::experimental::detail {

class ObjectImpl;
class SubmitGate;
class Transport;

enum class Outcome : std::uint8_t { PENDING, VALUE, ERROR, STOPPED };

/**
 * @brief Intrusive waiter filled and notified once by the library.
 *
 * `result` (and `error` or `value`) is set before calling `notify`, and the waiter is never
 * touched afterwards since `notify` may destroy it.
 */
struct WaiterBase {
  void (*notify)(WaiterBase*) noexcept {nullptr};
  WaiterBase* next{nullptr};  ///< intrusive list of waiters on one source
  Outcome result{Outcome::PENDING};
  std::exception_ptr error{};
};

template <class T>
struct Waiter : WaiterBase {
  std::optional<T> value{};
};

template <>
struct Waiter<void> : WaiterBase {};

/**
 * @brief Common start/stop interface implemented by both inline SBO ops and heap `AsyncSource`s.
 */
class KVIKIO_EXPORT AsyncOp {
 public:
  AsyncOp(AsyncOp const&)            = delete;
  AsyncOp& operator=(AsyncOp const&) = delete;
  AsyncOp(AsyncOp&&)                 = delete;
  AsyncOp& operator=(AsyncOp&&)      = delete;

  virtual void start_bytes(Waiter<std::size_t>& waiter) noexcept;
  virtual void start_done(Waiter<void>& waiter) noexcept;
  virtual void request_stop() noexcept {}

 protected:
  AsyncOp()  = default;
  ~AsyncOp() = default;
};

/**
 * @brief In-place operation state owned directly by `BasicSender::Operation`'s SBO buffer.
 */
class KVIKIO_EXPORT InlineOp : public AsyncOp {
 public:
  /// Invoke the concrete destructor (and release heap storage when fallback allocation was used).
  virtual void destroy() noexcept = 0;

 protected:
  InlineOp()  = default;
  ~InlineOp() = default;
};

/**
 * @brief Reference-counted lazy async operation for shared (`close()`) or heap-fallback backends.
 */
class KVIKIO_EXPORT AsyncSource : public AsyncOp {
 public:
  virtual void add_ref() noexcept = 0;
  virtual void release() noexcept = 0;

 protected:
  AsyncSource()  = default;
  ~AsyncSource() = default;
};

/**
 * @brief Owning reference to an `AsyncSource`.
 */
class SourceRef {
 public:
  SourceRef() noexcept = default;
  /// Adopt one reference the caller already holds.
  explicit SourceRef(AsyncSource* source) noexcept : _source{source} {}
  ~SourceRef() { reset(); }

  SourceRef(SourceRef const& other) noexcept : _source{other._source}
  {
    if (_source != nullptr) { _source->add_ref(); }
  }
  SourceRef& operator=(SourceRef const& other) noexcept
  {
    SourceRef copy{other};
    swap(copy);
    return *this;
  }
  SourceRef(SourceRef&& other) noexcept : _source{std::exchange(other._source, nullptr)} {}
  SourceRef& operator=(SourceRef&& other) noexcept
  {
    SourceRef moved{std::move(other)};
    swap(moved);
    return *this;
  }

  void reset() noexcept
  {
    if (auto* source = std::exchange(_source, nullptr); source != nullptr) { source->release(); }
  }
  void swap(SourceRef& other) noexcept { std::swap(_source, other._source); }

  [[nodiscard]] AsyncSource* get() const noexcept { return _source; }
  explicit operator bool() const noexcept { return _source != nullptr; }

 private:
  AsyncSource* _source{nullptr};
};

/// Move-only pointer wrapper that clears the moved-from source to null.
template <class T>
struct ResetOnMove {
  T value{nullptr};

  ResetOnMove() noexcept = default;
  // NOLINTNEXTLINE(google-explicit-constructor)
  ResetOnMove(T ptr) noexcept : value{ptr} {}
  ResetOnMove(ResetOnMove&& other) noexcept : value{std::exchange(other.value, nullptr)} {}
  ResetOnMove& operator=(ResetOnMove&& other) noexcept
  {
    value = std::exchange(other.value, nullptr);
    return *this;
  }
  ResetOnMove(ResetOnMove const&)            = delete;
  ResetOnMove& operator=(ResetOnMove const&) = delete;

  explicit operator bool() const noexcept { return value != nullptr; }
};

/// Move-only descriptor carried by value in `BytesSender` until `connect()` emplaces the op.
struct BytesRequestDesc {
  using EmplaceFn = InlineOp* (*)(BytesRequestDesc&&, void*, std::size_t) noexcept;
  using Payload   = std::variant<std::monostate,
                                 ReadSlice,
                                 std::span<ReadSlice const>,
                                 WriteSlice,
                                 std::span<WriteSlice const>>;

  ResetOnMove<EmplaceFn> emplace{};
  Transport* transport{nullptr};
  SubmitGate* gate{nullptr};
  std::shared_ptr<ObjectImpl const> object{};
  Payload payload{};
  ReadyChunkCallback on_chunk_ready{};
  /// On-demand per-slice delivered byte counters, allocated only when `on_chunk_ready` is set and
  /// a contiguous slice exceeds the transport's single-op byte limit (or spans multiple staged
  /// ops).
  std::unique_ptr<std::atomic<std::size_t>[]> slice_delivered{};
  std::size_t total_bytes{0};
  std::size_t non_empty_slices{0};
  IoPriority priority{IoPriority::AUTO};
  DirectIoPolicy direct_io{DirectIoPolicy::AUTO};
  GdsPolicy gds{GdsPolicy::AUTO};
  bool flush{false};
  int device_id{-1};
  CUstream stream{nullptr};
  /// Debug-mode named-field hash of borrowed slice/chunk descriptors. Kept unconditionally so
  /// `BytesRequestDesc` and `BytesSender` preserve identical layout/ABI across Debug and Release
  /// translation units; hash computation and checks remain gated on `#ifndef NDEBUG` inside the
  /// library implementation.
  std::uint64_t debug_hash{0};
  bool verify_borrowed{false};

  explicit operator bool() const noexcept { return static_cast<bool>(emplace); }
};

/// Inline SBO capacity for `BytesSender::Operation` (accommodates `ReadOp` with two inline
/// `RequestNode`s sharing immutable request state on `RequestCore`, while ops with custom
/// schedulers or large remote state use the `SourceRef` fallback; experimental ABI is not yet
/// frozen).
inline constexpr std::size_t bytes_inline_op_size = 480;

template <class T>
struct ValueSignature {
  using type = stdexec::set_value_t(T);
};

template <>
struct ValueSignature<void> {
  using type = stdexec::set_value_t();
};

/**
 * @brief Move-only lazy sender backed by either an inline SBO `InlineOp` or a heap `AsyncSource`.
 *
 * Destroying an unstarted sender has no side effects and submits no I/O. Once connected and
 * started, the operation observes the receiver's stop token and forwards stop requests to the
 * active `AsyncOp`.
 */
template <class T, class Desc, std::size_t InlineBytes, void (AsyncOp::*Start)(Waiter<T>&) noexcept>
class BasicSender {
 public:
  static constexpr bool has_inline_op = InlineBytes > 0 && !std::is_same_v<Desc, std::monostate>;

  using sender_concept = stdexec::sender_t;
  using completion_signatures =
    stdexec::completion_signatures<typename ValueSignature<T>::type,
                                   stdexec::set_error_t(std::exception_ptr),
                                   stdexec::set_stopped_t()>;

 private:
  using State =
    std::conditional_t<has_inline_op, std::variant<std::monostate, SourceRef, Desc>, SourceRef>;

 public:
  explicit BasicSender(SourceRef source) noexcept : _state{std::move(source)} {}
  template <class D = Desc>
  requires(has_inline_op&& std::same_as<D, Desc>) explicit BasicSender(D desc) noexcept
    : _state{std::move(desc)}
  {
  }

  BasicSender(BasicSender&&) noexcept            = default;
  BasicSender& operator=(BasicSender&&) noexcept = default;
  BasicSender(BasicSender const&)                = delete;
  BasicSender& operator=(BasicSender const&)     = delete;

  template <class Receiver>
  class Operation : Waiter<T> {
   public:
    Operation(Receiver receiver,
              State state) noexcept(std::is_nothrow_move_constructible_v<Receiver>)
      : _receiver{std::move(receiver)}
    {
      if constexpr (has_inline_op) {
        if (auto* src = std::get_if<SourceRef>(&state)) {
          _source = std::move(*src);
        } else if (auto* desc = std::get_if<Desc>(&state); desc != nullptr && *desc) {
          auto* const fn         = desc->emplace.value;
          _inline.op             = fn(std::move(*desc), _inline.bytes, sizeof(_inline.bytes));
          _inline.emplace_failed = (_inline.op == nullptr);
        }
      } else {
        _source = std::move(state);
      }
    }

    ~Operation() noexcept
    {
      // Always disarm the stop callback before destroying the inline op (also handles operations
      // that were connected and destroyed without calling `start()`).
      if constexpr (has_stop_callback) { _stop_callback.reset(); }
      if constexpr (has_inline_op) {
        if (_inline.op != nullptr) { _inline.op->destroy(); }
      }
    }

    Operation(Operation const&)            = delete;
    Operation& operator=(Operation const&) = delete;
    Operation(Operation&&)                 = delete;
    Operation& operator=(Operation&&)      = delete;

    void start() & noexcept
    {
      auto* const op = active_op();
      if (op == nullptr) {
        if constexpr (has_inline_op) {
          if (_inline.emplace_failed) {
            std::exception_ptr error;
            try {
              error = std::make_exception_ptr(std::bad_alloc{});
            } catch (...) {
              error = std::current_exception();
            }
            stdexec::set_error(std::move(_receiver), std::move(error));
            return;
          }
        }
        std::exception_ptr error;
        try {
          error =
            std::make_exception_ptr(std::logic_error("kvikio: cannot start a moved-from sender"));
        } catch (...) {
          error = std::current_exception();
        }
        stdexec::set_error(std::move(_receiver), std::move(error));
        return;
      }
      this->notify = &Operation::on_notify;
      if constexpr (has_stop_callback) {
        auto token = stdexec::get_stop_token(stdexec::get_env(_receiver));
        _stop_callback.emplace(std::move(token), StopRequest{op});
      }
      (op->*Start)(*this);
    }

   private:
    struct StopRequest {
      AsyncOp* op;
      void operator()() const noexcept { op->request_stop(); }
    };

    struct NoStopCallback {};
    struct EmptyInline {};
    struct InlineBuffer {
      alignas(std::max_align_t) std::byte bytes[InlineBytes];
      InlineOp* op{nullptr};
      bool emplace_failed{false};
    };

    using InlineStorage = std::conditional_t<has_inline_op, InlineBuffer, EmptyInline>;
    using StopToken     = stdexec::stop_token_of_t<stdexec::env_of_t<Receiver>>;
    static constexpr bool has_stop_callback = !stdexec::unstoppable_token<StopToken>;
    using StopCallbackStorage =
      std::conditional_t<has_stop_callback,
                         std::optional<stdexec::stop_callback_for_t<StopToken, StopRequest>>,
                         NoStopCallback>;

    [[nodiscard]] AsyncOp* active_op() const noexcept
    {
      if constexpr (has_inline_op) {
        if (_inline.op != nullptr) { return static_cast<AsyncOp*>(_inline.op); }
      }
      return static_cast<AsyncOp*>(_source.get());
    }

    static void on_notify(WaiterBase* base) noexcept
    {
      auto& self = static_cast<Operation&>(static_cast<Waiter<T>&>(*base));
      // Wait for any concurrent `StopRequest` before delivering completion (which may destroy
      // `Operation` and its inline op).
      if constexpr (has_stop_callback) { self._stop_callback.reset(); }
      switch (self.result) {
        case Outcome::VALUE:
          if constexpr (std::is_void_v<T>) {
            stdexec::set_value(std::move(self._receiver));
          } else {
            stdexec::set_value(std::move(self._receiver), std::move(*self.value));
          }
          break;
        case Outcome::ERROR:
          stdexec::set_error(std::move(self._receiver), std::move(self.error));
          break;
        default: stdexec::set_stopped(std::move(self._receiver)); break;
      }
    }

    [[no_unique_address]] InlineStorage _inline {};
    SourceRef _source;
    Receiver _receiver;
    [[no_unique_address]] StopCallbackStorage _stop_callback{};
  };

  template <stdexec::receiver_of<completion_signatures> Receiver>
  Operation<Receiver> connect(Receiver receiver) && noexcept(
    std::is_nothrow_move_constructible_v<Receiver>)
  {
    return Operation<Receiver>{std::move(receiver), std::exchange(_state, State{})};
  }

 private:
  State _state{};
};

}  // namespace kvikio::experimental::detail
