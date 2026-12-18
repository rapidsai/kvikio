/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>

#include <kvikio/experimental/detail/async.hpp>
#include <kvikio/experimental/io_types.hpp>

namespace kvikio::experimental::detail {

template <class Waiter, class Fill>
void notify_all(WaiterBase* list, Fill&& fill) noexcept
{
  while (list != nullptr) {
    auto* const next = list->next;  // notify may destroy the waiter
    fill(static_cast<Waiter&>(*list));
    list->notify(list);
    list = next;
  }
}

template <class Waiter>
void push_waiter(WaiterBase*& list, Waiter& waiter) noexcept
{
  waiter.next = list;
  list        = &waiter;
}

inline void complete_with_logic_error(WaiterBase& waiter, char const* what) noexcept
{
  try {
    waiter.error = std::make_exception_ptr(std::logic_error(what));
  } catch (...) {
    waiter.error = std::current_exception();
  }
  waiter.result = Outcome::ERROR;
  waiter.notify(&waiter);
}

[[noreturn]] inline void throw_invalid(std::string const& what)
{
  throw std::invalid_argument("kvikio: " + what);
}

inline void check_range(ByteRange range, std::size_t size, char const* what)
{
  if (range.size > std::numeric_limits<std::size_t>::max() - range.offset) {
    throw_invalid(std::string{what} + " range overflows");
  }
  if (range.offset + range.size > size) {
    throw_invalid(std::string{what} + " range [" + std::to_string(range.offset) + ", +" +
                  std::to_string(range.size) + ") is past the object's known length of " +
                  std::to_string(size) + " bytes; trim it to size() first");
  }
}

}  // namespace kvikio::experimental::detail
