/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace kvikio::experimental::detail {

/// Passive handle to an object opened by a context.
class ObjectImpl {
 public:
  /// The transport family that opened the object; another transport rejects it.
  enum class Kind : std::uint8_t { LOCAL_FILE, REMOTE_OBJECT };

  virtual ~ObjectImpl() = default;

  ObjectImpl(ObjectImpl const&)            = delete;
  ObjectImpl& operator=(ObjectImpl const&) = delete;

  [[nodiscard]] Kind kind() const noexcept { return _kind; }
  [[nodiscard]] std::string_view path() const noexcept { return _path; }
  [[nodiscard]] virtual std::size_t size() const noexcept          = 0;
  [[nodiscard]] virtual bool writable() const noexcept             = 0;
  [[nodiscard]] virtual std::string_view identity() const noexcept = 0;
  [[nodiscard]] virtual std::string_view etag() const noexcept { return {}; }
  [[nodiscard]] virtual std::size_t retained_bytes() const noexcept { return 0; }
  [[nodiscard]] virtual bool host_read_is_local(std::size_t /*offset*/,
                                                std::size_t /*size*/) const noexcept
  {
    return false;
  }

 protected:
  ObjectImpl(Kind kind, std::string path) : _kind{kind}, _path{std::move(path)} {}

 private:
  Kind _kind;
  std::string _path;
};

}  // namespace kvikio::experimental::detail
