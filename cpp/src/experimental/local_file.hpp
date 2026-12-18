/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <unistd.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "experimental/object.hpp"

namespace kvikio::experimental::detail {

/// RAII wrapper for a POSIX file descriptor.
class FileDescriptor {
 public:
  FileDescriptor() noexcept = default;
  explicit FileDescriptor(int fd) noexcept : _fd{fd} {}
  ~FileDescriptor() noexcept
  {
    if (_fd >= 0) { ::close(_fd); }
  }
  FileDescriptor(FileDescriptor const&)            = delete;
  FileDescriptor& operator=(FileDescriptor const&) = delete;
  FileDescriptor(FileDescriptor&& other) noexcept : _fd{std::exchange(other._fd, -1)} {}
  FileDescriptor& operator=(FileDescriptor&& other) noexcept
  {
    if (this != &other) {
      if (_fd >= 0) { ::close(_fd); }
      _fd = std::exchange(other._fd, -1);
    }
    return *this;
  }
  [[nodiscard]] int get() const noexcept { return _fd; }
  explicit operator bool() const noexcept { return _fd >= 0; }

 private:
  int _fd{-1};
};

/// Direct I/O alignment for an opened file (offsets/sizes: `offset_align`; buffers: `mem_align`).
struct DirectIoAlignment {
  std::uint32_t mem_align{4096};
  std::uint32_t offset_align{4096};
  bool supported{true};
};

inline constexpr DirectIoAlignment default_direct_io_alignment{};

/// Query direct I/O alignment via `statx(STATX_DIOALIGN)`. Falls back to 4 KiB if unreported, or
/// `supported = false` when the kernel reports 0.
[[nodiscard]] DirectIoAlignment query_direct_io_alignment(int fd) noexcept;

/// Read-only local file holding a buffered fd and an optional matching `O_DIRECT` fd.
class LocalFile final : public ObjectImpl {
 public:
  /// Open @p path for reading; verifies a regular file and matching dev/inode if `O_DIRECT` is
  /// opened. Throws `std::system_error` (`EINVAL` if non-regular, `EXDEV` on repeated rename race).
  [[nodiscard]] static std::shared_ptr<LocalFile const> open_read(std::string_view path,
                                                                  bool use_direct_io);

  /// Test-only overload allowing callers to override `DirectIoAlignment`, inject @p reopen_hook
  /// right before reopening the `O_DIRECT` descriptor to deterministically exercise rename races,
  /// or set @p bypass_procfs to force the pathname fallback even when `/proc` is mounted.
  [[nodiscard]] static std::shared_ptr<LocalFile const> open_read_for_testing(
    std::string_view path,
    bool use_direct_io,
    std::optional<DirectIoAlignment> alignment_override = std::nullopt,
    void (*reopen_hook)(void*)                          = nullptr,
    void* reopen_hook_arg                               = nullptr,
    bool bypass_procfs                                  = false);

  LocalFile(std::string path,
            FileDescriptor buffered_fd,
            FileDescriptor direct_io_fd,
            std::size_t size,
            std::string identity,
            DirectIoAlignment alignment) noexcept;

  [[nodiscard]] std::size_t size() const noexcept override
  {
    return _size.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool writable() const noexcept override { return false; }
  [[nodiscard]] std::string_view identity() const noexcept override { return _identity; }

  [[nodiscard]] int buffered_fd() const noexcept { return _buffered_fd.get(); }
  [[nodiscard]] int direct_io_fd() const noexcept { return _direct_io_fd.get(); }
  [[nodiscard]] DirectIoAlignment const& alignment() const noexcept { return _alignment; }

 private:
  FileDescriptor _buffered_fd;
  FileDescriptor _direct_io_fd;
  std::string _identity;
  DirectIoAlignment _alignment;
  std::atomic<std::size_t> _size{0};
};

}  // namespace kvikio::experimental::detail
