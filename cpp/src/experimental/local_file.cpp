/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>

#include <kvikio/logger.hpp>

#include "experimental/local_file.hpp"

namespace kvikio::experimental::detail {

namespace {

// Linux UAPI `struct statx` (defined inline because older sysroot headers lack Linux 6.1's
// STATX_DIOALIGN and stx_dio_* fields); invoked via syscall(2).
struct KernelStatxTimestamp {
  std::int64_t tv_sec;
  std::uint32_t tv_nsec;
  std::int32_t reserved;
};

struct KernelStatx {
  std::uint32_t stx_mask;
  std::uint32_t stx_blksize;
  std::uint64_t stx_attributes;
  std::uint32_t stx_nlink;
  std::uint32_t stx_uid;
  std::uint32_t stx_gid;
  std::uint16_t stx_mode;
  std::uint16_t spare0;
  std::uint64_t stx_ino;
  std::uint64_t stx_size;
  std::uint64_t stx_blocks;
  std::uint64_t stx_attributes_mask;
  KernelStatxTimestamp stx_atime;
  KernelStatxTimestamp stx_btime;
  KernelStatxTimestamp stx_ctime;
  KernelStatxTimestamp stx_mtime;
  std::uint32_t stx_rdev_major;
  std::uint32_t stx_rdev_minor;
  std::uint32_t stx_dev_major;
  std::uint32_t stx_dev_minor;
  std::uint64_t stx_mnt_id;
  std::uint32_t stx_dio_mem_align;
  std::uint32_t stx_dio_offset_align;
  std::uint64_t spare3[12];
};

static_assert(sizeof(KernelStatx) == 0x100);
static_assert(offsetof(KernelStatx, stx_dio_mem_align) == 0x98);
static_assert(offsetof(KernelStatx, stx_dio_offset_align) == 0x9c);

constexpr std::uint32_t statx_type        = 0x00000001U;  // STATX_TYPE
constexpr std::uint32_t statx_ctime       = 0x00000080U;  // STATX_CTIME
constexpr std::uint32_t statx_ino         = 0x00000100U;  // STATX_INO
constexpr std::uint32_t statx_size        = 0x00000200U;  // STATX_SIZE
constexpr std::uint32_t statx_basic_stats = 0x000007ffU;  // STATX_BASIC_STATS
constexpr std::uint32_t statx_required    = statx_type | statx_ctime | statx_ino | statx_size;
constexpr std::uint32_t statx_dioalign    = 0x00002000U;  // STATX_DIOALIGN
static_assert(statx_required == 0x00000381U);
constexpr int max_open_attempts = 2;

[[nodiscard]] int hex_value(char ch) noexcept
{
  if (ch >= '0' && ch <= '9') return ch - '0';
  if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
  if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
  return -1;
}

[[nodiscard]] std::optional<std::string> decode_file_uri_path(std::string_view input)
{
  // RFC 3986 path: '/' and pchar. Validate literal characters, not the decoded filename.
  constexpr std::string_view punctuation{"-._~!$&'()*+,;=:@/"};
  std::string out;
  out.reserve(input.size());
  for (std::size_t i = 0; i < input.size(); ++i) {
    char const ch = input[i];
    if (ch != '%') {
      bool const alnum =
        (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9');
      if (!alnum && punctuation.find(ch) == std::string_view::npos) return std::nullopt;
      out.push_back(ch);
      continue;
    }
    if (i + 2 >= input.size()) return std::nullopt;
    int const hi = hex_value(input[i + 1]);
    int const lo = hex_value(input[i + 2]);
    if (hi < 0 || lo < 0) return std::nullopt;
    out.push_back(static_cast<char>((hi << 4) | lo));
    i += 2;
  }
  return out;
}

[[nodiscard]] constexpr char ascii_lower(char ch) noexcept
{
  return (ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a') : ch;
}

[[nodiscard]] bool starts_with_ignore_case(std::string_view text, std::string_view prefix) noexcept
{
  if (text.size() < prefix.size()) return false;
  for (std::size_t i = 0; i < prefix.size(); ++i) {
    if (ascii_lower(text[i]) != ascii_lower(prefix[i])) { return false; }
  }
  return true;
}

[[nodiscard]] bool equals_ignore_case(std::string_view lhs, std::string_view rhs) noexcept
{
  return lhs.size() == rhs.size() && starts_with_ignore_case(lhs, rhs);
}

[[noreturn]] void throw_errno(int error, std::string const& what)
{
  throw std::system_error(error, std::generic_category(), what);
}

[[nodiscard]] std::string strip_file_scheme(std::string_view path)
{
  // Handles `file:/abs`, `file:///abs`, and `file://localhost/abs` (case-insensitive scheme);
  // rejects any other `file:` URI (empty, relative, or non-localhost authority) with EINVAL and
  // returns non-URI paths unchanged.
  constexpr std::string_view file_scheme = "file:";
  constexpr std::string_view localhost   = "localhost";
  if (!starts_with_ignore_case(path, file_scheme)) { return std::string{path}; }
  auto const rest = path.substr(file_scheme.size());

  std::string_view local;
  if (rest.starts_with("//")) {
    auto const after = rest.substr(2);
    auto const slash = after.find('/');
    if (slash == std::string_view::npos) {
      throw_errno(EINVAL, "kvikio: invalid file URI '" + std::string{path} + "'");
    }
    auto const authority = after.substr(0, slash);
    if (!authority.empty() && !equals_ignore_case(authority, localhost)) {
      throw_errno(EINVAL, "kvikio: unsupported file URI authority in '" + std::string{path} + "'");
    }
    local = after.substr(slash);
  } else if (rest.starts_with('/')) {
    local = rest;
  } else {
    throw_errno(EINVAL,
                "kvikio: file URI must have an absolute path in '" + std::string{path} + "'");
  }
  auto decoded = decode_file_uri_path(local);
  if (!decoded.has_value()) {
    throw_errno(EINVAL, "kvikio: invalid path in file URI '" + std::string{path} + "'");
  }
  return std::move(*decoded);
}

// Reopen @p fd via /proc/self/fd to avoid racing a concurrent rename; falls back to @p path if
// procfs is unavailable. Caller still verifies matching dev/inode.
[[nodiscard]] int reopen_local_descriptor(int fd,
                                          char const* path,
                                          int flags,
                                          void (*reopen_hook)(void*),
                                          void* reopen_hook_arg,
                                          bool bypass_procfs) noexcept
{
  if (reopen_hook != nullptr) { reopen_hook(reopen_hook_arg); }
  if (!bypass_procfs) {
    constexpr std::string_view prefix = "/proc/self/fd/";
    std::array<char, prefix.size() + 16> proc_path{};
    char* const out      = std::copy(prefix.begin(), prefix.end(), proc_path.data());
    auto const [end, ec] = std::to_chars(out, proc_path.data() + proc_path.size() - 1, fd);
    if (ec == std::errc{}) {
      *end             = '\0';
      int const direct = ::open(proc_path.data(), flags);
      if (direct >= 0 || errno != ENOENT) return direct;
    }
  }
  return ::open(path, flags);
}

// Clear O_NONBLOCK after S_ISREG/inode verification so io_uring does not treat regular-file reads
// as REQ_F_NOWAIT and fail with -EAGAIN on block queues or filesystems without NOWAIT support.
void clear_nonblock(int fd, std::string const& path)
{
  int const flags = ::fcntl(fd, F_GETFL);
  if (flags < 0) {
    int const error = errno;
    throw_errno(error, "kvikio: cannot get status flags for '" + path + "'");
  }
  if ((flags & O_NONBLOCK) != 0 && ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK) < 0) {
    int const error = errno;
    throw_errno(error, "kvikio: cannot clear O_NONBLOCK for '" + path + "'");
  }
}

struct OpenedFileStat {
  std::uint64_t dev{0};
  std::uint64_t ino{0};
  std::size_t size{0};
  std::uint64_t ctime_ns{0};
  DirectIoAlignment alignment{default_direct_io_alignment};
};

[[nodiscard]] DirectIoAlignment alignment_from_statx(KernelStatx const& buffer) noexcept
{
  if ((buffer.stx_mask & statx_dioalign) == 0) { return default_direct_io_alignment; }
  if (buffer.stx_dio_mem_align == 0 || buffer.stx_dio_offset_align == 0) {
    return DirectIoAlignment{0, 0, false};
  }
  return DirectIoAlignment{buffer.stx_dio_mem_align, buffer.stx_dio_offset_align, true};
}

[[nodiscard]] std::string make_local_identity(OpenedFileStat const& stat)
{
  std::array<std::uint64_t, 4> const fields = {
    stat.dev, stat.ino, static_cast<std::uint64_t>(stat.size), stat.ctime_ns};
  std::string result(1 + sizeof(fields), '\0');
  result[0] = 'L';
  std::memcpy(result.data() + 1, fields.data(), sizeof(fields));
  return result;
}

/// Gather regular-file metadata and direct I/O alignment in a single `statx` syscall, falling back
/// to `fstat` only when `statx` is unavailable or omits required fields.
[[nodiscard]] OpenedFileStat stat_opened_regular_file(int fd, std::string const& path)
{
  KernelStatx stx{};
  auto const rc = ::syscall(SYS_statx,
                            fd,
                            "",
                            AT_EMPTY_PATH | AT_STATX_SYNC_AS_STAT,
                            statx_basic_stats | statx_dioalign,
                            &stx);
  if (rc == 0 && (stx.stx_mask & statx_required) == statx_required) {
    if (!S_ISREG(stx.stx_mode)) {
      throw_errno(EINVAL, "kvikio: '" + path + "' is not a regular file");
    }
    OpenedFileStat out;
    out.dev      = static_cast<std::uint64_t>(::makedev(stx.stx_dev_major, stx.stx_dev_minor));
    out.ino      = stx.stx_ino;
    out.size     = static_cast<std::size_t>(stx.stx_size);
    out.ctime_ns = static_cast<std::uint64_t>(stx.stx_ctime.tv_sec) * 1'000'000'000ULL +
                   static_cast<std::uint64_t>(stx.stx_ctime.tv_nsec);
    out.alignment = alignment_from_statx(stx);
    return out;
  }

  struct stat info{};
  if (::fstat(fd, &info) != 0) {
    int const error = errno;
    throw_errno(error, "kvikio: cannot stat '" + path + "'");
  }
  if (!S_ISREG(info.st_mode)) {
    throw_errno(EINVAL, "kvikio: '" + path + "' is not a regular file");
  }
  if (info.st_size < 0) { throw_errno(EOVERFLOW, "kvikio: negative file size for '" + path + "'"); }
  OpenedFileStat out;
  out.dev      = static_cast<std::uint64_t>(info.st_dev);
  out.ino      = static_cast<std::uint64_t>(info.st_ino);
  out.size     = static_cast<std::size_t>(info.st_size);
  out.ctime_ns = static_cast<std::uint64_t>(info.st_ctim.tv_sec) * 1'000'000'000ULL +
                 static_cast<std::uint64_t>(info.st_ctim.tv_nsec);
  return out;
}

}  // namespace

DirectIoAlignment query_direct_io_alignment(int fd) noexcept
{
  KernelStatx buffer{};
  auto const rc =
    ::syscall(SYS_statx, fd, "", AT_EMPTY_PATH | AT_STATX_SYNC_AS_STAT, statx_dioalign, &buffer);
  if (rc != 0) { return default_direct_io_alignment; }
  return alignment_from_statx(buffer);
}

LocalFile::LocalFile(std::string path,
                     FileDescriptor buffered_fd,
                     FileDescriptor direct_io_fd,
                     std::size_t size,
                     std::string identity,
                     DirectIoAlignment alignment) noexcept
  : ObjectImpl{Kind::LOCAL_FILE, std::move(path)},
    _buffered_fd{std::move(buffered_fd)},
    _direct_io_fd{std::move(direct_io_fd)},
    _identity{std::move(identity)},
    _alignment{alignment},
    _size{size}
{
}

std::shared_ptr<LocalFile const> LocalFile::open_read(std::string_view path, bool use_direct_io)
{
  return open_read_for_testing(path, use_direct_io);
}

std::shared_ptr<LocalFile const> LocalFile::open_read_for_testing(
  std::string_view path,
  bool use_direct_io,
  std::optional<DirectIoAlignment> alignment_override,
  void (*reopen_hook)(void*),
  void* reopen_hook_arg,
  bool bypass_procfs)
{
  auto local = strip_file_scheme(path);
  if (local.find('\0') != std::string::npos) {
    throw_errno(EINVAL, "kvikio: file path contains an embedded NUL byte");
  }
  for (int attempt = 0; attempt < max_open_attempts; ++attempt) {
    // Open with O_NONBLOCK so a FIFO without a writer does not block before the S_ISREG check;
    // cleared below via fcntl once each descriptor is verified.
    FileDescriptor buffered{::open(local.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
    if (!buffered) {
      int const error = errno;
      throw_errno(error, "kvikio: cannot open '" + local + "' for reading");
    }

    auto const file_stat = stat_opened_regular_file(buffered.get(), local);
    auto identity        = make_local_identity(file_stat);
    auto const alignment = alignment_override ? *alignment_override : file_stat.alignment;

    FileDescriptor direct;
    if (use_direct_io && alignment.supported) {
      direct = FileDescriptor{reopen_local_descriptor(buffered.get(),
                                                      local.c_str(),
                                                      O_RDONLY | O_DIRECT | O_CLOEXEC | O_NONBLOCK,
                                                      reopen_hook,
                                                      reopen_hook_arg,
                                                      bypass_procfs)};
      if (!direct) {
        [[maybe_unused]] int const error = errno;
        try {
          KVIKIO_LOG_WARN("kvikio: O_DIRECT unavailable for '%s': %s; using buffered I/O",
                          local.c_str(),
                          std::generic_category().message(error).c_str());
        } catch (...) {
        }
      } else {
        struct stat direct_info{};
        if (::fstat(direct.get(), &direct_info) != 0) {
          int const error = errno;
          throw_errno(error, "kvikio: cannot stat the O_DIRECT descriptor of '" + local + "'");
        }
        if (static_cast<std::uint64_t>(direct_info.st_dev) != file_stat.dev ||
            static_cast<std::uint64_t>(direct_info.st_ino) != file_stat.ino) {
          continue;  // path replaced between opens; retry
        }
      }
    }
    clear_nonblock(buffered.get(), local);
    if (direct) { clear_nonblock(direct.get(), local); }
    return std::make_shared<LocalFile const>(std::move(local),
                                             std::move(buffered),
                                             std::move(direct),
                                             file_stat.size,
                                             std::move(identity),
                                             alignment);
  }
  throw_errno(EXDEV,
              "kvikio: the buffered and the O_DIRECT descriptor of '" + local +
                "' kept naming different files");
}

}  // namespace kvikio::experimental::detail
