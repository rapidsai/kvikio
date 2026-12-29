/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// White-box unit tests for the thread-free io_uring building blocks:
// LocalFile, IoUringRing, IoUringPlanner, and IoUringOp.

#include <fcntl.h>
#include <liburing.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <kvikio/detail/utils.hpp>
#include <kvikio/experimental/io_context.hpp>

#include "experimental/io_uring/io_uring_planner.hpp"
#include "experimental/io_uring/io_uring_ring.hpp"
#include "experimental/local_file.hpp"
#include "experimental/read_request.hpp"
#include "experimental/request.hpp"
#include "utils/io_test_utils.hpp"

namespace {

namespace kx = kvikio::experimental;
namespace kd = kvikio::experimental::detail;

using kvikio::test::AlignedBuffer;
using kvikio::test::PatternFile;

constexpr std::size_t block = 4096;

class RecordingCore final : public kd::RequestCore {
 public:
  RecordingCore(std::size_t bytes, std::size_t tasks) { reset_core(bytes, tasks); }

  bool settled{false};
  bool stopped{false};
  std::exception_ptr error;

 private:
  void resolved(std::exception_ptr err, bool was_stopped) noexcept override
  {
    error   = std::move(err);
    stopped = was_stopped;
    settled = true;
  }
};

class RecordingObserver final : public kd::SliceObserver {
 public:
  explicit RecordingObserver(kd::RequestCore const& core) : _core{core} {}
  void on_slice_progress(std::size_t,
                         kx::ReadSlice const&,
                         kx::ByteRange done,
                         kd::ChunkRange chunks,
                         bool success) noexcept override
  {
    std::vector<std::size_t> indices;
    indices.reserve(chunks.count);
    for (std::size_t i = 0; i < chunks.count; ++i) {
      indices.push_back(chunks.begin + i);
    }
    calls.push_back({done, std::move(indices), success, _core.tasks_remaining()});
  }
  struct Call {
    kx::ByteRange done;
    std::vector<std::size_t> chunks;
    bool success;
    std::size_t credits;
  };
  std::vector<Call> calls;

 private:
  kd::RequestCore const& _core;
};

void expect_regular_read_flags(kd::LocalFile const& file)
{
  int const buffered_flags = ::fcntl(file.buffered_fd(), F_GETFL);
  EXPECT_GE(buffered_flags, 0);
  if (buffered_flags >= 0) {
    EXPECT_EQ(buffered_flags & O_NONBLOCK, 0);
    EXPECT_EQ(buffered_flags & O_ACCMODE, O_RDONLY);
  }
  if (file.direct_io_fd() >= 0) {
    int const direct_flags = ::fcntl(file.direct_io_fd(), F_GETFL);
    EXPECT_GE(direct_flags, 0);
    if (direct_flags >= 0) {
      EXPECT_EQ(direct_flags & O_NONBLOCK, 0);
      EXPECT_NE(direct_flags & O_DIRECT, 0);
      EXPECT_EQ(direct_flags & O_ACCMODE, O_RDONLY);
    }
  }
}

[[nodiscard]] bool write_block(std::filesystem::path const& path, char fill) noexcept
{
  try {
    std::array<char, block> data{};
    data.fill(fill);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    out.close();
    return static_cast<bool>(out);
  } catch (...) {
    return false;
  }
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// LocalFile

TEST(LocalFileTest, query_direct_io_alignment_falls_back_on_error_and_reports_valid_file)
{
  auto const fallback = kd::query_direct_io_alignment(-1);
  EXPECT_TRUE(fallback.supported);
  EXPECT_EQ(fallback.mem_align, 4096);
  EXPECT_EQ(fallback.offset_align, 4096);

  PatternFile const file{block};
  auto const object    = kd::LocalFile::open_read(file.path(), true);
  auto const alignment = kd::query_direct_io_alignment(object->buffered_fd());
  if (alignment.supported) {
    EXPECT_GT(alignment.mem_align, 0U);
    EXPECT_GT(alignment.offset_align, 0U);
  }
}

TEST(LocalFileTest, open_read_parses_paths_and_file_uris_and_anchors_identity)
{
  PatternFile const file{2 * block};
  auto const path      = std::filesystem::absolute(file.path()).string();
  auto const file_uri  = kvikio::test::encode_file_uri_path(path);
  auto const bare      = kd::LocalFile::open_read(file.path(), true);
  auto const uri       = kd::LocalFile::open_read("file://" + file_uri, false);
  auto const localhost = kd::LocalFile::open_read("file://localhost" + file_uri, false);

  EXPECT_EQ(bare->size(), 2 * block);
  EXPECT_FALSE(bare->writable());
  EXPECT_GE(bare->buffered_fd(), 0);
  EXPECT_EQ(uri->direct_io_fd(), -1);
  EXPECT_EQ(uri->path(), path);
  EXPECT_EQ(bare->identity(), uri->identity());
  EXPECT_EQ(bare->identity(), localhost->identity());
  expect_regular_read_flags(*bare);
  expect_regular_read_flags(*uri);

  // Reject malformed file URIs, remote authority, directories, FIFOs, and missing paths.
  auto const dir = std::filesystem::path(file.path()).parent_path();
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read("file://example.com" + file_uri, false); },
    std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read("file://" + file_uri + "?q=1", false); },
    std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read("file://" + file_uri + "#frag", false); },
    std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [] { (void)kd::LocalFile::open_read("file:relative/path", false); },
    std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read(dir.string(), false); }, std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read(file.path() + ".missing", false); },
    std::errc::no_such_file_or_directory));

  auto const fifo = dir / "pipe.fifo";
  ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read(fifo.string(), false); }, std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)kd::LocalFile::open_read(fifo.string(), true); }, std::errc::invalid_argument));

  // Verify O_DIRECT reopen via /proc/self/fd stays anchored to the original inode across rename.
  struct ReplaceState {
    std::filesystem::path target;
    std::filesystem::path replacement;
    int calls{0};
    int remaining_replacements{2};
    bool ok{true};
  };
  ReplaceState state{dir / "target", dir / "replacement"};
  ASSERT_TRUE(write_block(state.target, 'a'));

  auto const replace_hook = [](void* arg) {
    auto* st = static_cast<ReplaceState*>(arg);
    ++st->calls;
    if (st->remaining_replacements <= 0) { return; }
    --st->remaining_replacements;
    if (!write_block(st->replacement, 'b')) {
      st->ok = false;
      return;
    }
    std::error_code ec;
    std::filesystem::rename(st->replacement, st->target, ec);
    if (ec) { st->ok = false; }
  };
  auto const opened_direct = kd::LocalFile::open_read(state.target.string(), true);
  expect_regular_read_flags(*opened_direct);
  auto const alignment = kd::query_direct_io_alignment(opened_direct->buffered_fd());
  if (!alignment.supported) {
    EXPECT_EQ(opened_direct->direct_io_fd(), -1);
    return;
  }
  kd::FileDescriptor probe_direct{
    ::open(state.target.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC | O_NONBLOCK)};
  bool const direct_supported = static_cast<bool>(probe_direct);
  probe_direct                = kd::FileDescriptor{};
  if (direct_supported) {
    auto const proc_path = "/proc/self/fd/" + std::to_string(opened_direct->buffered_fd());
    kd::FileDescriptor proc_direct{
      ::open(proc_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC | O_NONBLOCK)};
    int const proc_errno = proc_direct ? 0 : errno;
    proc_direct          = kd::FileDescriptor{};

    if (proc_errno == 0) {
      ASSERT_GE(opened_direct->direct_io_fd(), 0);
      auto const anchored = kd::LocalFile::open_read_for_testing(
        state.target.string(), true, std::nullopt, replace_hook, &state);
      ASSERT_TRUE(state.ok);
      EXPECT_EQ(state.calls, 1);
      EXPECT_EQ(anchored->identity(), opened_direct->identity());
      ASSERT_GE(anchored->direct_io_fd(), 0);
      expect_regular_read_flags(*anchored);

      struct stat buffered_stat{};
      struct stat direct_stat{};
      struct stat path_stat{};
      ASSERT_EQ(::fstat(anchored->buffered_fd(), &buffered_stat), 0);
      ASSERT_EQ(::fstat(anchored->direct_io_fd(), &direct_stat), 0);
      ASSERT_EQ(::stat(state.target.c_str(), &path_stat), 0);
      EXPECT_EQ(static_cast<std::size_t>(buffered_stat.st_size), block);
      EXPECT_EQ(static_cast<std::size_t>(path_stat.st_size), block);
      EXPECT_EQ(buffered_stat.st_dev, direct_stat.st_dev);
      EXPECT_EQ(buffered_stat.st_ino, direct_stat.st_ino);
      EXPECT_TRUE(path_stat.st_dev != buffered_stat.st_dev ||
                  path_stat.st_ino != buffered_stat.st_ino);
    } else if (proc_errno == ENOENT) {
      ASSERT_GE(opened_direct->direct_io_fd(), 0);
      EXPECT_TRUE(kvikio::test::throws_system_error(
        [&] {
          (void)kd::LocalFile::open_read_for_testing(
            state.target.string(), true, std::nullopt, replace_hook, &state);
        },
        std::errc::cross_device_link));
      EXPECT_TRUE(state.ok);
      EXPECT_EQ(state.calls, 2);
    } else if (proc_errno == EACCES || proc_errno == EPERM) {
      EXPECT_EQ(opened_direct->direct_io_fd(), -1);
    } else {
      FAIL() << "unexpected error reopening via " << proc_path << ": " << proc_errno;
    }

    // Exercise the pathname-fallback dev/ino mismatch retry and EXDEV paths (using the natural
    // ENOENT fallback when /proc is absent, and bypass_procfs=true when /proc is mounted).
    bool const bypass_procfs = (proc_errno != ENOENT);
    // A stale size from the first attempt must differ from the replacement's size.
    std::filesystem::resize_file(state.target, 2 * block);
    struct stat pre_retry_stat{};
    ASSERT_EQ(::stat(state.target.c_str(), &pre_retry_stat), 0);
    ASSERT_EQ(pre_retry_stat.st_size, static_cast<off_t>(2 * block));
    state.calls                  = 0;
    state.remaining_replacements = 1;
    state.ok                     = true;
    auto const retried           = kd::LocalFile::open_read_for_testing(
      state.target.string(), true, std::nullopt, replace_hook, &state, bypass_procfs);
    ASSERT_TRUE(state.ok);
    EXPECT_EQ(state.calls, 2);
    ASSERT_GE(retried->direct_io_fd(), 0);
    EXPECT_EQ(retried->size(), block);
    expect_regular_read_flags(*retried);
    struct stat retried_buffered_stat{};
    struct stat retried_direct_stat{};
    struct stat post_retry_path_stat{};
    ASSERT_EQ(::fstat(retried->buffered_fd(), &retried_buffered_stat), 0);
    ASSERT_EQ(::fstat(retried->direct_io_fd(), &retried_direct_stat), 0);
    ASSERT_EQ(::stat(state.target.c_str(), &post_retry_path_stat), 0);
    EXPECT_EQ(retried_buffered_stat.st_dev, retried_direct_stat.st_dev);
    EXPECT_EQ(retried_buffered_stat.st_ino, retried_direct_stat.st_ino);
    EXPECT_TRUE(retried_buffered_stat.st_dev != pre_retry_stat.st_dev ||
                retried_buffered_stat.st_ino != pre_retry_stat.st_ino);
    EXPECT_EQ(retried_buffered_stat.st_dev, post_retry_path_stat.st_dev);
    EXPECT_EQ(retried_buffered_stat.st_ino, post_retry_path_stat.st_ino);
    EXPECT_NE(retried->identity(), opened_direct->identity());
    auto const post_retry_fresh = kd::LocalFile::open_read(state.target.string(), false);
    EXPECT_EQ(retried->identity(), post_retry_fresh->identity());

    if (bypass_procfs) {
      state.calls                  = 0;
      state.remaining_replacements = 2;
      state.ok                     = true;
      EXPECT_TRUE(kvikio::test::throws_system_error(
        [&] {
          (void)kd::LocalFile::open_read_for_testing(
            state.target.string(), true, std::nullopt, replace_hook, &state, true);
        },
        std::errc::cross_device_link));
      EXPECT_TRUE(state.ok);
      EXPECT_EQ(state.calls, 2);
    }
  }
}

// -------------------------------------------------------------------------------------------------
// IoUringRing

TEST(IoUringRingTest, init_error_hint_formats_actionable_messages)
{
  auto const eperm = kd::IoUringRing::init_error_hint(EPERM);
  EXPECT_EQ(eperm.find("Operation not permitted"), std::string::npos);
  EXPECT_NE(eperm.find("seccomp"), std::string::npos);
  EXPECT_NE(kd::IoUringRing::init_error_hint(ENOSYS).find("does not provide io_uring"),
            std::string::npos);
  EXPECT_NE(kd::IoUringRing::init_error_hint(ENOMEM).find("RLIMIT_MEMLOCK"), std::string::npos);
}

TEST(IoUringRingTest, setup_failure_seam_and_basic_ring_lifecycle)
{
  {
    kvikio::detail::ScopeExit reset([] { kd::set_ring_setup_failure_for_testing(0); });
    kd::set_ring_setup_failure_for_testing(ENOMEM);
    try {
      kd::IoUringRing ring{8};
      ADD_FAILURE() << "IoUringRing construction succeeded under injected ENOMEM";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::not_enough_memory);
      EXPECT_NE(std::string{e.what()}.find("RLIMIT_MEMLOCK"), std::string::npos);
    }
  }

  try {
    kd::IoUringRing ring{8};
    EXPECT_EQ(ring.cq_ready(), 0U);

    auto* sqe = ring.get_sqe();
    ASSERT_NE(sqe, nullptr);
    constexpr std::uint64_t first_tag = 0x1234ULL;
    io_uring_prep_nop(sqe);
    io_uring_sqe_set_data64(sqe, first_tag);

    std::size_t inflight = 0;
    std::stop_source stop_source;
    std::array<io_uring_cqe*, 4> cqes{};
    for (auto const tag : {first_tag, first_tag + 1}) {
      ASSERT_EQ(ring.submit(1, inflight, stop_source.get_token()), 0);
      ASSERT_EQ(inflight, 1U);
      if (tag == first_tag) {
        // Draining accepted work must leave the next SQE for the next explicit submit.
        sqe = ring.get_sqe();
        ASSERT_NE(sqe, nullptr);
        io_uring_prep_nop(sqe);
        io_uring_sqe_set_data64(sqe, first_tag + 1);
        ASSERT_EQ(ring.run_deferred_taskwork(), 0);
      }
      unsigned count = 0;
      do {
        ASSERT_EQ(ring.wait_without_submit(), 0);
      } while ((count = ring.peek(cqes)) == 0U);
      ASSERT_EQ(count, 1U);
      EXPECT_EQ(cqes[0]->res, 0);
      EXPECT_EQ(io_uring_cqe_get_data64(cqes[0]), tag);
      ring.seen(cqes[0]);
      --inflight;
      EXPECT_EQ(ring.cq_ready(), 0U);
    }

    EXPECT_EQ(ring.probe_enter(), 0);
    EXPECT_EQ(ring.run_deferred_taskwork(), 0);
    EXPECT_FALSE(ring.has_pending_taskwork());

    // Verify filesystem-independent deferred taskwork visibility and zero-submit flush via poll.
    kd::FileDescriptor efd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
    ASSERT_TRUE(efd);
    constexpr std::uint64_t poll_tag = 0x5555ULL;
    sqe                              = ring.get_sqe();
    ASSERT_NE(sqe, nullptr);
    io_uring_prep_poll_add(sqe, efd.get(), POLLIN);
    io_uring_sqe_set_data64(sqe, poll_tag);
    ASSERT_EQ(ring.submit(1, inflight, stop_source.get_token()), 0);
    ASSERT_EQ(inflight, 1U);
    std::uint64_t const wake_value = 1;
    ASSERT_EQ(::write(efd.get(), &wake_value, sizeof(wake_value)),
              static_cast<ssize_t>(sizeof(wake_value)));
    if (ring.defers_taskwork()) {
      EXPECT_EQ(ring.cq_ready(), 0U);
      EXPECT_TRUE(ring.has_pending_taskwork());
    }
    ASSERT_EQ(ring.run_deferred_taskwork(), 0);
    // peek() can issue GETEVENTS itself on an empty CQ and mask a missing flush.
    if (ring.defers_taskwork()) { ASSERT_EQ(ring.cq_ready(), 1U); }
    unsigned poll_count = ring.peek(cqes);
    while (poll_count == 0U) {
      ASSERT_EQ(ring.wait_without_submit(), 0);
      poll_count = ring.peek(cqes);
    }
    ASSERT_EQ(poll_count, 1U);
    EXPECT_GE(cqes[0]->res, 0);
    EXPECT_NE(cqes[0]->res & POLLIN, 0);
    EXPECT_EQ(io_uring_cqe_get_data64(cqes[0]), poll_tag);
    ring.seen(cqes[0]);
    --inflight;
    EXPECT_EQ(ring.cq_ready(), 0U);
    EXPECT_FALSE(ring.has_pending_taskwork());

    int const cancel_rc = ring.cancel_all_sync();
    EXPECT_NE(cancel_rc, -EPERM);
    EXPECT_NE(cancel_rc, -EACCES);
    EXPECT_NE(cancel_rc, -ENOSYS);
  } catch (std::system_error const& e) {
    if (e.code() == std::errc::operation_not_permitted ||
        e.code() == std::errc::permission_denied || e.code() == std::errc::function_not_supported) {
      GTEST_SKIP() << "io_uring_setup is not allowed here: " << e.what();
    }
    throw;
  }
}

// -------------------------------------------------------------------------------------------------
// IoUringPlanner

TEST(IoUringPlannerTest, direct_io_compatibility_resume_and_sqe_cap)
{
  AlignedBuffer first{2 * block};
  AlignedBuffer second{block};
  std::array<iovec, 2> buffers{iovec{first.data(), 2 * block}, iovec{second.data(), block}};
  kd::DirectIoAlignment const page{4096, 4096, true};
  EXPECT_TRUE(kd::is_direct_io_compatible({0, 3 * block}, buffers, page));
  EXPECT_FALSE(kd::is_direct_io_compatible({1, 3 * block}, buffers, page));
  EXPECT_FALSE(kd::is_direct_io_compatible({0, 3 * block - 1}, buffers, page));
  buffers[1].iov_base = second.data() + 1;
  EXPECT_FALSE(kd::is_direct_io_compatible({0, 3 * block}, buffers, page));
  std::array<iovec, 1> small{iovec{first.data() + 4, 1024}};
  EXPECT_TRUE(kd::is_direct_io_compatible({512, 1024}, small, kd::DirectIoAlignment{4, 512, true}));
  EXPECT_FALSE(kd::is_direct_io_compatible({512, 1024}, small, page));
  EXPECT_FALSE(
    kd::is_direct_io_compatible({0, block}, small, kd::DirectIoAlignment{0, 4096, true}));
  EXPECT_FALSE(
    kd::is_direct_io_compatible({0, block}, small, kd::DirectIoAlignment{4096, 0, true}));
  EXPECT_FALSE(kd::is_direct_io_compatible({0, block}, small, kd::DirectIoAlignment{0, 0, false}));
  EXPECT_TRUE(kd::direct_io_available(true, 3));
  EXPECT_FALSE(kd::direct_io_available(false, 3));
  EXPECT_FALSE(kd::direct_io_available(true, -1));
  EXPECT_TRUE(kd::is_direct_io_runtime_error(EINVAL) && kd::is_direct_io_runtime_error(EOPNOTSUPP));
  EXPECT_FALSE(kd::is_direct_io_runtime_error(EIO));

  std::array<std::uint8_t, 600> storage{};
  std::array<iovec, 3> source{
    iovec{storage.data(), 100}, iovec{storage.data() + 100, 200}, iovec{storage.data() + 300, 300}};
  std::vector<iovec> rem;
  kd::fill_remaining_iovecs(source, 150, rem);
  ASSERT_EQ(rem.size(), 2);
  EXPECT_EQ(rem[0].iov_base, storage.data() + 150);
  EXPECT_EQ(rem[0].iov_len, 150);
  EXPECT_EQ(rem[1].iov_base, storage.data() + 300);
  kd::fill_remaining_iovecs(source, 600, rem);
  EXPECT_TRUE(rem.empty());

  EXPECT_EQ(kd::read_sqe_length(block), block);
  EXPECT_EQ(kd::read_sqe_length(std::size_t{4} << 30), 1U << 30);
}

TEST(IoUringPlannerTest, plan_next_op_handles_direct_buffered_eof_padding_and_wide_scatter)
{
  std::size_t const tail_size = 777;
  std::size_t const file_size = 2 * block + tail_size;
  PatternFile const file{file_size};
  kd::DirectIoAlignment const page{4096, 4096, true};
  auto const obj = kd::LocalFile::open_read_for_testing(file.path(), true, page);

  // 1. Contiguous aligned buffer uses O_DIRECT when a direct fd is available; unaligned falls back.
  {
    AlignedBuffer aligned{2 * block};
    kx::ReadSlice slice{{0, 2 * block}, aligned.data()};
    RecordingCore core{2 * block, 1};
    kd::RequestNode node;
    node.init(core, *obj, nullptr, &slice, 0, 1, 2 * block, 1, kx::IoPriority::HIGH);

    kd::IoUringOp op;
    auto const step = kd::plan_next_op_into(node, op, true, 2 * block);
    EXPECT_EQ(step.bytes, 2 * block);
    EXPECT_TRUE(step.finished_slice);
    EXPECT_EQ(op.expected_bytes, 2 * block);
    EXPECT_EQ(op.io_range.size, 2 * block);
    EXPECT_EQ(op.use_direct_io, obj->direct_io_fd() >= 0);

    kx::ReadSlice unaligned{{1, block}, aligned.data() + 1};
    RecordingCore unaligned_core{block, 1};
    kd::RequestNode unaligned_node;
    unaligned_node.init(
      unaligned_core, *obj, nullptr, &unaligned, 0, 1, block, 1, kx::IoPriority::HIGH);
    auto const ustep = kd::plan_next_op_into(unaligned_node, op, true, block);
    EXPECT_EQ(ustep.bytes, block);
    EXPECT_FALSE(op.use_direct_io);
    EXPECT_EQ(op.fd, obj->buffered_fd());
  }

  // 2. Scatter chunks with capacity-padded EOF tail stay on O_DIRECT as one op; without trailing
  // capacity the planner breaks between the direct prefix and buffered EOF tail.
  if (obj->direct_io_fd() >= 0) {
    AlignedBuffer buf0{block};
    AlignedBuffer buf1{block};
    AlignedBuffer buf2{block};
    std::array<kx::HostChunk, 3> padded_chunks{
      kx::HostChunk{{0, block}, buf0.data(), 0, block},
      kx::HostChunk{{block, block}, buf1.data(), 1, block},
      kx::HostChunk{{2 * block, tail_size}, buf2.data(), 2, block},
    };
    kx::ReadSlice padded_slice{{0, file_size}, nullptr, padded_chunks};
    RecordingCore core{file_size, 1};
    kd::RequestNode node;
    node.init(core, *obj, nullptr, &padded_slice, 0, 1, file_size, 1, kx::IoPriority::HIGH);
    kd::IoUringOp op;
    auto const step = kd::plan_next_op_into(node, op, true, kd::min_dynamic_io_size);
    EXPECT_TRUE(step.finished_slice);
    EXPECT_TRUE(op.use_direct_io);
    EXPECT_EQ(op.expected_bytes, file_size);
    EXPECT_EQ(op.io_range.size, 3 * block);
    EXPECT_EQ(op.chunks.begin, 0U);
    EXPECT_EQ(op.chunks.count, 3U);

    // Without capacity on the EOF tail, prefix stays direct and tail splits into buffered op.
    padded_chunks[2].capacity = tail_size;
    kx::ReadSlice split_slice{{0, file_size}, nullptr, padded_chunks};
    RecordingCore split_core{file_size, 1};
    kd::RequestNode split_node;
    split_node.init(
      split_core, *obj, nullptr, &split_slice, 0, 1, file_size, 1, kx::IoPriority::HIGH);
    auto const step1 = kd::plan_next_op_into(split_node, op, true, kd::min_dynamic_io_size);
    EXPECT_FALSE(step1.finished_slice);
    EXPECT_TRUE(op.use_direct_io);
    EXPECT_EQ(op.expected_bytes, 2 * block);
    EXPECT_EQ(op.chunks.count, 2U);
    auto const step2 = kd::plan_next_op_into(split_node, op, true, kd::min_dynamic_io_size);
    EXPECT_TRUE(step2.finished_slice);
    EXPECT_FALSE(op.use_direct_io);
    EXPECT_EQ(op.expected_bytes, tail_size);
    EXPECT_EQ(op.chunks.begin, 2U);
    EXPECT_EQ(op.chunks.count, 1U);
  }

  // 3. Wide scatter exceeding inline_iovec_capacity (16) spills IovecVec cleanly.
  {
    std::size_t const chunk_count = kd::inline_iovec_capacity + 4;
    std::size_t const wide_bytes  = chunk_count * block;
    PatternFile const wide_file{wide_bytes};
    auto const wide_obj = kd::LocalFile::open_read(wide_file.path(), false);
    AlignedBuffer backing{wide_bytes};
    std::vector<kx::HostChunk> chunks;
    chunks.reserve(chunk_count);
    for (std::size_t i = 0; i < chunk_count; ++i) {
      chunks.push_back(kx::HostChunk{{i * block, block}, backing.data() + i * block, i, block});
    }
    kx::ReadSlice slice{{0, wide_bytes}, nullptr, chunks};
    RecordingCore core{wide_bytes, 1};
    kd::RequestNode node;
    node.init(core, *wide_obj, nullptr, &slice, 0, 1, wide_bytes, 1, kx::IoPriority::HIGH);
    kd::IoUringOp op;
    auto const step = kd::plan_next_op_into(node, op, false, kd::min_dynamic_io_size);
    EXPECT_TRUE(step.finished_slice);
    EXPECT_EQ(step.bytes, wide_bytes);
    EXPECT_EQ(op.iovecs.size(), chunk_count);
    EXPECT_EQ(op.chunks.count, chunk_count);
    EXPECT_GE(op.iovecs.capacity(), kd::wide_iovec_capacity);

    // Moving a spilled IovecVec resets the source to an empty, valid inline state.
    auto const* const spilled = op.iovecs.data();
    kd::IoUringOp moved_op{std::move(op)};
    ASSERT_TRUE(op.iovecs.empty());
    EXPECT_EQ(op.iovecs.span().size(), 0U);
    ASSERT_EQ(moved_op.iovecs.size(), chunk_count);
    ASSERT_EQ(moved_op.iovecs.data(), spilled);
    EXPECT_EQ(moved_op.iovecs.back().iov_base, chunks.back().data);
    op.iovecs.push_back(iovec{backing.data() + block, block / 2});
    EXPECT_EQ(op.iovecs.size(), 1U);
    moved_op = std::move(op);
    EXPECT_TRUE(op.iovecs.empty());
    ASSERT_EQ(moved_op.iovecs.size(), 1U);
    EXPECT_EQ(moved_op.iovecs.front().iov_base, backing.data() + block);
    EXPECT_EQ(moved_op.iovecs.front().iov_len, block / 2);

    // Explicit `reserve(64)` honors exact pre-reservation instead of jumping straight to IOV_MAX.
    kd::IovecVec pre_reserved;
    pre_reserved.reserve(64);
    EXPECT_EQ(pre_reserved.capacity(), 64U);
    for (std::size_t i = 0; i < 64; ++i) {
      pre_reserved.push_back(iovec{backing.data(), block});
    }
    EXPECT_EQ(pre_reserved.size(), 64U);
    EXPECT_EQ(pre_reserved.capacity(), 64U);
    // Overflowing beyond the pre-reserved 64 entries spills once to `wide_iovec_capacity`.
    pre_reserved.push_back(iovec{backing.data(), block});
    EXPECT_EQ(pre_reserved.size(), 65U);
    EXPECT_GE(pre_reserved.capacity(), kd::wide_iovec_capacity);
  }
}

// -------------------------------------------------------------------------------------------------
// IoUringOp

TEST(IoUringOpTest, the_observer_runs_once_and_before_the_credit_is_settled)
{
  AlignedBuffer buffer{block};
  RecordingCore core{block, 1};
  RecordingObserver observer{core};

  kd::IoUringOp op;
  kx::ReadSlice const slice{{0, block}, buffer.data()};
  constexpr std::size_t wide_begin =
    sizeof(std::size_t) > sizeof(std::uint32_t) ? (std::size_t{1} << 32) + 3 : 3;
  auto const wide_range = kd::make_chunk_range(wide_begin, wide_begin + 2);
  EXPECT_EQ(wide_range.begin, wide_begin);
  EXPECT_EQ(wide_range.count, 2U);
  op.coordinator      = &core;
  op.observer         = &observer;
  op.slice            = &slice;
  op.io_range         = kx::ByteRange{0, block};
  op.expected_bytes   = block;
  op.chunks           = wide_range;
  op.published_chunks = 1;
  op.finish_success();
  op.finish_success();
  op.finish_error(std::make_error_code(std::errc::io_error));

  ASSERT_EQ(observer.calls.size(), 1);
  EXPECT_TRUE(observer.calls[0].success);
  EXPECT_EQ(observer.calls[0].credits, 1);
  EXPECT_EQ(observer.calls[0].chunks, std::vector<std::size_t>{wide_begin + 1});
  EXPECT_TRUE(core.settled);
  EXPECT_FALSE(core.stopped);
  EXPECT_EQ(core.error, nullptr);
}

TEST(IoUringOpTest, physical_expansion_publishes_chunks_independently)
{
  AlignedBuffer buffer{3 * block};
  RecordingCore core{3 * block, 1};
  core.add_tasks(1);
  std::array<kx::HostChunk, 3> const chunks{{
    kx::HostChunk{kx::ByteRange{0, block}, buffer.data(), 101},
    kx::HostChunk{kx::ByteRange{block, block}, buffer.data() + block, 102},
    kx::HostChunk{kx::ByteRange{2 * block, block}, buffer.data() + 2 * block, 103},
  }};
  kx::ReadSlice const slice{{0, 3 * block}, nullptr, chunks};

  struct ReadyLog {
    std::array<kx::ReadyChunk, 4> entries{};
    std::size_t count{0};
  } ready_log;
  kd::BytesRequestDesc desc;
  desc.on_chunk_ready =
    kx::ReadyChunkCallback{[](std::span<kx::ReadyChunk const> ready, void* ctx) noexcept {
                             auto* log = static_cast<ReadyLog*>(ctx);
                             for (auto const& c : ready) {
                               if (log->count < log->entries.size()) {
                                 log->entries[log->count] = c;
                               }
                               ++log->count;
                             }
                           },
                           &ready_log};
  alignas(kd::ReadOp) std::array<std::byte, sizeof(kd::ReadOp)> op_storage{};
  auto* const read_op = static_cast<kd::ReadOp*>(
    kd::ReadOp::emplace_into(std::move(desc), op_storage.data(), op_storage.size()));
  kvikio::detail::ScopeExit destroy_read_op([&] { read_op->destroy(); });

  kd::IoUringOp first;
  kd::IoUringOp second;
  for (auto* op : {&first, &second}) {
    op->coordinator = &core;
    op->observer    = read_op;
    op->slice       = &slice;
  }
  first.chunks  = kd::make_chunk_range(0, 1);
  second.chunks = kd::make_chunk_range(1, 3);
  second.iovecs.push_back(iovec{chunks[1].data, block});
  second.iovecs.push_back(iovec{chunks[2].data, block});

  first.finish_success();
  EXPECT_EQ(core.tasks_remaining(), 1);
  ASSERT_EQ(ready_log.count, 1U);
  EXPECT_EQ(ready_log.entries[0].id, 101U);
  EXPECT_EQ(ready_log.entries[0].data, chunks[0].data);

  second.publish_filled_chunks(block);
  EXPECT_EQ(core.tasks_remaining(), 1);
  ASSERT_EQ(ready_log.count, 2U);
  EXPECT_EQ(ready_log.entries[1].id, 102U);
  EXPECT_EQ(ready_log.entries[1].data, chunks[1].data);

  second.finish_success();
  ASSERT_EQ(ready_log.count, 3U);
  EXPECT_EQ(ready_log.entries[2].id, 103U);
  EXPECT_EQ(ready_log.entries[2].data, chunks[2].data);
  EXPECT_TRUE(core.settled);
  EXPECT_FALSE(core.stopped);
  EXPECT_EQ(core.error, nullptr);
}

// -------------------------------------------------------------------------------------------------
// IoUringRing fixed buffers and timed CQE wait

TEST(IoUringRingTest, register_buffers_read_fixed_and_wait_cqe_timeout)
{
  try {
    PatternFile const file{2 * block};
    auto const obj = kd::LocalFile::open_read(file.path(), false);
    kd::IoUringRing ring{8};
    EXPECT_FALSE(ring.has_registered_buffers());
    EXPECT_FALSE(ring.register_buffers({}));
    EXPECT_FALSE(ring.has_registered_buffers());

    AlignedBuffer first{block};
    AlignedBuffer second{block};
    std::array<::iovec, 2> const iovs{
      ::iovec{first.data(), block},
      ::iovec{second.data(), block},
    };
    kd::FileDescriptor wake_fd{::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC)};
    ASSERT_TRUE(static_cast<bool>(wake_fd));
    constexpr std::uint64_t wake_tag = std::numeric_limits<std::uint64_t>::max();
    bool wake_armed                  = false;

    if (ring.register_buffers(iovs)) {
      EXPECT_TRUE(ring.has_registered_buffers());

      constexpr std::uint64_t tag = 0x5678ULL;
      auto* const sqe             = ring.get_sqe();
      ASSERT_NE(sqe, nullptr);
      io_uring_prep_read_fixed(
        sqe, obj->buffered_fd(), second.data(), static_cast<unsigned>(block), block, 1);
      io_uring_sqe_set_data64(sqe, tag);

      std::size_t inflight = 0;
      std::stop_source stop_source;
      ASSERT_EQ(ring.submit(1, inflight, stop_source.get_token()), 0);
      EXPECT_EQ(inflight, 1U);

      ASSERT_EQ(ring.wait_cqe_timeout(wake_fd.get(), wake_tag, wake_armed, std::chrono::seconds{2}),
                0);
      std::array<::io_uring_cqe*, 4> cqes{};
      auto const reaped = ring.peek(cqes);
      ASSERT_GE(reaped, 1U);
      bool saw_read = false;
      for (std::size_t i = 0; i < reaped; ++i) {
        auto* const cqe = cqes[i];
        if (io_uring_cqe_get_data64(cqe) == tag) {
          saw_read = true;
          EXPECT_EQ(cqe->res, static_cast<int>(block));
        }
        ring.seen(cqe);
      }
      EXPECT_TRUE(saw_read);

      EXPECT_TRUE(kvikio::test::holds_pattern(second.data(), block, block));

      ring.unregister_buffers();
      EXPECT_FALSE(ring.has_registered_buffers());
    }

    // Idle timed waits (positive, zero, and negative timeouts) return cleanly without hanging.
    for (auto const timeout : {std::chrono::nanoseconds{std::chrono::milliseconds{20}},
                               std::chrono::nanoseconds{0},
                               std::chrono::nanoseconds{std::chrono::milliseconds{-5}}}) {
      EXPECT_EQ(ring.wait_cqe_timeout(wake_fd.get(), wake_tag, wake_armed, timeout), 0);
      EXPECT_EQ(ring.cq_ready(), 0U);
    }
  } catch (std::system_error const& e) {
    if (e.code() == std::errc::operation_not_permitted ||
        e.code() == std::errc::permission_denied || e.code() == std::errc::function_not_supported) {
      GTEST_SKIP() << "io_uring_setup is not allowed here: " << e.what();
    }
    throw;
  }
}

// -------------------------------------------------------------------------------------------------
// IoUringPlanner dynamic target, alignment, and coalescing

TEST(IoUringPlannerTest, dynamic_io_target_is_backlog_and_slot_aware)
{
  constexpr std::size_t small_block = 64UL << 10;
  EXPECT_EQ(kd::dynamic_io_target(1, 64, small_block), kd::min_dynamic_io_size);
  EXPECT_EQ(kd::dynamic_io_target(2UL << 20, 64, small_block), 2UL << 20);
  EXPECT_EQ(kd::dynamic_io_target(64UL << 20, 64, small_block), 4UL << 20);
  EXPECT_EQ(kd::dynamic_io_target(64UL << 20, 512, small_block), kd::max_dynamic_io_size);
  EXPECT_EQ(kd::dynamic_io_target(64UL << 20, 0, small_block), 0U);
  EXPECT_EQ(kd::dynamic_io_target(64UL << 20, 64, 0), 0U);

  constexpr std::size_t big_block = 1UL << 20;
  EXPECT_EQ(kd::dynamic_io_target(1, 64, big_block), big_block);
  EXPECT_EQ(kd::dynamic_io_target(3 * big_block + 1, 64, big_block), 4 * big_block);
  EXPECT_EQ(kd::dynamic_io_target(kd::max_dynamic_io_size, 3, big_block), 3 * big_block);
  EXPECT_EQ(kd::dynamic_io_target(kd::max_dynamic_io_size, 1, 2 * kd::max_dynamic_io_size),
            kd::max_dynamic_io_size);
}

TEST(IoUringPlannerTest, align_to_physical_handles_bounds_and_overflow)
{
  constexpr auto max_end = kd::max_file_range_end;

  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{5000, 9000}, 20'000),
            (kx::ByteRange{4096, 12'288}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{4096, 8192}, 20'000), (kx::ByteRange{4096, 8192}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{5000, 9000}, 10'000), (kx::ByteRange{4096, 8192}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{16'384, 4096}, 10'000), (kx::ByteRange{16'384, 0}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{5000, 9000}, 20'000, 0),
            (kx::ByteRange{5000, 9000}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{5000, 9000}, 10'000, 0),
            (kx::ByteRange{5000, 5000}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{5000, 9000}, 20'000, 3000),
            (kx::ByteRange{3000, 12'000}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{max_end - 1, 10}, max_end),
            (kx::ByteRange{max_end - 4095, 4095}));
  EXPECT_EQ(kd::align_to_physical(kx::ByteRange{max_end, 1}, max_end), (kx::ByteRange{0, 0}));
}

// -------------------------------------------------------------------------------------------------
// planned_host_staging_bytes (GPU-free)

TEST(IoContextAccountingTest, planned_host_staging_bytes)
{
  // Host-only default.
  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(kx::IoContextOptions{}), 0U);

  // Self-allocated flat pool with budget floor rounding.
  {
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors     = 4;
    opts.host_staging.block_bytes  = std::size_t{1} << 20;
    opts.host_staging.budget_bytes = (std::size_t{3} << 20) + 8192;
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), std::size_t{12} << 20);
  }

  // External blocks on flat pool.
  {
    constexpr std::size_t blk = std::size_t{64} << 10;
    AlignedBuffer slab{5 * blk};
    kx::IoContextOptions opts;
    opts.io_uring.num_reactors    = 3;
    opts.host_staging.block_bytes = blk;
    for (std::size_t i = 0; i < 5; ++i) {
      opts.host_staging.blocks.push_back(slab.data() + i * blk);
    }
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 5 * blk);
  }

  // Per-GPU reactor groups: inherited budget + per-group external blocks + explicit host-only.
  {
    constexpr std::size_t blk = std::size_t{512} << 10;
    AlignedBuffer slab{5 * blk};
    kx::IoContextOptions opts;
    opts.host_staging.block_bytes  = std::size_t{1} << 20;
    opts.host_staging.budget_bytes = std::size_t{2} << 20;

    kx::ReactorGroup group0;
    group0.device_id          = 0;
    group0.num_read_reactors  = 2;
    group0.num_write_reactors = 1;

    kx::ReactorGroup group1;
    group1.device_id                 = 1;
    group1.num_read_reactors         = 2;
    group1.num_write_reactors        = 0;
    group1.host_staging              = kx::HostStagingOptions{};
    group1.host_staging->block_bytes = blk;
    for (std::size_t i = 0; i < 5; ++i) {
      group1.host_staging->blocks.push_back(slab.data() + i * blk);
    }

    kx::ReactorGroup group2;
    group2.device_id         = 2;
    group2.num_read_reactors = 1;
    group2.host_staging      = kx::HostStagingOptions{};

    opts.reactor_groups = {group0, group1, group2};
    // group0: 3 * 2 MiB = 6 MiB; group1: 5 * 512 KiB = 2.5 MiB; group2: 0.
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), (std::size_t{6} << 20) + 5 * blk);
  }

  // Invalid option combinations throw std::invalid_argument; unimplemented transports throw
  // NotImplementedError after validating staging and reactor-group options.
  {
    kx::IoContextOptions bad_transport;
    bad_transport.transport = static_cast<kx::TransportPolicy>(99);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(bad_transport),
                 std::invalid_argument);

    kx::IoContextOptions posix_opts;
    posix_opts.transport             = kx::TransportPolicy::POSIX_LIBCURL;
    posix_opts.io_uring.num_reactors = 0;
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(posix_opts),
                 kx::NotImplementedError);

    kx::IoContextOptions posix_bad_staging;
    posix_bad_staging.transport                 = kx::TransportPolicy::POSIX_LIBCURL;
    posix_bad_staging.host_staging.budget_bytes = 4096;
    posix_bad_staging.host_staging.block_bytes  = 1000;
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(posix_bad_staging),
                 std::invalid_argument);

    kx::IoContextOptions posix_bad_group;
    posix_bad_group.transport = kx::TransportPolicy::POSIX_LIBCURL;
    posix_bad_group.reactor_groups.push_back(kx::ReactorGroup{});  // device_id == -1
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(posix_bad_group),
                 std::invalid_argument);

    kx::IoContextOptions neg_device;
    neg_device.reactor_groups.push_back(kx::ReactorGroup{});  // default device_id == -1
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(neg_device),
                 std::invalid_argument);

    kx::IoContextOptions explicit_neg_device;
    explicit_neg_device.reactor_groups.push_back(kx::ReactorGroup{-2});
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(explicit_neg_device),
                 std::invalid_argument);

    kx::IoContextOptions dup_device;
    dup_device.reactor_groups.push_back(kx::ReactorGroup{0});
    dup_device.reactor_groups.push_back(kx::ReactorGroup{1});
    dup_device.reactor_groups.push_back(kx::ReactorGroup{0});
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(dup_device),
                 std::invalid_argument);

    kx::IoContextOptions zero_reactors;
    zero_reactors.io_uring.num_reactors = 0;
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(zero_reactors),
                 std::invalid_argument);

    constexpr std::size_t small_blk = 4096;
    AlignedBuffer slab{4 * small_blk};
    kx::IoContextOptions too_few_blocks;
    too_few_blocks.io_uring.num_reactors    = 4;
    too_few_blocks.host_staging.block_bytes = small_blk;
    too_few_blocks.host_staging.blocks      = {
      slab.data(), slab.data() + small_blk, slab.data() + 2 * small_blk};
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(too_few_blocks),
                 std::invalid_argument);

    kx::IoContextOptions owner_no_blocks;
    owner_no_blocks.host_staging.blocks_owner = std::make_shared<int>(1);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(owner_no_blocks),
                 std::invalid_argument);

    kx::IoContextOptions top_blocks_with_groups;
    top_blocks_with_groups.host_staging.block_bytes = small_blk;
    top_blocks_with_groups.host_staging.blocks.push_back(slab.data());
    top_blocks_with_groups.reactor_groups.push_back(kx::ReactorGroup{0});
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(top_blocks_with_groups),
                 std::invalid_argument);

    kx::IoContextOptions empty_group;
    kx::ReactorGroup zero_group;
    zero_group.device_id         = 0;
    zero_group.num_read_reactors = 0;
    empty_group.reactor_groups.push_back(zero_group);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(empty_group),
                 std::invalid_argument);

    kx::IoContextOptions group_too_few_blocks;
    kx::ReactorGroup group;
    group.device_id                 = 0;
    group.num_read_reactors         = 2;
    group.num_write_reactors        = 1;
    group.host_staging              = kx::HostStagingOptions{};
    group.host_staging->block_bytes = small_blk;
    group.host_staging->blocks      = {slab.data(), slab.data() + small_blk};
    group_too_few_blocks.reactor_groups.push_back(group);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(group_too_few_blocks),
                 std::invalid_argument);

    kx::IoContextOptions overflow;
    overflow.io_uring.num_reactors     = 4;
    overflow.host_staging.block_bytes  = 4096;
    overflow.host_staging.budget_bytes = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(overflow), std::invalid_argument);
  }
}
