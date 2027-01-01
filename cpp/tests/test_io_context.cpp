/*
 * SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Tests for kvikio::experimental::IoContext on the local io_uring transport (host reads).
// Tests requiring io_uring skip when unavailable; seccomp refusal tests run in a child process.

#include <dlfcn.h>
#include <fcntl.h>
#include <linux/magic.h>
#include <poll.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/vfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

// GCC 15 at -O1 (e.g. TSan) emits a false-positive -Wmaybe-uninitialized inside stdexec v0.11.0's
// `__var::__variant::__destroy` when instantiating `stdexec::spawn_future`.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <stdexec/execution.hpp>
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <kvikio/experimental/io_context.hpp>

#include "utils/child_process.hpp"
#include "utils/io_test_utils.hpp"
#include "utils/utils.hpp"

namespace kx = kvikio::experimental;
using kvikio::test::AlignedBuffer;
using kvikio::test::holds_pattern;
using kvikio::test::pattern_byte;
using kvikio::test::PatternFile;

namespace {

[[nodiscard]] bool is_shared_object_loaded(char const* soname) noexcept
{
  void* const handle = ::dlopen(soname, RTLD_NOLOAD | RTLD_LAZY);
  if (handle != nullptr) {
    ::dlclose(handle);
    return true;
  }
  return false;
}

bool const g_libcuda_loaded_before_main = is_shared_object_loaded("libcuda.so.1");

class NoLibCudaLoadedEnvironment final : public ::testing::Environment {
 public:
  void TearDown() override
  {
    EXPECT_TRUE(is_shared_object_loaded("libc.so.6"))
      << "dlopen(RTLD_NOLOAD | RTLD_LAZY) positive self-check failed for libc.so.6";
    if (!g_libcuda_loaded_before_main) {
      EXPECT_FALSE(is_shared_object_loaded("libcuda.so.1"))
        << "NO_GPU CPU suite IO_CONTEXT_TEST unexpectedly loaded libcuda.so.1";
    }
  }
};

[[maybe_unused]] ::testing::Environment* const g_no_libcuda_env =
  ::testing::AddGlobalTestEnvironment(new NoLibCudaLoadedEnvironment());

class IoContextTest : public ::testing::Test {
 protected:
  void SetUp() override { KVIKIO_SKIP_WITHOUT_IO_URING(); }
};

/// Wait until @p predicate holds, up to @p timeout.
template <class Predicate>
bool eventually(Predicate predicate, std::chrono::milliseconds timeout = std::chrono::seconds{10})
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  return true;
}

}  // namespace

// -------------------------------------------------------------------------------------------------
// Single reads

TEST_F(IoContextTest, read_is_lazy_and_unstarted_senders_do_not_touch_buffers)
{
  PatternFile const file{(1 << 20) + 7};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // Destroyed unstarted (unconnected & connected): zero I/O, untouched buffer.
  {
    AlignedBuffer untouched{4096, 0xEE};
    auto s1 = context.read(object, {{0, 4096}, untouched.data()});
    auto op = stdexec::connect(context.read(object, {{4096, 4096}, untouched.data()}),
                               kvikio::test::TestReceiver<std::size_t>{
                                 std::make_shared<kvikio::test::SharedOutcome<std::size_t>>()});
    (void)s1;
    (void)op;
    EXPECT_TRUE(untouched.all(0xEE));
  }

  // Created sender submits only when started.
  AlignedBuffer buffer{100'000, 0xEE};
  auto sender = context.read(object, {{4099, 100'000}, buffer.data()});
  std::this_thread::sleep_for(std::chrono::milliseconds{10});
  EXPECT_TRUE(buffer.all(0xEE));
  auto const result = kvikio::test::wait_for(std::move(sender));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 100'000);
  EXPECT_TRUE(holds_pattern(buffer.data(), 4099, 100'000));
}

TEST_F(IoContextTest, read_past_the_known_length_throws_and_touches_nothing)
{
  PatternFile const file{8};
  kx::IoContext context;
  auto const object = context.open(file.path());
  ASSERT_EQ(object.size(), 8);
  AlignedBuffer buffer{16, 0x5A};

  EXPECT_THROW((void)context.read(object, {{6, 4}, buffer.data()}), std::invalid_argument);
  EXPECT_THROW((void)context.read(object, {{9, 0}, buffer.data()}), std::invalid_argument);
  EXPECT_THROW((void)context.read(object, {{SIZE_MAX, 2}, buffer.data()}), std::invalid_argument);
  EXPECT_TRUE(buffer.all(0x5A));

  // Trimmed to the length, the read is complete.
  auto const tail = kvikio::test::wait_for(context.read(object, {{6, 2}, buffer.data()}));
  ASSERT_TRUE(tail.succeeded()) << tail.what();
  EXPECT_EQ(*tail.value, 2);
  EXPECT_TRUE(holds_pattern(buffer.data(), 6, 2));

  // An empty range at the end succeeds with 0.
  auto const empty = kvikio::test::wait_for(context.read(object, {{8, 0}, nullptr}));
  ASSERT_TRUE(empty.succeeded()) << empty.what();
  EXPECT_EQ(*empty.value, 0);
}

TEST_F(IoContextTest, read_of_a_file_truncated_after_open_fails_with_eio)
{
  PatternFile const file{1 << 20};
  kx::IoContext context;
  auto const object = context.open(file.path());
  std::filesystem::resize_file(file.path(), 4096);
  AlignedBuffer buffer{1 << 20};

  auto const cut = kvikio::test::wait_for(context.read(object, {{0, 1 << 20}, buffer.data()}));
  ASSERT_EQ(cut.how, decltype(cut)::Kind::ERROR);
  EXPECT_EQ(cut.error_code(), std::errc::io_error) << cut.what();

  // What is still in the file reads fine.
  std::fill_n(buffer.data(), 4096, static_cast<std::uint8_t>(0xEE));
  auto const kept = kvikio::test::wait_for(context.read(object, {{0, 4096}, buffer.data()}));
  ASSERT_TRUE(kept.succeeded()) << kept.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 4096));
}

TEST_F(IoContextTest, unaligned_and_aligned_reads_return_the_same_bytes)
{
  PatternFile const file{3 * 4096 + 100};
  kx::IoContext context;
  auto const object = context.open(file.path());
  // Aligned offset, length and buffer qualify for O_DIRECT; the odd one goes through the page
  // cache.
  for (auto const range : {kx::ByteRange{4096, 2 * 4096}, kx::ByteRange{1, 3 * 4096 + 99}}) {
    AlignedBuffer buffer{range.size};
    auto const result = kvikio::test::wait_for(context.read(object, {range, buffer.data()}));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_TRUE(holds_pattern(buffer.data(), range.offset, range.size));
  }
}

// -------------------------------------------------------------------------------------------------
// Opening objects

TEST_F(IoContextTest, open_reports_size_and_a_reusable_identity)
{
  EXPECT_TRUE(kx::IoObject{}.identity().empty());
  EXPECT_TRUE(kx::IoObject{}.path().empty());

  PatternFile const file{12345};
  PatternFile const other{12345};
  kx::IoContext context;
  auto const object = context.open(file.path());
  EXPECT_EQ(object.size(), 12345);
  EXPECT_FALSE(object.writable());
  EXPECT_EQ(object.path(), file.path());

  auto const identity = object.identity();
  EXPECT_FALSE(identity.empty());
  // Two opens of the same unchanged file have equal identities; a distinct file does not.
  EXPECT_EQ(context.open(file.path()).identity(), identity);
  EXPECT_NE(context.open(other.path()).identity(), identity);
}

TEST_F(IoContextTest, an_open_object_keeps_reading_its_file_after_a_rename_or_a_replacement)
{
  PatternFile const file{8192};
  kx::IoContext context;
  auto const object   = context.open(file.path());
  auto const identity = object.identity();

  auto const moved = file.path() + ".moved";
  std::filesystem::rename(file.path(), moved);
  {
    std::ofstream replacement(file.path(), std::ios::binary);
    replacement << std::string(100, 'x');
    replacement.close();
    ASSERT_TRUE(static_cast<bool>(replacement));
  }
  // The handle still reads the original bytes, and its identity did not change.
  AlignedBuffer buffer{8192};
  auto const result = kvikio::test::wait_for(context.read(object, {{0, 8192}, buffer.data()}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 8192));
  EXPECT_EQ(object.identity(), identity);
  // The replacement is a different file and gets a different identity.
  auto const replacement = context.open(file.path());
  EXPECT_FALSE(replacement.identity().empty());
  EXPECT_NE(replacement.identity(), identity);
  // The moved path still holds the original bytes; a rename may update ctime, so its identity
  // need not match the original handle.
  auto const reopened = context.open(moved);
  EXPECT_FALSE(reopened.identity().empty());
  EXPECT_NE(reopened.identity(), replacement.identity());
}

TEST_F(IoContextTest, open_accepts_file_scheme_paths)
{
  PatternFile const file{100};
  auto const file_uri = kvikio::test::encode_file_uri_path(file.path());
  kx::IoContext context;
  auto const bare_file = context.open(file.path());
  for (auto const& path :
       {"file:" + file_uri, "file://" + file_uri, "FILE://localhost" + file_uri}) {
    auto const object = context.open(path);
    EXPECT_EQ(object.size(), 100) << path;
    EXPECT_EQ(object.path(), file.path()) << path;
    EXPECT_EQ(object.identity(), bare_file.identity()) << path;
  }

  auto const expect_invalid = [&](std::string const& path) {
    try {
      (void)context.open(path);
      ADD_FAILURE() << "expected std::system_error for " << path;
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::invalid_argument) << path;
    }
  };
  for (auto const* path :
       {"file:", "FILE:", "file://", "file:relative/path.bin", "file://fileserver"}) {
    expect_invalid(path);
  }
  expect_invalid("file://fileserver" + file_uri);
  expect_invalid(file.path() + '\0' + "ignored");
  for (auto const* suffix : {"%00ignored", "%ZZ", "%2"}) {
    expect_invalid("file://" + file_uri + suffix);
  }

  // The same existing file must open by bare path and escaped URI, but not by a raw URI.
  kvikio::test::TempDir dir;
  auto const encoded_dir = kvikio::test::encode_file_uri_path(dir.path().string());
  auto const dir_prefix  = encoded_dir.ends_with('/') ? encoded_dir : encoded_dir + "/";
  for (auto const& [name, encoded] : {std::pair{"a+b?c", "a+b%3Fc"},
                                      std::pair{"a#b", "a%23b"},
                                      std::pair{"a b", "a%20b"},
                                      std::pair{"a[b]", "a%5Bb%5D"}}) {
    auto const literal = (dir.path() / name).string();
    {
      std::ofstream out{literal, std::ios::binary};
      out << "data";
      out.close();
      ASSERT_TRUE(static_cast<bool>(out));
    }
    auto const bare    = context.open(literal);
    auto const escaped = context.open("file://" + dir_prefix + encoded);
    EXPECT_EQ(escaped.path(), literal);
    EXPECT_EQ(escaped.identity(), bare.identity());
    expect_invalid("file://" + dir_prefix + name);
  }

  // HTTP/S3 URI schemes fail with ENOTSUP on a local-only IoContext (remote channel not
  // configured), while unimplemented schemes still fail with NotImplementedError rather than
  // falling through to ENOENT.
  for (auto const* uri :
       {"s3://bucket/key.parquet", "https://example.com/file.bin", "http://example.com/file.bin"}) {
    EXPECT_TRUE(
      kvikio::test::throws_system_error([&] { (void)context.open(uri); }, std::errc::not_supported))
      << uri;
  }
  for (auto const* uri : {"rdma_s3://bucket/key.parquet",
                          "gs://bucket/object",
                          "az://container/blob",
                          "hdfs://namenode/path"}) {
    EXPECT_THROW((void)context.open(uri), kx::NotImplementedError) << uri;
  }

  EXPECT_TRUE(context.supports("/tmp/example.bin"));
  EXPECT_TRUE(context.supports("file:///tmp/example.bin"));
  EXPECT_FALSE(context.supports("http://example.com/file.bin"));
  EXPECT_FALSE(context.supports("https://example.com/file.bin"));
  EXPECT_FALSE(context.supports("s3://bucket/key.parquet"));
  EXPECT_FALSE(context.supports("gs://bucket/object"));
  EXPECT_FALSE(context.supports("rdma_s3://bucket/key.parquet"));
}

TEST_F(IoContextTest, open_keeps_the_errno_of_a_missing_file_and_rejects_non_regular_files)
{
  kx::IoContext context;
  kvikio::test::TempDir dir;
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.open((dir.path() / "missing").string()); },
    std::errc::no_such_file_or_directory));
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open(dir.path().string()); },
                                                std::errc::invalid_argument));
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open("/dev/null"); },
                                                std::errc::invalid_argument));
  auto const fifo = (dir.path() / "pipe.fifo").string();
  ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
  EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)context.open(fifo); },
                                                std::errc::invalid_argument));
}

TEST_F(IoContextTest, one_context_reads_many_files_concurrently)
{
  constexpr std::size_t n_files   = 8;
  constexpr std::size_t n_threads = 4;
  constexpr std::size_t bytes     = 256 * 1024 + 3;
  auto const file_tag             = [](std::size_t file_idx) noexcept {
    return static_cast<std::uint8_t>(kvikio::test::pattern_byte(bytes - 1) ^ (file_idx + 1));
  };
  std::vector<std::unique_ptr<PatternFile>> files;
  for (std::size_t i = 0; i < n_files; ++i) {
    files.push_back(std::make_unique<PatternFile>(bytes));
    std::fstream patch(files.back()->path(), std::ios::binary | std::ios::in | std::ios::out);
    patch.seekp(static_cast<std::streamoff>(bytes - 1));
    auto const tag = static_cast<char>(file_tag(i));
    patch.write(&tag, 1);
    patch.close();
    ASSERT_TRUE(static_cast<bool>(patch));
  }
  kx::IoContext context;
  std::vector<kx::IoObject> objects;
  for (auto const& file : files) {
    objects.push_back(context.open(file->path()));
  }
  std::atomic<std::size_t> failures{0};
  std::vector<std::thread> threads;
  for (std::size_t thread_idx = 0; thread_idx < n_threads; ++thread_idx) {
    threads.emplace_back([&, thread_idx] {
      for (std::size_t round = 0; round < 8; ++round) {
        for (std::size_t file_idx = 0; file_idx < n_files; ++file_idx) {
          AlignedBuffer buffer{bytes};
          auto const offset = (thread_idx * 509 + round * 17) % 4096;
          auto const size   = bytes - offset;
          auto const result = kvikio::test::wait_for(
            context.read(objects[file_idx], {{offset, size}, buffer.data()}));
          auto const* raw = static_cast<std::uint8_t const*>(buffer.data());
          if (!result.succeeded() || *result.value != size ||
              !holds_pattern(buffer.data(), offset, size - 1) ||
              raw[size - 1] != file_tag(file_idx)) {
            failures.fetch_add(1);
          }
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_EQ(failures.load(), 0);
}

// -------------------------------------------------------------------------------------------------
// Batch reads

namespace {

struct BatchFixture {
  static constexpr std::size_t file_bytes = 6 * 65536 + 11;
  PatternFile file{file_bytes};
  AlignedBuffer contiguous{70000};
  AlignedBuffer chunked{3 * 65536};
  std::vector<kx::HostChunk> chunks;
  std::vector<kx::ReadSlice> slices;

  BatchFixture()
  {
    // Slice 0: one unaligned contiguous range. Slice 1: an aligned range in three chunks of
    // its own buffer. Slice 2: empty.
    for (std::size_t i = 0; i < 3; ++i) {
      chunks.push_back(kx::HostChunk{
        {65536 * (2 + i), 65536}, chunked.data() + i * 65536, 100 + static_cast<std::uint64_t>(i)});
    }
    slices.push_back(kx::ReadSlice{{13, 70000}, contiguous.data(), {}, {}, 7});
    slices.push_back(kx::ReadSlice{{2 * 65536, 3 * 65536}, nullptr, chunks, {}, 0});
    slices.push_back(kx::ReadSlice{{100, 0}, nullptr, {}, {}, 0});
  }

  [[nodiscard]] bool filled() const
  {
    return holds_pattern(contiguous.data(), 13, 70000) &&
           holds_pattern(chunked.data(), 2 * 65536, 3 * 65536);
  }
};

struct ChunkCollector {
  std::mutex mutex;
  std::map<std::uint64_t, kx::ReadyChunk> seen;
  std::atomic<std::size_t> invocations{0};
  std::atomic<std::size_t> duplicates{0};
  std::atomic<std::size_t> bad_payloads{0};

  static void on_ready(std::span<kx::ReadyChunk const> chunks, void* user) noexcept
  {
    auto* self = static_cast<ChunkCollector*>(user);
    self->invocations.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard lock(self->mutex);
    for (auto const& chunk : chunks) {
      if (!holds_pattern(chunk.data, chunk.range.offset, chunk.range.size)) {
        self->bad_payloads.fetch_add(1, std::memory_order_relaxed);
      }
      if (!self->seen.emplace(chunk.id, chunk).second) {
        self->duplicates.fetch_add(1, std::memory_order_relaxed);
      }
    }
  }

  [[nodiscard]] kx::ReadyChunkCallback callback() noexcept
  {
    return kx::ReadyChunkCallback{&ChunkCollector::on_ready, this};
  }
};

}  // namespace

TEST_F(IoContextTest, batch_read_fills_contiguous_and_chunked_targets)
{
  BatchFixture batch;
  kx::IoContext context;
  auto const object = context.open(batch.file.path());
  auto const result = kvikio::test::wait_for(context.batch_read(object, batch.slices));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, 70000 + 3 * 65536);
  EXPECT_TRUE(batch.filled());
}

TEST_F(IoContextTest, batch_read_validates_slices_and_handles_empty_batch)
{
  BatchFixture batch;
  kx::IoContext context;
  auto const object = context.open(batch.file.path());

  auto const empty = kvikio::test::wait_for(context.batch_read(object, {}));
  ASSERT_TRUE(empty.succeeded()) << empty.what();
  EXPECT_EQ(*empty.value, 0);

  batch.slices.push_back(kx::ReadSlice{{BatchFixture::file_bytes - 4, 5}, batch.contiguous.data()});
  EXPECT_THROW((void)context.batch_read(object, batch.slices), std::invalid_argument);
  EXPECT_TRUE(batch.contiguous.all(0xEE) && batch.chunked.all(0xEE));

  AlignedBuffer buf{65536, 0xEE};
  std::vector<kx::HostChunk> gap{{{0, 4096}, buf.data(), 0}, {{8192, 4096}, buf.data(), 1}};
  for (auto const& bad : {kx::ReadSlice{{0, 12288}, nullptr, gap},
                          kx::ReadSlice{{0, 4096}, buf.data(), gap},
                          kx::ReadSlice{{0, 4096}, nullptr, {}},
                          kx::ReadSlice{{0, 0}, nullptr, gap}}) {
    std::array<kx::ReadSlice, 1> const one{bad};
    EXPECT_THROW((void)context.batch_read(object, one), std::invalid_argument);
  }
  EXPECT_TRUE(buf.all(0xEE));
}

TEST_F(IoContextTest, batch_read_on_chunk_ready_delivers_merged_chunks_once)
{
  // 1. Mixed contiguous + scatter batch notifies each target once before completion.
  {
    BatchFixture batch;
    kx::IoContext context;
    auto const object = context.open(batch.file.path());
    ChunkCollector collector;
    auto const result =
      kvikio::test::wait_for(context.batch_read(object, batch.slices, {}, collector.callback()));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, 70000 + 3 * 65536);
    EXPECT_EQ(collector.duplicates.load(), 0);
    EXPECT_EQ(collector.bad_payloads.load(), 0);
    ASSERT_EQ(collector.seen.size(), 4);
    EXPECT_EQ(collector.seen.at(7).slice_index, 0);
    for (std::uint64_t id = 100; id < 103; ++id) {
      EXPECT_EQ(collector.seen.at(id).slice_index, 1);
      EXPECT_EQ(collector.seen.at(id).memory_kind, kvikio::MemoryKind::HOST);
    }
  }

  // 2. 16 merged chunks arrive in a single batched callback invocation.
  {
    constexpr std::size_t num_chunks  = 16;
    constexpr std::size_t chunk_bytes = 4096;
    constexpr std::size_t total_bytes = num_chunks * chunk_bytes;
    PatternFile const file{total_bytes};
    AlignedBuffer buffer{total_bytes};
    std::vector<kx::HostChunk> chunks;
    chunks.reserve(num_chunks);
    for (std::size_t i = 0; i < num_chunks; ++i) {
      chunks.push_back({{i * chunk_bytes, chunk_bytes}, buffer.data() + i * chunk_bytes, 1000 + i});
    }
    std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, total_bytes}, nullptr, chunks}};
    kx::IoContext context;
    ChunkCollector collector;
    auto const result = kvikio::test::wait_for(
      context.batch_read(context.open(file.path()), slices, {}, collector.callback()));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(collector.invocations.load(), 1);
    EXPECT_EQ(collector.seen.size(), num_chunks);
    EXPECT_EQ(collector.duplicates.load() + collector.bad_payloads.load(), 0);
  }
}

TEST_F(IoContextTest, failed_and_truncated_batches_publish_filled_prefix_before_error)
{
  // Multi-slice truncation and single merged-scatter-slice truncation both publish filled prefixes.
  constexpr std::size_t chunk_bytes = 4096;
  PatternFile const file{2 * chunk_bytes};
  AlignedBuffer buf{2 * chunk_bytes, 0xEE};
  kx::IoContextOptions opts;
  opts.io_uring.num_reactors = 1;
  kx::IoContext context{opts};
  auto const object = context.open(file.path());
  std::filesystem::resize_file(file.path(), chunk_bytes);

  std::array<kx::ReadSlice, 2> const two_slices{
    kx::ReadSlice{{0, chunk_bytes}, buf.data(), {}, {}, 1},
    kx::ReadSlice{{chunk_bytes, chunk_bytes}, buf.data() + chunk_bytes, {}, {}, 2},
  };
  std::array<kx::HostChunk, 2> const scatter{
    kx::HostChunk{{0, chunk_bytes}, buf.data(), 1},
    kx::HostChunk{{chunk_bytes, chunk_bytes}, buf.data() + chunk_bytes, 2},
  };
  std::array<kx::ReadSlice, 1> const merged{kx::ReadSlice{{0, 2 * chunk_bytes}, nullptr, scatter}};

  for (auto const slices :
       {std::span<kx::ReadSlice const>{two_slices}, std::span<kx::ReadSlice const>{merged}}) {
    std::fill_n(buf.data(), 2 * chunk_bytes, static_cast<std::uint8_t>(0xEE));
    ChunkCollector collector;
    auto const result =
      kvikio::test::wait_for(context.batch_read(object, slices, {}, collector.callback()));
    ASSERT_EQ(result.how, decltype(result)::Kind::ERROR);
    EXPECT_EQ(result.error_code(), std::errc::io_error);
    EXPECT_EQ(collector.duplicates.load() + collector.bad_payloads.load(), 0);
    ASSERT_EQ(collector.seen.size(), 1);
    EXPECT_EQ(collector.seen.at(1).id, 1);
    EXPECT_TRUE(holds_pattern(buf.data(), 0, chunk_bytes));
  }
}

TEST_F(IoContextTest, batch_read_concurrent_callback_and_stop_token_stress)
{
  constexpr std::size_t num_slices       = 16;
  constexpr std::size_t chunks_per_slice = 4;
  constexpr std::size_t total_chunks     = num_slices * chunks_per_slice;
  constexpr std::size_t chunk_bytes      = 4096;
  constexpr std::size_t total_bytes      = total_chunks * chunk_bytes;
  PatternFile const file{total_bytes};
  AlignedBuffer buffer{total_bytes};

  std::vector<kx::HostChunk> chunks;
  chunks.reserve(total_chunks);
  std::vector<kx::ReadSlice> slices;
  slices.reserve(num_slices);
  for (std::size_t s = 0; s < num_slices; ++s) {
    auto const first = chunks.size();
    for (std::size_t c = 0; c < chunks_per_slice; ++c) {
      auto const id = s * chunks_per_slice + c;
      chunks.push_back(
        kx::HostChunk{{id * chunk_bytes, chunk_bytes}, buffer.data() + id * chunk_bytes, id});
    }
    slices.push_back(
      kx::ReadSlice{{s * chunks_per_slice * chunk_bytes, chunks_per_slice * chunk_bytes},
                    nullptr,
                    std::span<kx::HostChunk const>{chunks.data() + first, chunks_per_slice}});
  }

  kx::IoContextOptions context_options;
  context_options.io_uring.num_reactors = 4;
  kx::IoContext context{context_options};
  auto const object = context.open(file.path());

  for (std::size_t round = 0; round < 40; ++round) {
    std::fill_n(buffer.data(), total_bytes, static_cast<std::uint8_t>(0xEE));
    ChunkCollector collector;
    stdexec::inplace_stop_source stop_source;
    auto op = kvikio::test::start_with_stop(
      context.batch_read(object, slices, {}, collector.callback()), stop_source.get_token());

    bool const with_cancel = (round % 2) == 1;
    if (with_cancel) { stop_source.request_stop(); }

    auto const& comp = op.wait();
    EXPECT_EQ(collector.duplicates.load(), 0);
    EXPECT_EQ(collector.bad_payloads.load(), 0);
    if (!with_cancel) {
      ASSERT_TRUE(comp.succeeded()) << comp.what();
      EXPECT_EQ(*comp.value, total_bytes);
      EXPECT_EQ(collector.seen.size(), total_chunks);
    } else {
      EXPECT_TRUE(comp.succeeded() || comp.stopped()) << comp.what();
      if (comp.succeeded()) {
        EXPECT_EQ(*comp.value, total_bytes);
        EXPECT_EQ(collector.seen.size(), total_chunks);
      }
    }
  }
}

TEST_F(IoContextTest, stop_token_cancels_pre_stopped_and_drains_in_flight_batch)
{
  constexpr std::size_t n_slices = 256;
  constexpr std::size_t stride   = 64 * 1024;
  PatternFile const file{n_slices * stride};
  auto buffer = std::make_unique<AlignedBuffer>(n_slices * stride, 0xEE);
  std::vector<kx::ReadSlice> slices;
  slices.reserve(n_slices);
  for (std::size_t i = 0; i < n_slices; ++i) {
    slices.push_back(kx::ReadSlice{{i * stride, stride}, buffer->data() + i * stride});
  }
  kx::IoContext context;
  auto const object = context.open(file.path());

  // Already-stopped token completes with set_stopped without submitting any I/O.
  {
    stdexec::inplace_stop_source pre_stopped;
    pre_stopped.request_stop();
    auto const result =
      kvikio::test::wait_for_with_stop(context.batch_read(object, slices), pre_stopped.get_token());
    EXPECT_TRUE(result.stopped()) << result.what();
    EXPECT_TRUE(buffer->all(0xEE));
  }

  // Requesting stop mid-flight drains all started I/O before completing so the buffer may go.
  {
    stdexec::inplace_stop_source stop_source;
    auto op =
      kvikio::test::start_with_stop(context.batch_read(object, slices), stop_source.get_token());
    stop_source.request_stop();
    auto const result = op.wait();
    ASSERT_TRUE(result.ready()) << "timed out waiting for stop drain";
    EXPECT_TRUE(result.succeeded() || result.stopped()) << result.what();
  }
  buffer.reset();
}

// -------------------------------------------------------------------------------------------------
// stdexec composition (sync_wait, when_all, continues_on, counting_scope / spawn_future)

TEST_F(IoContextTest, stdexec_sync_wait_when_all_and_continues_on_work_natively)
{
  constexpr std::size_t piece = 65536;
  PatternFile const file{4 * piece};
  AlignedBuffer buf_a{piece};
  AlignedBuffer buf_b{piece};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // sync_wait + when_all
  auto both =
    stdexec::sync_wait(stdexec::when_all(context.read(object, {{0, piece}, buf_a.data()}),
                                         context.read(object, {{piece, piece}, buf_b.data()})));
  ASSERT_TRUE(both.has_value());
  EXPECT_EQ(std::get<0>(*both), piece);
  EXPECT_EQ(std::get<1>(*both), piece);
  EXPECT_TRUE(holds_pattern(buf_a.data(), 0, piece));
  EXPECT_TRUE(holds_pattern(buf_b.data(), piece, piece));

  // continues_on transitions completion off the reactor worker thread.
  struct ScopedRunLoop {
    stdexec::run_loop loop;
    std::jthread thread;
    ScopedRunLoop() : thread([this] { loop.run(); }) {}
    ~ScopedRunLoop() noexcept { loop.finish(); }
  };
  std::thread::id loop_tid{};
  std::thread::id then_tid{};
  std::optional<std::tuple<std::size_t>> chained;
  {
    ScopedRunLoop runner;
    loop_tid = runner.thread.get_id();
    chained  = stdexec::sync_wait(context.read(object, {{2 * piece, piece}, buf_a.data()}) |
                                 stdexec::continues_on(runner.loop.get_scheduler()) |
                                 stdexec::then([&](std::size_t n) {
                                   then_tid = std::this_thread::get_id();
                                   return n;
                                 }));
  }
  ASSERT_TRUE(chained.has_value());
  EXPECT_EQ(std::get<0>(*chained), piece);
  EXPECT_EQ(then_tid, loop_tid);

  // when_all sibling failure propagates stop_token to cancel and drain the sibling read before
  // returning; a failing continues_on read must also unwind and join the run_loop cleanly.
  std::filesystem::resize_file(file.path(), 2 * piece);
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] {
      ScopedRunLoop runner;
      (void)stdexec::sync_wait(context.read(object, {{3 * piece, piece}, buf_a.data()}) |
                               stdexec::continues_on(runner.loop.get_scheduler()));
    },
    std::errc::io_error));
  constexpr std::size_t n_large_slices = 32;
  std::vector<kx::ReadSlice> large_slices;
  AlignedBuffer large_buf{n_large_slices * piece};
  for (std::size_t i = 0; i < n_large_slices; ++i) {
    large_slices.push_back(kx::ReadSlice{{(i % 2) * piece, piece}, large_buf.data() + i * piece});
  }
  EXPECT_THROW((void)stdexec::sync_wait(
                 stdexec::when_all(context.batch_read(object, large_slices),
                                   context.read(object, {{3 * piece, piece}, buf_b.data()}))),
               std::system_error);
}

TEST_F(IoContextTest, stdexec_spawn_future_supports_eager_submission_and_abandon_cancel)
{
  constexpr std::size_t bytes = 100'000;
  PatternFile const file{(1 << 20) + 7};
  kx::IoContext context;
  auto const object = context.open(file.path());
  AlignedBuffer buffer{bytes, 0xEE};
  AlignedBuffer abandoned_buf{bytes, 0xEE};
  std::atomic<bool> completed{false};

  stdexec::counting_scope scope;
  struct ScopeGuard {
    stdexec::counting_scope& scope;
    bool joined{false};
    ~ScopeGuard() noexcept
    {
      if (!joined) {
        scope.request_stop();
        (void)stdexec::sync_wait(scope.join());
      }
    }
  } join_scope{scope};

  // Eager submission via spawn_future: I/O runs before the returned sender is awaited, and can be
  // chained with `| stdexec::then(...)`.
  auto inflight = stdexec::spawn_future(context.read(object, {{4099, bytes}, buffer.data()}) |
                                          stdexec::then([&](std::size_t n) noexcept {
                                            completed.store(true, std::memory_order_release);
                                            return n;
                                          }),
                                        scope.get_token());
  ASSERT_TRUE(eventually([&] { return completed.load(std::memory_order_acquire); }));

  auto result =
    stdexec::sync_wait(std::move(inflight) | stdexec::then([](std::size_t n) { return n + 1; }));
  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(std::get<0>(*result), bytes + 1);
  EXPECT_TRUE(holds_pattern(buffer.data(), 4099, bytes));

  // Abandoning an eager future requests stop and drains safely on scope.join().
  {
    auto dropped = stdexec::spawn_future(context.read(object, {{0, bytes}, abandoned_buf.data()}),
                                         scope.get_token());
    (void)dropped;
  }
  stdexec::sync_wait(scope.join());
  join_scope.joined = true;
}

// -------------------------------------------------------------------------------------------------
// Closing, unstarted senders and lifetime

TEST_F(IoContextTest, close_is_lazy_drains_and_rejects_later_calls)
{
  constexpr std::size_t n_reads = 64;
  constexpr std::size_t bytes   = 64 * 1024;
  PatternFile const file{n_reads * bytes};
  AlignedBuffer buffer{n_reads * bytes, 0xEE};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // Creating close() without starting it does not close the context.
  auto close_sender = context.close();
  auto probe        = kvikio::test::wait_for(context.read(object, {{0, 4096}, buffer.data()}));
  ASSERT_TRUE(probe.succeeded()) << probe.what();

  // A sender created before close() that is started afterwards completes with set_stopped.
  AlignedBuffer late_buf{4096, 0xEE};
  auto late_sender = context.read(object, {{0, 4096}, late_buf.data()});

  std::vector<kvikio::test::Started<kx::BytesSender>> reads;
  for (std::size_t i = 0; i < n_reads; ++i) {
    reads.push_back(
      kvikio::test::start(context.read(object, {{i * bytes, bytes}, buffer.data() + i * bytes})));
  }

  // close() is unstoppable: starting it with an already-stopped token still closes and drains.
  stdexec::inplace_stop_source already_stopped;
  already_stopped.request_stop();
  auto const closed =
    kvikio::test::wait_for_with_stop(std::move(close_sender), already_stopped.get_token());
  ASSERT_TRUE(closed.succeeded()) << closed.what();

  for (auto& read : reads) {
    auto const& result = read.wait(std::chrono::milliseconds{0});
    // Every read reached its terminal state before the close completed.
    ASSERT_TRUE(result.ready());
    EXPECT_TRUE(result.succeeded() || result.stopped()) << result.what();
  }

  auto const late = kvikio::test::wait_for(std::move(late_sender));
  EXPECT_TRUE(late.stopped()) << late.what();
  EXPECT_TRUE(late_buf.all(0xEE));

  EXPECT_THROW((void)context.read(object, {{0, 1}, buffer.data()}), std::logic_error);
  EXPECT_THROW((void)context.open(file.path()), std::logic_error);
  // close() again completes at once once started.
  EXPECT_TRUE(kvikio::test::wait_for(context.close()).succeeded());
}

TEST_F(IoContextTest,
       inline_completions_can_start_async_close_and_sender_outlives_external_io_object)
{
  constexpr std::size_t bytes = 4096;
  PatternFile const file{bytes};
  AlignedBuffer buf{bytes};

  // Releasing external IoObject before start() still completes with exact bytes.
  {
    kx::IoContext context;
    auto sender = [&] {
      auto obj = context.open(file.path());
      return context.read(obj, {{0, bytes}, buf.data()});
    }();
    auto const result = kvikio::test::wait_for(std::move(sender));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, bytes);
    EXPECT_TRUE(holds_pattern(buf.data(), 0, bytes));
  }

  // Empty read, pre-stopped read, and worker completion may all start `close()` asynchronously.
  for (int mode = 0; mode < 3; ++mode) {
    SCOPED_TRACE(mode);
    kx::IoContextOptions options;
    options.io_uring.num_reactors = 1;
    auto context                  = std::make_unique<kx::IoContext>(options);
    auto const object             = context->open(file.path());
    std::optional<kvikio::test::Started<kx::DoneSender>> close_op;
    if (mode == 1) {
      stdexec::inplace_stop_source stop;
      stop.request_stop();
      auto read_op = kvikio::test::start_with_stop(
        stdexec::upon_stopped(context->read(object, {{0, bytes}, buf.data()}),
                              [&] {
                                close_op.emplace(context->close());
                                return std::size_t{0};
                              }),
        stop.get_token());
      ASSERT_TRUE(read_op.wait().succeeded());
    } else {
      kx::ReadSlice const slice =
        mode == 0 ? kx::ReadSlice{{0, 0}, nullptr} : kx::ReadSlice{{0, bytes}, buf.data()};
      auto read_op =
        kvikio::test::start(stdexec::then(context->read(object, slice), [&](std::size_t n) {
          close_op.emplace(context->close());
          return n;
        }));
      ASSERT_TRUE(read_op.wait().succeeded());
      EXPECT_EQ(*read_op.wait().value, slice.range.size);
    }
    ASSERT_TRUE(close_op && close_op->wait().succeeded());
    context.reset();
  }
}

TEST_F(IoContextTest, concurrent_close_and_start_serialize_without_race)
{
  PatternFile const file{4096};
  for (int round = 0; round < 32; ++round) {
    AlignedBuffer buffer{4096};
    auto context      = std::make_unique<kx::IoContext>();
    auto const object = context->open(file.path());
    auto read_sender  = context->read(object, {{0, 4096}, buffer.data()});
    auto c1           = context->close();
    auto c2           = context->close();
    kvikio::test::Outcome<std::size_t> read_outcome;
    kvikio::test::Outcome<void> close1_outcome;
    kvikio::test::Outcome<void> close2_outcome;
    std::atomic<bool> go{false};
    std::thread reader([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      read_outcome = kvikio::test::wait_for(std::move(read_sender));
    });
    std::thread closer1([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      close1_outcome = kvikio::test::wait_for(std::move(c1));
    });
    std::thread closer2([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      close2_outcome = kvikio::test::wait_for(std::move(c2));
    });
    go.store(true, std::memory_order_release);
    closer1.join();
    closer2.join();
    reader.join();
    context.reset();
    EXPECT_TRUE(read_outcome.succeeded() || read_outcome.stopped()) << read_outcome.what();
    EXPECT_TRUE(close1_outcome.succeeded()) << close1_outcome.what();
    EXPECT_TRUE(close2_outcome.succeeded()) << close2_outcome.what();
  }
}

TEST_F(IoContextTest, two_contexts_are_independent)
{
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
  kx::IoContext first;
  kx::IoContext second;
  auto const from_first  = first.open(file.path());
  auto const from_second = second.open(file.path());
  ASSERT_TRUE(kvikio::test::wait_for(first.close()).succeeded());
  auto const result = kvikio::test::wait_for(second.read(from_second, {{0, 65536}, buffer.data()}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 65536));
  // An IoObject is bound to the IoContext that opened it: metadata remains queryable after its
  // owning context closes, while another IoContext rejects it with std::invalid_argument.
  EXPECT_EQ(from_first.size(), 65536);
  EXPECT_FALSE(from_first.identity().empty());
  AlignedBuffer cross_buffer{64, 0xEE};
  EXPECT_THROW((void)second.read(from_first, {{1, 10}, cross_buffer.data()}),
               std::invalid_argument);
  std::vector<kx::ReadSlice> const cross_slices{{{1, 10}, cross_buffer.data()}};
  EXPECT_THROW((void)second.batch_read(from_first, cross_slices), std::invalid_argument);
  EXPECT_TRUE(cross_buffer.all(0xEE));
}

TEST_F(IoContextTest, unimplemented_operations_and_empty_object_fail_synchronously)
{
  kvikio::test::TempDir dir;
  auto const new_path = (dir.path() / "new.bin").string();
  PatternFile const file{4096};
  AlignedBuffer buf{4096, 0xEE};
  kx::IoContext context;

  // Empty IoObject rejects every operation.
  kx::IoObject const empty_object;
  std::array<kx::ReadSlice, 1> const one_read{kx::ReadSlice{{0, 1}, buf.data()}};
  EXPECT_THROW((void)context.read(empty_object, one_read[0]), std::invalid_argument);
  EXPECT_THROW((void)context.batch_read(empty_object, one_read), std::invalid_argument);
  EXPECT_THROW((void)context.write(empty_object, {{0, 1}, buf.data()}), std::invalid_argument);
  EXPECT_THROW((void)context.flush(empty_object), std::invalid_argument);

  // Writable opens, writes, flushes, and device reads throw NotImplementedError synchronously.
  kx::OpenOptions writable;
  writable.write_mode = kx::WriteMode::CREATE_OR_TRUNCATE;
  EXPECT_THROW((void)context.open(new_path, writable), kx::NotImplementedError);
  EXPECT_FALSE(std::filesystem::exists(new_path));

  // Local opens (bare path and file:// URI) reject any remote OpenOptions field synchronously with
  // std::invalid_argument.
  {
    auto const file_uri = "file://" + kvikio::test::encode_file_uri_path(file.path());
    for (std::string const& local_path : {file.path(), file_uri}) {
      kx::OpenOptions bad_hint;
      bad_hint.open_hint = kx::OpenHint::PARQUET_FOOTER_PROBE;
      EXPECT_THROW((void)context.open(local_path, bad_hint), std::invalid_argument) << local_path;

      kx::OpenOptions bad_size;
      bad_size.known_size = 4096;
      EXPECT_THROW((void)context.open(local_path, bad_size), std::invalid_argument) << local_path;

      kx::OpenOptions bad_etag;
      bad_etag.etag = "\"abc\"";
      EXPECT_THROW((void)context.open(local_path, bad_etag), std::invalid_argument) << local_path;

      kx::OpenOptions bad_headers;
      bad_headers.headers.push_back(kx::HttpHeader{"X-Tenant", "t1"});
      EXPECT_THROW((void)context.open(local_path, bad_headers), std::invalid_argument)
        << local_path;
    }
  }

  auto const object = context.open(file.path());
  kx::WriteSlice const ws{{0, 4096}, buf.data()};
  std::array<kx::WriteSlice, 1> const ws_span{ws};
  EXPECT_THROW((void)context.write(object, ws), kx::NotImplementedError);
  EXPECT_THROW((void)context.write(object, ws_span), kx::NotImplementedError);
  EXPECT_THROW((void)context.flush(object), kx::NotImplementedError);

  kx::ReadSlice const dev_slice{{0, 4096}, nullptr, {}, buf.data()};
  std::array<kx::ReadSlice, 1> const dev_span{dev_slice};
  kx::ReadOptions dev_opts;
  dev_opts.device_id = 0;
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.read(object, dev_slice, dev_opts); }, std::errc::not_supported));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.batch_read(object, dev_span, dev_opts); }, std::errc::not_supported));
  EXPECT_TRUE(buf.all(0xEE));
}

TEST_F(IoContextTest, options_are_checked_before_the_transport_starts)
{
  EXPECT_EQ(kx::HostStagingOptions{}.budget_bytes, 0);
  kx::IoContextOptions none;
  none.io_uring.num_reactors = 0;
  EXPECT_THROW(kx::IoContext{none}, std::invalid_argument);
  kx::IoContextOptions odd_block;
  odd_block.host_staging.budget_bytes = std::size_t{64} << 20;
  odd_block.host_staging.block_bytes  = 1000;
  EXPECT_THROW(kx::IoContext{odd_block}, std::invalid_argument);
  kx::IoContextOptions tiny_budget;
  tiny_budget.host_staging.budget_bytes = 4096;
  tiny_budget.host_staging.block_bytes  = 8192;
  EXPECT_THROW(kx::IoContext{tiny_budget}, std::invalid_argument);
  kx::IoContextOptions valid_budget;
  valid_budget.io_uring.num_reactors     = 2;
  valid_budget.host_staging.budget_bytes = std::size_t{2} << 20;
  valid_budget.host_staging.block_bytes  = std::size_t{1} << 20;
  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(valid_budget), std::size_t{4} << 20);
  kx::IoContextOptions groups;
  groups.reactor_groups.push_back(kx::ReactorGroup{0});
  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(groups), 0U);
  {
    kx::IoContext grouped_host_only{groups};
    EXPECT_EQ(grouped_host_only.host_staging_bytes(), 0U);
  }
  kx::IoContextOptions blocks;
  std::vector<std::uint8_t> block(4096);
  blocks.host_staging.blocks.push_back(block.data());
  // Fewer blocks than reactors (1 < 4) is rejected before touching CUDA.
  EXPECT_THROW(kx::IoContext{blocks}, std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(blocks), std::invalid_argument);
  kx::IoContextOptions top_level_blocks_with_groups = blocks;
  top_level_blocks_with_groups.reactor_groups.push_back(kx::ReactorGroup{0});
  EXPECT_THROW(kx::IoContext{top_level_blocks_with_groups}, std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(top_level_blocks_with_groups),
               std::invalid_argument);
  kx::IoContextOptions blocks_bad_align     = blocks;
  blocks_bad_align.host_staging.block_bytes = 1000;
  EXPECT_THROW(kx::IoContext{blocks_bad_align}, std::invalid_argument);
  kx::IoContextOptions budget_and_blocks      = blocks;
  budget_and_blocks.host_staging.budget_bytes = std::size_t{64} << 20;
  EXPECT_THROW(kx::IoContext{budget_and_blocks}, std::invalid_argument);
  kx::IoContextOptions budget_and_owner;
  budget_and_owner.host_staging.budget_bytes = std::size_t{64} << 20;
  budget_and_owner.host_staging.blocks_owner = std::make_shared<int>(1);
  EXPECT_THROW(kx::IoContext{budget_and_owner}, std::invalid_argument);
  kx::IoContextOptions group_conflict;
  kx::ReactorGroup conflicting_group{0};
  conflicting_group.host_staging               = kx::HostStagingOptions{};
  conflicting_group.host_staging->budget_bytes = std::size_t{64} << 20;
  conflicting_group.host_staging->blocks.push_back(block.data());
  group_conflict.reactor_groups.push_back(std::move(conflicting_group));
  EXPECT_THROW(kx::IoContext{group_conflict}, std::invalid_argument);
  kx::IoContextOptions blocks_owner_only;
  blocks_owner_only.host_staging.blocks_owner = std::make_shared<int>(1);
  EXPECT_THROW(kx::IoContext{blocks_owner_only}, std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(blocks_owner_only),
               std::invalid_argument);
  kx::IoContextOptions posix_zero_reactors;
  posix_zero_reactors.transport             = kx::TransportPolicy::POSIX_LIBCURL;
  posix_zero_reactors.io_uring.num_reactors = 0;
  EXPECT_THROW(kx::IoContext{posix_zero_reactors}, kx::NotImplementedError);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(posix_zero_reactors),
               kx::NotImplementedError);
  kx::IoContextOptions bad_transport;
  bad_transport.transport = static_cast<kx::TransportPolicy>(99);
  EXPECT_THROW(kx::IoContext{bad_transport}, std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(bad_transport),
               std::invalid_argument);
  kx::IoContextOptions neg_group_dev;
  neg_group_dev.reactor_groups.push_back(kx::ReactorGroup{});
  EXPECT_THROW(kx::IoContext{neg_group_dev}, std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(neg_group_dev),
               std::invalid_argument);
  kx::IoContextOptions dup_group_dev;
  dup_group_dev.reactor_groups.push_back(kx::ReactorGroup{0});
  dup_group_dev.reactor_groups.push_back(kx::ReactorGroup{0});
  EXPECT_THROW(kx::IoContext{dup_group_dev}, std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(dup_group_dev),
               std::invalid_argument);

  kx::IoContextOptions overflow;
  overflow.reactor_groups                           = {kx::ReactorGroup{0}, kx::ReactorGroup{1}};
  overflow.reactor_groups.front().num_read_reactors = std::numeric_limits<std::size_t>::max();
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(overflow), std::invalid_argument);
  EXPECT_THROW(kx::IoContext{overflow}, std::invalid_argument);

  // Cross-group duplicate or partially overlapping external staging blocks (including different
  // `block_bytes`) are rejected without calling CUDA, whereas adjacent disjoint blocks succeed.
  {
    constexpr std::size_t blk_64k  = 64UL << 10;
    constexpr std::size_t blk_128k = 128UL << 10;
    AlignedBuffer slab{blk_128k + blk_64k};

    auto make_two_groups = [](std::size_t b0, void* p0, std::size_t b1, void* p1) {
      kx::IoContextOptions opts;
      kx::ReactorGroup g0{0};
      g0.host_staging              = kx::HostStagingOptions{};
      g0.host_staging->block_bytes = b0;
      g0.host_staging->blocks      = {p0};
      kx::ReactorGroup g1{1};
      g1.host_staging              = kx::HostStagingOptions{};
      g1.host_staging->block_bytes = b1;
      g1.host_staging->blocks      = {p1};
      opts.reactor_groups          = {std::move(g0), std::move(g1)};
      return opts;
    };

    // Duplicate pointer across two groups.
    auto const dup_opts = make_two_groups(blk_64k, slab.data(), blk_64k, slab.data());
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(dup_opts), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{dup_opts}, std::invalid_argument);

    // Partial overlap with different block sizes: [0, 128 KiB) vs [64 KiB, 128 KiB) and reverse.
    auto const overlap_a = make_two_groups(blk_128k, slab.data(), blk_64k, slab.data() + blk_64k);
    auto const overlap_b = make_two_groups(blk_64k, slab.data() + blk_64k, blk_128k, slab.data());
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(overlap_a), std::invalid_argument);
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(overlap_b), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{overlap_a}, std::invalid_argument);
    EXPECT_THROW(kx::IoContext{overlap_b}, std::invalid_argument);

    // Adjacent non-overlapping intervals with different block sizes: [0, 128 KiB) and [128 KiB,
    // 192 KiB).
    auto const disjoint = make_two_groups(blk_128k, slab.data(), blk_64k, slab.data() + blk_128k);
    EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(disjoint), blk_128k + blk_64k);
  }
}

// -------------------------------------------------------------------------------------------------
// Transport selection

TEST_F(IoContextTest, default_context_prefers_and_uses_io_uring)
{
  kx::IoContext context;
  EXPECT_EQ(context.transport(), kx::TransportKind::IO_URING);
  EXPECT_EQ(context.host_staging_bytes(), 0U);
  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(kx::IoContextOptions{}), 0U);
  kx::IoContextOptions only;
  only.transport = kx::TransportPolicy::IO_URING;
  kx::IoContext io_uring{only};
  EXPECT_EQ(io_uring.transport(), kx::TransportKind::IO_URING);
}

// The refusal tests do not skip: they forbid io_uring themselves, in a child process, before
// anything in it probed.

TEST(IoContextTransportTest, io_uring_and_prefer_io_uring_preserve_probe_errors)
{
#ifndef KVIKIO_IO_URING_FOUND
  GTEST_SKIP() << "KvikIO was built without io_uring";
#endif
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) GTEST_SKIP() << "cannot install a seccomp filter";
    EXPECT_EQ(status, 0);
    return;
  }
  // Inject EMFILE only for the probe so the exception runtime can still open descriptors.
  // The next filter changes the error; a transient result must not mask it.
  if (!kvikio::test::deny_io_uring_setup(EMFILE)) { std::_Exit(kvikio::test::child_skipped); }
  EXPECT_TRUE(kvikio::test::throws_system_error([] { (void)kx::IoContext{}; },
                                                std::errc::too_many_files_open));
  ASSERT_TRUE(kvikio::test::deny_io_uring_setup(EPERM));
  for (auto const selection :
       {kx::TransportPolicy::IO_URING, kx::TransportPolicy::PREFER_IO_URING}) {
    kx::IoContextOptions options;
    options.transport = selection;
    try {
      kx::IoContext context{options};
      ADD_FAILURE() << "the context was constructed";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::operation_not_permitted) << e.what();
      EXPECT_NE(std::string_view{e.what()}.find("seccomp"), std::string_view::npos) << e.what();
    }
  }
}

TEST_F(IoContextTest, io_uring_enter_denial_fails_construction_for_both_policies)
{
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) GTEST_SKIP() << "cannot install a seccomp filter";
    EXPECT_EQ(status, 0);
    return;
  }
  if (!kvikio::test::deny_io_uring_enter(EPERM)) { std::_Exit(kvikio::test::child_skipped); }
  auto const before = kvikio::test::baseline_thread_count();
  for (auto const selection :
       {kx::TransportPolicy::IO_URING, kx::TransportPolicy::PREFER_IO_URING}) {
    kx::IoContextOptions options;
    options.transport = selection;
    try {
      kx::IoContext context{options};
      ADD_FAILURE() << "the context was constructed despite io_uring_enter EPERM";
    } catch (std::system_error const& e) {
      EXPECT_EQ(e.code(), std::errc::operation_not_permitted) << e.what();
      EXPECT_NE(std::string_view{e.what()}.find("io_uring_enter failed"), std::string_view::npos)
        << e.what();
      EXPECT_NE(std::string_view{e.what()}.find("seccomp"), std::string_view::npos) << e.what();
    }
  }
  EXPECT_TRUE(kvikio::test::wait_for_thread_count(before))
    << "observed " << kvikio::test::thread_count() << ", expected " << before;
}

TEST_F(IoContextTest, thread_local_probe_failure_does_not_poison_permitted_threads)
{
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) GTEST_SKIP() << "cannot install a seccomp filter";
    EXPECT_EQ(status, 0);
    return;
  }
  bool skipped = false;
  bool denied  = false;
  std::thread restricted([&] {
    if (!kvikio::test::deny_io_uring_setup(EPERM)) {
      skipped = true;
      return;
    }
    denied = kvikio::test::throws_system_error([] { (void)kx::IoContext{}; },
                                               std::errc::operation_not_permitted);
  });
  restricted.join();
  if (skipped) { std::_Exit(kvikio::test::child_skipped); }
  ASSERT_TRUE(denied);

  constexpr std::size_t block = 4096;
  PatternFile const file{block};
  AlignedBuffer buffer{block, 0xEE};
  kx::IoContext context;
  EXPECT_EQ(context.transport(), kx::TransportKind::IO_URING);
  auto const object = context.open(file.path());
  auto const result = kvikio::test::wait_for(context.read(object, {{0, block}, buffer.data()}));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_EQ(*result.value, block);
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, block));
}

TEST(IoContextTransportTest, posix_libcurl_is_not_implemented_and_never_probes_io_uring)
{
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) GTEST_SKIP() << "cannot install a seccomp filter";
    EXPECT_EQ(status, 0);  // a probe would have killed the child with SIGSYS
    return;
  }
  if (!kvikio::test::deny_io_uring_setup(EPERM, /*kill=*/true)) {
    std::_Exit(kvikio::test::child_skipped);
  }
  kx::IoContextOptions options;
  options.transport = kx::TransportPolicy::POSIX_LIBCURL;
  EXPECT_THROW(kx::IoContext{options}, kx::NotImplementedError);
}

// -------------------------------------------------------------------------------------------------
// Schedulers

TEST_F(IoContextTest, io_uring_reads_complete_while_the_scheduler_never_runs)
{
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
  stdexec::run_loop paused;  // never run
  kx::IoContextOptions options;
  options.scheduler = stdexec::task_scheduler{paused.get_scheduler()};
  kx::IoContext context{options};
  auto const object = context.open(file.path());
  kx::ReadOptions request;
  request.scheduler = stdexec::task_scheduler{paused.get_scheduler()};
  auto const result =
    kvikio::test::wait_for(context.read(object, {{0, 65536}, buffer.data()}, request));
  ASSERT_TRUE(result.succeeded()) << result.what();
  EXPECT_TRUE(holds_pattern(buffer.data(), 0, 65536));
}

TEST_F(IoContextTest, io_uring_alone_creates_no_default_scheduler_threads)
{
  if (!kvikio::test::in_child_process()) {
    EXPECT_EQ(kvikio::test::run_current_test_in_child(), 0);
    return;
  }
  PatternFile const file{65536};
  AlignedBuffer buffer{65536};
  auto const before = kvikio::test::baseline_thread_count();
  {
    kx::IoContext context;
    EXPECT_EQ(kvikio::test::thread_count(), before + kx::IoUringOptions{}.num_reactors);
    auto const object = context.open(file.path());
    ASSERT_TRUE(
      kvikio::test::wait_for(context.read(object, {{0, 65536}, buffer.data()})).succeeded());
    EXPECT_EQ(kvikio::test::thread_count(), before + kx::IoUringOptions{}.num_reactors);
  }
  EXPECT_TRUE(kvikio::test::wait_for_thread_count(before))
    << "observed " << kvikio::test::thread_count() << ", expected " << before;
}

// -------------------------------------------------------------------------------------------------
// Borrowed-descriptor compile-time checks, zero-byte slices, self-destroying receivers & fairness

namespace {

template <class Range>
concept CanBatchRead = requires(kx::IoContext & ctx, kx::IoObject const& obj, Range&& r)
{
  ctx.batch_read(obj, std::forward<Range>(r));
};

template <class Arg>
concept CanWrite = requires(kx::IoContext & ctx, kx::IoObject const& obj, Arg&& arg)
{
  ctx.write(obj, std::forward<Arg>(arg));
};

static_assert(CanBatchRead<std::vector<kx::ReadSlice>&>);
static_assert(CanBatchRead<std::vector<kx::ReadSlice> const&>);
static_assert(CanBatchRead<std::array<kx::ReadSlice, 2>&>);
static_assert(CanBatchRead<std::span<kx::ReadSlice const>>);
static_assert(CanBatchRead<std::span<kx::ReadSlice>>);
static_assert(!CanBatchRead<std::vector<kx::ReadSlice>>);
static_assert(!CanBatchRead<std::vector<kx::ReadSlice>&&>);
static_assert(!CanBatchRead<std::array<kx::ReadSlice, 2>>);

static_assert(CanWrite<kx::WriteSlice>);
static_assert(CanWrite<kx::WriteSlice const&>);
static_assert(CanWrite<std::vector<kx::WriteSlice>&>);
static_assert(CanWrite<std::vector<kx::WriteSlice> const&>);
static_assert(CanWrite<std::span<kx::WriteSlice const>>);
static_assert(!CanWrite<std::vector<kx::WriteSlice>>);
static_assert(!CanWrite<std::vector<kx::WriteSlice>&&>);
static_assert(!CanWrite<std::array<kx::WriteSlice, 2>>);

}  // namespace

TEST_F(IoContextTest, batch_read_handles_leading_trailing_and_interleaved_zero_byte_slices)
{
  constexpr std::size_t piece = 4096;
  PatternFile const file{4 * piece};
  AlignedBuffer buf_a{piece};
  AlignedBuffer buf_b{piece};

  kx::IoContextOptions options;
  options.io_uring.num_reactors = 4;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  // 1. Trailing zero-byte slice on a single non-empty slice (must not create a 0-credit node).
  {
    std::vector<kx::ReadSlice> slices{
      kx::ReadSlice{{0, piece}, buf_a.data(), {}, {}, 10},
      kx::ReadSlice{{piece, 0}, nullptr, {}, {}, 11},
    };
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, piece);
    EXPECT_TRUE(holds_pattern(buf_a.data(), 0, piece));
  }

  // 2. Leading, interleaved, and trailing zero-byte slices split across 2 reactors.
  {
    std::fill_n(buf_a.data(), piece, static_cast<std::uint8_t>(0xEE));
    std::fill_n(buf_b.data(), piece, static_cast<std::uint8_t>(0xEE));
    std::vector<kx::ReadSlice> slices{
      kx::ReadSlice{{0, 0}, nullptr, {}, {}, 1},
      kx::ReadSlice{{piece, piece}, buf_a.data(), {}, {}, 2},
      kx::ReadSlice{{2 * piece, 0}, nullptr, {}, {}, 3},
      kx::ReadSlice{{3 * piece, piece}, buf_b.data(), {}, {}, 4},
      kx::ReadSlice{{4 * piece, 0}, nullptr, {}, {}, 5},
    };
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, 2 * piece);
    EXPECT_TRUE(holds_pattern(buf_a.data(), piece, piece));
    EXPECT_TRUE(holds_pattern(buf_b.data(), 3 * piece, piece));
  }

  // 3. All zero-byte slices succeed with 0.
  {
    std::vector<kx::ReadSlice> slices{
      kx::ReadSlice{{0, 0}, nullptr},
      kx::ReadSlice{{4 * piece, 0}, nullptr},
    };
    auto const result = kvikio::test::wait_for(context.batch_read(object, slices));
    ASSERT_TRUE(result.succeeded()) << result.what();
    EXPECT_EQ(*result.value, 0);
  }
}

TEST_F(IoContextTest, self_destroying_operation_in_completion_callback_is_safe_under_stop_races)
{
  constexpr std::size_t piece = 4096;
  PatternFile const file{8 * piece};
  kx::IoContext context;
  auto const object = context.open(file.path());

  struct Runner {
    static void run_round(kx::IoContext& ctx, kx::IoObject const& obj, bool race_stop)
    {
      struct Job {
        struct Receiver {
          using receiver_concept = stdexec::receiver_t;
          Job* self;
          stdexec::inplace_stop_token token;
          struct Env {
            stdexec::inplace_stop_token stop_token;
            [[nodiscard]] stdexec::inplace_stop_token query(
              stdexec::get_stop_token_t) const noexcept
            {
              return stop_token;
            }
          };
          [[nodiscard]] Env get_env() const noexcept { return Env{token}; }
          void set_value(std::size_t) && noexcept { self->destroy_and_signal(1); }
          void set_error(std::exception_ptr) && noexcept { self->destroy_and_signal(2); }
          void set_stopped() && noexcept { self->destroy_and_signal(3); }
        };

        AlignedBuffer buffer{8 * piece};
        std::vector<kx::ReadSlice> slices;
        std::atomic<int>* flag;
        std::atomic<int>* call_count;
        // Declared after `slices` so `op` (and its inline `ReadOp`) destroys before `slices`.
        std::optional<stdexec::connect_result_t<kx::BytesSender, Receiver>> op;

        void destroy_and_signal(int code) noexcept
        {
          auto* const out   = flag;
          auto* const count = call_count;
          delete this;
          count->fetch_add(1, std::memory_order_relaxed);
          out->store(code, std::memory_order_release);
        }
      };

      std::atomic<int> done{0};
      std::atomic<int> calls{0};
      stdexec::inplace_stop_source stop_source;
      auto job        = std::make_unique<Job>();
      job->flag       = &done;
      job->call_count = &calls;
      for (std::size_t i = 0; i < 8; ++i) {
        job->slices.push_back(kx::ReadSlice{{i * piece, piece}, job->buffer.data() + i * piece});
      }
      auto sender = ctx.batch_read(obj, job->slices);
      struct InPlace {
        kx::BytesSender sender;
        Job::Receiver receiver;
        operator stdexec::connect_result_t<kx::BytesSender, Job::Receiver>() &&
        {
          return stdexec::connect(std::move(sender), std::move(receiver));
        }
      };
      job->op.emplace(
        InPlace{std::move(sender), Job::Receiver{job.get(), stop_source.get_token()}});
      auto* const started_job = job.release();
      stdexec::start(*started_job->op);
      if (race_stop) { stop_source.request_stop(); }
      // Wait unconditionally so `done`, `calls`, and `stop_source` always outlive
      // `Job::destroy_and_signal`; permanent hangs are bounded by CTest's `TIMEOUT 120`.
      bool timed_out      = false;
      auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
      int outcome         = 0;
      while ((outcome = done.load(std::memory_order_acquire)) == 0) {
        if (!timed_out && std::chrono::steady_clock::now() >= deadline) { timed_out = true; }
        if (timed_out) {
          std::this_thread::sleep_for(std::chrono::milliseconds{1});
        } else {
          std::this_thread::yield();
        }
      }
      EXPECT_EQ(calls.load(std::memory_order_relaxed), 1);
      EXPECT_FALSE(timed_out);
      EXPECT_TRUE(outcome == 1 || (race_stop && outcome == 3));
    }
  };

  for (int i = 0; i < 64; ++i) {
    Runner::run_round(context, object, (i % 2) == 1);
  }
}

TEST_F(IoContextTest, read_options_validate_priority_direct_io_and_gds_policies)
{
  PatternFile const file{4096};
  AlignedBuffer buf{4096};
  kx::IoContext context;
  auto const object = context.open(file.path());
  std::array<kx::ReadSlice, 1> const slices{kx::ReadSlice{{0, 4096}, buf.data()}};

  kx::ReadOptions bad_priority;
  bad_priority.priority = static_cast<kx::IoPriority>(99);
  EXPECT_THROW((void)context.read(object, slices[0], bad_priority), std::invalid_argument);
  EXPECT_THROW((void)context.batch_read(object, slices, bad_priority), std::invalid_argument);

  kx::ReadOptions gds_require;
  gds_require.gds = kx::GdsPolicy::REQUIRE;
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.read(object, slices[0], gds_require); }, std::errc::not_supported));
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.batch_read(object, slices, gds_require); }, std::errc::not_supported));

  kx::ReadOptions gds_prefer;
  gds_prefer.gds = kx::GdsPolicy::PREFER;
  ASSERT_TRUE(kvikio::test::wait_for(context.read(object, slices[0], gds_prefer)).succeeded());

  for (auto const policy :
       {kx::DirectIoPolicy::BUFFERED, kx::DirectIoPolicy::PREFER, kx::DirectIoPolicy::REQUIRE}) {
    kx::ReadOptions opts;
    opts.direct_io = policy;
    EXPECT_THROW((void)context.read(object, slices[0], opts), kx::NotImplementedError);
    EXPECT_THROW((void)context.batch_read(object, slices, opts), kx::NotImplementedError);
  }

  kx::ReadOptions bad_direct;
  bad_direct.direct_io = static_cast<kx::DirectIoPolicy>(99);
  EXPECT_THROW((void)context.read(object, slices[0], bad_direct), std::invalid_argument);

  kx::ReadOptions bad_gds;
  bad_gds.gds = static_cast<kx::GdsPolicy>(99);
  EXPECT_THROW((void)context.read(object, slices[0], bad_gds), std::invalid_argument);
}

TEST_F(IoContextTest,
       single_read_rejects_scatter_host_chunks_and_validates_device_range_and_capacity)
{
  PatternFile const file{8192 + 123};
  AlignedBuffer buf{3 * 4096};
  kx::IoContext context;
  auto const object = context.open(file.path());

  // 1. Single-slice read() rejects scatter host_chunks so callers never risk dangling spans.
  std::array<kx::HostChunk, 2> const scatter{
    kx::HostChunk{{0, 4096}, buf.data(), 0, 4096},
    kx::HostChunk{{4096, 4096}, buf.data() + 4096, 1, 4096},
  };
  EXPECT_THROW((void)context.read(object, kx::ReadSlice{{0, 8192}, nullptr, scatter}),
               std::invalid_argument);

  // 2. HostChunk::capacity smaller than range.size is rejected; valid EOF capacity succeeds.
  std::array<kx::HostChunk, 1> const bad_cap{kx::HostChunk{{0, 4096}, buf.data(), 0, 1024}};
  std::array<kx::ReadSlice, 1> const bad_cap_slices{kx::ReadSlice{{0, 4096}, nullptr, bad_cap}};
  EXPECT_THROW((void)context.batch_read(object, bad_cap_slices), std::invalid_argument);

  std::array<kx::HostChunk, 3> const eof_chunks{
    kx::HostChunk{{0, 4096}, buf.data(), 10, 4096},
    kx::HostChunk{{4096, 4096}, buf.data() + 4096, 11, 4096},
    kx::HostChunk{{8192, 123}, buf.data() + 8192, 12, 4096},
  };
  std::array<kx::ReadSlice, 1> const eof_slices{
    kx::ReadSlice{{0, 8192 + 123}, nullptr, eof_chunks}};
  ChunkCollector collector;
  auto const eof_res =
    kvikio::test::wait_for(context.batch_read(object, eof_slices, {}, collector.callback()));
  ASSERT_TRUE(eof_res.succeeded()) << eof_res.what();
  EXPECT_EQ(*eof_res.value, 8192 + 123);
  EXPECT_TRUE(holds_pattern(buf.data(), 0, 8192 + 123));
  ASSERT_EQ(collector.seen.size(), 3);
  EXPECT_EQ(collector.seen.at(12).range, (kx::ByteRange{8192, 123}));

  // 3. ReadSlice::device_range validation (host cache fill + subrange device copy shape).
  kx::ReadSlice no_dev{{0, 4096}, buf.data()};
  no_dev.device_range = kx::ByteRange{100, 50};
  EXPECT_THROW((void)context.read(object, no_dev), std::invalid_argument);

  kx::ReadSlice no_host{{0, 4096}, nullptr, {}, buf.data()};
  no_host.device_range = kx::ByteRange{100, 50};
  EXPECT_THROW((void)context.read(object, no_host), std::invalid_argument);

  kx::ReadSlice out_of_bounds{{100, 500}, buf.data(), {}, buf.data()};
  out_of_bounds.device_range = kx::ByteRange{50, 100};
  EXPECT_THROW((void)context.read(object, out_of_bounds), std::invalid_argument);
  out_of_bounds.device_range = kx::ByteRange{200, 500};
  EXPECT_THROW((void)context.read(object, out_of_bounds), std::invalid_argument);
  out_of_bounds.device_range = kx::ByteRange{200, 0};
  EXPECT_THROW((void)context.read(object, out_of_bounds), std::invalid_argument);

  // Conflicting host targets fail with invalid_argument even when device_buffer is set.
  kx::ReadSlice both_host_and_dev{{0, 8192}, buf.data(), scatter, buf.data()};
  std::array<kx::ReadSlice, 1> const conflict_slices{both_host_and_dev};
  EXPECT_THROW((void)context.batch_read(object, conflict_slices), std::invalid_argument);

  // Valid subrange with device_buffer on a host-only context synchronously fails with ENOTSUP.
  kx::ReadSlice valid_subrange{
    {0, 8192}, nullptr, scatter, buf.data(), 99, kx::ByteRange{4100, 500}};
  std::array<kx::ReadSlice, 1> const dev_slices{valid_subrange};
  EXPECT_TRUE(kvikio::test::throws_system_error(
    [&] { (void)context.batch_read(object, dev_slices); }, std::errc::not_supported));
}

TEST_F(IoContextTest, concurrent_stop_token_and_start_never_hangs)
{
  // Stress the ReadOp `start_bytes()` / `request_stop()` Dekker pair across 64 zero-sleep rounds.
  constexpr std::size_t bytes = 4096;
  PatternFile const file{bytes};
  AlignedBuffer buf{bytes};
  kx::IoContextOptions options;
  options.io_uring.num_reactors = 1;
  kx::IoContext context{options};
  auto const object = context.open(file.path());

  for (int round = 0; round < 64; ++round) {
    stdexec::inplace_stop_source stop_source;
    std::atomic<int> outcome{0};
    std::atomic<int> calls{0};
    struct Recv {
      using receiver_concept = stdexec::receiver_t;
      stdexec::inplace_stop_token token;
      std::atomic<int>* out;
      std::atomic<int>* count;
      auto get_env() const noexcept { return stdexec::prop{stdexec::get_stop_token, token}; }
      void set_value(std::size_t) && noexcept
      {
        count->fetch_add(1, std::memory_order_relaxed);
        out->store(1, std::memory_order_release);
      }
      void set_error(std::exception_ptr) && noexcept
      {
        count->fetch_add(1, std::memory_order_relaxed);
        out->store(2, std::memory_order_release);
      }
      void set_stopped() && noexcept
      {
        count->fetch_add(1, std::memory_order_relaxed);
        out->store(3, std::memory_order_release);
      }
    };
    auto op = stdexec::connect(context.read(object, {{0, bytes}, buf.data()}),
                               Recv{stop_source.get_token(), &outcome, &calls});
    std::atomic<bool> go{false};
    std::thread stopper([&] {
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      stop_source.request_stop();
    });
    go.store(true, std::memory_order_release);
    stdexec::start(op);
    stopper.join();
    // Wait until completion before destroying stack `op` / `outcome` / `stop_source`; permanent
    // hangs are bounded by CTest's `TIMEOUT 120`.
    bool const in_time = eventually([&] { return outcome.load(std::memory_order_acquire) != 0; });
    while (outcome.load(std::memory_order_acquire) == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    int const result = outcome.load(std::memory_order_acquire);
    EXPECT_EQ(calls.load(std::memory_order_relaxed), 1) << "round " << round;
    EXPECT_TRUE(result == 1 || result == 3);
    ASSERT_TRUE(in_time) << "round " << round;
  }
}

TEST_F(IoContextTest, direct_read_completes_while_page_cache_hits_continue)
{
  constexpr std::size_t direct_bytes = 64 * 1024;
  PatternFile const cached_file{8192};
  PatternFile const direct_file{direct_bytes};
  {
    // tmpfs can accept O_DIRECT even though reads are served from memory.
    auto const path = direct_file.path();
    struct statfs fs{};
    ASSERT_EQ(::statfs(path.c_str(), &fs), 0);
    if (fs.f_type == TMPFS_MAGIC || fs.f_type == RAMFS_MAGIC) {
      GTEST_SKIP() << "Temporary filesystem has no backing block device";
    }
    int const dio_fd = ::open(path.c_str(), O_RDWR | O_DIRECT | O_CLOEXEC);
    if (dio_fd < 0) {
      int const error = errno;
      ASSERT_TRUE(error == EINVAL || error == EOPNOTSUPP) << std::generic_category().message(error);
      GTEST_SKIP() << "O_DIRECT is unavailable on temporary filesystem: "
                   << std::generic_category().message(error);
    }
    int const sync_result = ::fsync(dio_fd);
    ::close(dio_fd);
    ASSERT_EQ(sync_result, 0);
  }
  AlignedBuffer cached_buf{4096};
  AlignedBuffer direct_buf{direct_bytes};

  kx::IoContextOptions options;
  options.io_uring.num_reactors    = 1;
  options.io_uring.use_direct_io   = true;
  options.io_uring.slices_per_pass = 4;
  kx::IoContext context{options};
  auto const cached_obj = context.open(cached_file.path());
  auto const direct_obj = context.open(direct_file.path());

  // Warm the page cache with an unaligned buffered read so subsequent unaligned reads hit the
  // cache and complete inline on the ring.
  kx::ReadSlice const warm_slice{{1, 64}, cached_buf.data() + 1};
  ASSERT_TRUE(kvikio::test::wait_for(context.read(cached_obj, warm_slice)).succeeded());

  std::atomic<bool> stop_cache{false};
  std::atomic<int> active_cache{0};
  std::atomic<std::uint64_t> cache_hits{0};

  struct CacheStream {
    kx::IoContext* ctx{nullptr};
    kx::IoObject const* obj{nullptr};
    std::uint8_t* dst{nullptr};
    std::atomic<bool>* stop{nullptr};
    std::atomic<int>* active{nullptr};
    std::atomic<std::uint64_t>* hits{nullptr};

    struct Recv {
      using receiver_concept = stdexec::receiver_t;
      CacheStream* stream;
      int idx;

      void set_value(std::size_t) && noexcept
      {
        stream->hits->fetch_add(1, std::memory_order_relaxed);
        if (!stream->stop->load(std::memory_order_acquire)) {
          stream->launch(1 - idx);
          return;
        }
        stream->active->fetch_sub(1, std::memory_order_release);
      }
      void set_error(std::exception_ptr) && noexcept
      {
        stream->active->fetch_sub(1, std::memory_order_release);
      }
      void set_stopped() && noexcept { stream->active->fetch_sub(1, std::memory_order_release); }
    };

    using Op = stdexec::connect_result_t<kx::BytesSender, Recv>;
    struct InPlace {
      kx::BytesSender sender;
      Recv recv;
      operator Op() && { return stdexec::connect(std::move(sender), std::move(recv)); }
    };
    std::array<std::optional<Op>, 2> ops;

    void launch(int idx) noexcept
    {
      try {
        ops[static_cast<std::size_t>(idx)].emplace(
          InPlace{ctx->read(*obj, kx::ReadSlice{{1, 64}, dst}), Recv{this, idx}});
        stdexec::start(*ops[static_cast<std::size_t>(idx)]);
      } catch (...) {
        active->fetch_sub(1, std::memory_order_release);
      }
    }
  };

  std::array<CacheStream, 2> streams;
  for (std::size_t i = 0; i < streams.size(); ++i) {
    streams[i].ctx    = &context;
    streams[i].obj    = &cached_obj;
    streams[i].dst    = cached_buf.data() + 1 + i * 128;
    streams[i].stop   = &stop_cache;
    streams[i].active = &active_cache;
    streams[i].hits   = &cache_hits;
  }

  // Always drain the cache stream before tearing down stack objects.
  struct StreamGuard {
    std::atomic<bool>& stop;
    std::atomic<int>& active;
    ~StreamGuard() noexcept
    {
      stop.store(true, std::memory_order_release);
      while (active.load(std::memory_order_acquire) != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
    }
  } const stop_streams{stop_cache, active_cache};

  active_cache.store(static_cast<int>(streams.size()), std::memory_order_release);
  for (auto& stream : streams) {
    stream.launch(0);
  }
  ASSERT_TRUE(eventually([&] { return cache_hits.load(std::memory_order_relaxed) >= 64; }));

  std::atomic<int> direct_state{0};
  std::atomic<std::size_t> direct_read_bytes{0};
  struct DirectRecv {
    using receiver_concept = stdexec::receiver_t;
    std::atomic<int>* state;
    std::atomic<std::size_t>* bytes;
    void set_value(std::size_t n) && noexcept
    {
      bytes->store(n, std::memory_order_relaxed);
      state->store(1, std::memory_order_release);
    }
    void set_error(std::exception_ptr) && noexcept { state->store(2, std::memory_order_release); }
    void set_stopped() && noexcept { state->store(3, std::memory_order_release); }
  };

  auto direct_op =
    stdexec::connect(context.read(direct_obj, kx::ReadSlice{{0, direct_bytes}, direct_buf.data()}),
                     DirectRecv{&direct_state, &direct_read_bytes});
  // Keep `direct_op` alive until it settles even if the in-stream wait times out.
  struct DirectGuard {
    std::atomic<bool>& stop;
    std::atomic<int>& state;
    ~DirectGuard() noexcept
    {
      stop.store(true, std::memory_order_release);
      while (state.load(std::memory_order_acquire) == 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
      }
    }
  } const drain_direct{stop_cache, direct_state};

  stdexec::start(direct_op);
  bool const completed_during_stream = eventually(
    [&] { return direct_state.load(std::memory_order_acquire) != 0; }, std::chrono::seconds{5});

  // Stop the cache stream only AFTER measuring whether the O_DIRECT read finished during it.
  EXPECT_EQ(active_cache.load(std::memory_order_acquire), static_cast<int>(streams.size()));
  stop_cache.store(true, std::memory_order_release);
  ASSERT_TRUE(eventually([&] { return direct_state.load(std::memory_order_acquire) != 0; }));
  ASSERT_TRUE(eventually([&] { return active_cache.load(std::memory_order_acquire) == 0; }));

  EXPECT_TRUE(completed_during_stream)
    << "O_DIRECT read starved until the page-cache stream stopped (cache_hits="
    << cache_hits.load(std::memory_order_relaxed) << ")";
  EXPECT_EQ(direct_state.load(std::memory_order_acquire), 1);
  EXPECT_EQ(direct_read_bytes.load(std::memory_order_relaxed), direct_bytes);
  EXPECT_TRUE(holds_pattern(direct_buf.data(), 0, direct_bytes));
}

namespace {

enum class WakeRecovery : std::uint8_t {
  CLOSE,
  REPEAT_CLOSE,
  SUBMIT_AFTER_DENIAL,
  SUBMIT_DURING_DENIAL,
  STOP_DURING_DENIAL
};

template <class Sender, class Receiver>
struct WakeOperation {
  Sender sender;
  Receiver recv;
  operator stdexec::connect_result_t<Sender, Receiver>() &&
  {
    return stdexec::connect(std::move(sender), std::move(recv));
  }
};

void check_wake_recovery(WakeRecovery scenario)
{
  if (!kvikio::test::in_child_process()) {
    kvikio::test::TempDir marker_dir;
    auto const marker_path = marker_dir.path() / "wake_recovery.done";
    // Keep the child's PatternFile under parent cleanup even on _Exit or a timeout.
    auto const status = kvikio::test::run_current_test_in_child(
      {"KVIKIO_WAKE_RECOVERY_MARKER=" + marker_path.string(),
       "TMPDIR=" + marker_dir.path().string()},
      std::chrono::seconds{20});
    if (status == kvikio::test::child_skipped) {
      GTEST_SKIP() << "required seccomp operation unavailable";
    }
    ASSERT_EQ(status, 0);
    std::ifstream in{marker_path};
    ASSERT_TRUE(in.is_open()) << "child exited 0 without writing completion marker";
    std::string const content{std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
    EXPECT_EQ(content, "ok\n");
    return;
  }

  auto const* const marker_env = std::getenv("KVIKIO_WAKE_RECOVERY_MARKER");
  ASSERT_NE(marker_env, nullptr);
  std::filesystem::path const marker_path{marker_env};

  // Conda sysroot kernel headers (Linux 4.18) predate seccomp_unotify (Linux 5.0+); define the
  // stable UAPI constants/structs locally so the test builds on older sysroots too.
#ifndef SECCOMP_GET_NOTIF_SIZES
  constexpr unsigned long seccomp_get_notif_sizes = 3UL;
#else
  constexpr unsigned long seccomp_get_notif_sizes = SECCOMP_GET_NOTIF_SIZES;
#endif
#ifndef SECCOMP_FILTER_FLAG_NEW_LISTENER
  constexpr unsigned long seccomp_filter_flag_new_listener = 1UL << 3;
#else
  constexpr unsigned long seccomp_filter_flag_new_listener = SECCOMP_FILTER_FLAG_NEW_LISTENER;
#endif
#ifndef SECCOMP_RET_USER_NOTIF
  constexpr std::uint32_t seccomp_ret_user_notif = 0x7fc00000U;
#else
  constexpr std::uint32_t seccomp_ret_user_notif = SECCOMP_RET_USER_NOTIF;
#endif
  struct SeccompNotifSizes {
    std::uint16_t seccomp_notif{};
    std::uint16_t seccomp_notif_resp{};
    std::uint16_t seccomp_data{};
  };
  struct SeccompNotif {
    std::uint64_t id{};
    std::uint32_t pid{};
    std::uint32_t flags{};
    seccomp_data data{};
  };
  struct SeccompNotifResp {
    std::uint64_t id{};
    std::int64_t val{};
    std::int32_t error{};
    std::uint32_t flags{};
  };
  constexpr unsigned long seccomp_ioctl_notif_recv = _IOWR('!', 0, SeccompNotif);
  constexpr unsigned long seccomp_ioctl_notif_send = _IOWR('!', 1, SeccompNotifResp);

  auto list_eventfds = []() -> std::vector<int> {
    std::vector<int> fds;
    std::error_code ec;
    for (auto const& entry : std::filesystem::directory_iterator{"/proc/self/fd", ec}) {
      if (ec) break;
      std::error_code link_ec;
      auto const target = std::filesystem::read_symlink(entry.path(), link_ec);
      if (link_ec || target.native() != "anon_inode:[eventfd]") continue;
      auto const name = entry.path().filename().string();
      try {
        std::size_t pos = 0;
        int const fd    = std::stoi(name, &pos);
        if (pos == name.size() && fd >= 0) { fds.push_back(fd); }
      } catch (...) {
      }
    }
    std::sort(fds.begin(), fds.end());
    return fds;
  };

  auto find_new_eventfd = [&](std::vector<int> const& before) -> int {
    auto const after = list_eventfds();
    std::vector<int> added;
    std::set_difference(
      after.begin(), after.end(), before.begin(), before.end(), std::back_inserter(added));
    return added.size() == 1U ? added.front() : -1;
  };

  // Match only 8-byte `write(2)` calls targeting the reactor's `eventfd` (or any fd > 2 if
  // `/proc/self/fd` is unavailable), leaving sanitizer 16-byte pipe probes and stdio intact.
  auto make_eventfd_write_filter = [](int target_fd, std::uint32_t ret_action) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
    constexpr auto fd_hi    = static_cast<std::uint32_t>(offsetof(seccomp_data, args[0]));
    constexpr auto fd_lo    = static_cast<std::uint32_t>(offsetof(seccomp_data, args[0]) + 4U);
    constexpr auto count_hi = static_cast<std::uint32_t>(offsetof(seccomp_data, args[2]));
    constexpr auto count_lo = static_cast<std::uint32_t>(offsetof(seccomp_data, args[2]) + 4U);
#else
    constexpr auto fd_lo    = static_cast<std::uint32_t>(offsetof(seccomp_data, args[0]));
    constexpr auto fd_hi    = static_cast<std::uint32_t>(offsetof(seccomp_data, args[0]) + 4U);
    constexpr auto count_lo = static_cast<std::uint32_t>(offsetof(seccomp_data, args[2]));
    constexpr auto count_hi = static_cast<std::uint32_t>(offsetof(seccomp_data, args[2]) + 4U);
#endif
    sock_filter const fd_check =
      target_fd >= 0 ? sock_filter BPF_JUMP(
                         BPF_JMP | BPF_JEQ | BPF_K, static_cast<std::uint32_t>(target_fd), 0, 5)
                     : sock_filter BPF_JUMP(BPF_JMP | BPF_JGT | BPF_K, 2U, 0, 5);
    return std::array<sock_filter, 12>{{
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, static_cast<std::uint32_t>(offsetof(seccomp_data, nr))),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<std::uint32_t>(SYS_write), 0, 9),
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, fd_hi),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 0U, 0, 7),
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, fd_lo),
      fd_check,
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, count_hi),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 0U, 0, 3),
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, count_lo),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<std::uint32_t>(sizeof(std::uint64_t)), 0, 1),
      BPF_STMT(BPF_RET | BPF_K, ret_action),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    }};
  };

  constexpr std::size_t block = 4096;
  PatternFile const file{block};
  AlignedBuffer warmup_buf{block, 0xCC};
  AlignedBuffer buf1{block, 0xAA};
  AlignedBuffer buf2{block, 0xBB};

  struct TrackedRecv {
    using receiver_concept = stdexec::receiver_t;
    std::atomic<int>* settlements;
    std::atomic<int>* outcome;
    std::atomic<std::size_t>* bytes;
    stdexec::inplace_stop_token token{};
    [[nodiscard]] auto get_env() const noexcept
    {
      return stdexec::prop{stdexec::get_stop_token, token};
    }
    void set_value(std::size_t n = 0) && noexcept
    {
      bytes->store(n, std::memory_order_relaxed);
      settlements->fetch_add(1, std::memory_order_relaxed);
      outcome->store(1, std::memory_order_release);
    }
    void set_error(std::exception_ptr) && noexcept
    {
      settlements->fetch_add(1, std::memory_order_relaxed);
      outcome->store(2, std::memory_order_release);
    }
    void set_stopped() && noexcept
    {
      settlements->fetch_add(1, std::memory_order_relaxed);
      outcome->store(3, std::memory_order_release);
    }
  };
  using Op      = stdexec::connect_result_t<kx::BytesSender, TrackedRecv>;
  using CloseOp = stdexec::connect_result_t<kx::DoneSender, TrackedRecv>;

  bool const repeat_close  = scenario == WakeRecovery::REPEAT_CLOSE;
  bool const cancel        = scenario == WakeRecovery::STOP_DURING_DENIAL;
  bool const pause         = cancel || scenario == WakeRecovery::SUBMIT_DURING_DENIAL;
  auto skip_if_unavailable = [](int error, int unsupported = 0) {
    // EINVAL can mean an invalid BPF program. Only accept it for a capability probe.
    if ((error == ENOSYS || error == unsupported || error == EACCES || error == EPERM) &&
        !::testing::Test::HasFailure()) {
      std::_Exit(kvikio::test::child_skipped);
    }
  };
  SeccompNotifSizes sizes{};
  if (pause && ::syscall(SYS_seccomp, seccomp_get_notif_sizes, 0, &sizes) != 0) {
    int const error = errno;
    skip_if_unavailable(error, EINVAL);
    FAIL() << "SECCOMP_GET_NOTIF_SIZES failed, errno=" << error;
  }

  kx::IoContextOptions options;
  options.io_uring.num_reactors = 1;
  // On assertion failure the context must drain before either operation or its receiver dies.
  stdexec::inplace_stop_source stop_a;
  std::atomic<int> settlements1{0}, settlements2{0};
  std::atomic<int> outcome1{0}, outcome2{0};
  std::atomic<std::size_t> bytes1{0}, bytes2{0};
  std::optional<Op> op1, op2;
  std::optional<CloseOp> close1, close2;
  auto const before_fds = list_eventfds();
  kx::IoContext context{options};
  int const wake_fd = find_new_eventfd(before_fds);
  auto const obj    = context.open(file.path());
  long worker_tid   = -1;
  auto const warmup =
    kvikio::test::wait_for(context.read(obj, kx::ReadSlice{{0, block}, warmup_buf.data()}) |
                           stdexec::then([&](std::size_t n) noexcept {
                             worker_tid = ::syscall(SYS_gettid);
                             return n;
                           }));
  ASSERT_TRUE(warmup.succeeded()) << warmup.what();
  ASSERT_EQ(*warmup.value, block);
  ASSERT_GT(worker_tid, 0);
  auto const syscall_path = "/proc/self/task/" + std::to_string(worker_tid) + "/syscall";
  auto const ppoll_nr     = std::to_string(__NR_ppoll);
#ifdef __NR_ppoll_time64
  auto const ppoll64_nr = std::to_string(__NR_ppoll_time64);
#endif
  auto const is_idle_sleep_syscall = [&](std::string const& nr) {
    if (nr == ppoll_nr) { return true; }
#ifdef __NR_ppoll_time64
    if (nr == ppoll64_nr) { return true; }
#endif
    return false;
  };

  auto filter =
    make_eventfd_write_filter(wake_fd, pause ? seccomp_ret_user_notif : SECCOMP_RET_ERRNO | EPERM);
  sock_fprog prog{static_cast<unsigned short>(filter.size()), filter.data()};
  for (int attempt = 0; attempt < 5; ++attempt) {
    settlements1.store(0);
    outcome1.store(0);
    bytes1.store(0);
    if (repeat_close) {
      close1.emplace(
        WakeOperation{context.close(), TrackedRecv{&settlements1, &outcome1, &bytes1}});
      close2.emplace(
        WakeOperation{context.close(), TrackedRecv{&settlements2, &outcome2, &bytes2}});
    } else {
      op1.emplace(
        WakeOperation{context.read(obj, kx::ReadSlice{{0, block}, buf1.data()}),
                      TrackedRecv{&settlements1, &outcome1, &bytes1, stop_a.get_token()}});
    }
    // A worker preempted between publishing its sleep state and rechecking the queue can
    // drain both requests without a signal. Wait until the idle worker is actually sleeping in
    // ppoll(wake_fd).
    bool can_observe_worker = true;
    ASSERT_TRUE(eventually([&] {
      std::ifstream in{syscall_path};
      std::string nr;
      can_observe_worker = static_cast<bool>(in >> nr);
      return !can_observe_worker || is_idle_sleep_syscall(nr);
    }));
    if (!can_observe_worker) {
      // Restricted procfs. Retain best-effort coverage with the bounded retry below.
      std::this_thread::sleep_for(std::chrono::milliseconds{30 * (attempt + 1)});
    }

    int listener      = -1;
    int install_error = 0;
    std::atomic<bool> ready{false};
    std::thread restricted([&] {
      if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        install_error = errno;
      } else if (pause) {
        listener = static_cast<int>(
          ::syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, seccomp_filter_flag_new_listener, &prog));
        if (listener < 0) install_error = errno;
      } else if (::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) {
        install_error = errno;
      } else if (wake_fd >= 0) {
        // Prove the filter is active without incrementing the counter.
        std::uint64_t const zero = 0;
        if (::write(wake_fd, &zero, sizeof(zero)) != -1 || errno != EPERM) install_error = EIO;
      }
      if (install_error == EINVAL) {
        // Kernels without CONFIG_SECCOMP_FILTER reject even a valid single-instruction filter.
        sock_filter allow = BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
        sock_fprog probe{1, &allow};
        if (::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &probe) != 0) {
          skip_if_unavailable(errno, EINVAL);
        }
      }
      ready.store(true, std::memory_order_release);
      ready.notify_one();
      if (install_error != 0) return;
      if (repeat_close) {
        stdexec::start(*close1);
      } else {
        stdexec::start(*op1);
      }
    });
    ready.wait(false, std::memory_order_acquire);
    struct Cleanup {
      int fd;
      std::thread& thread;
      ~Cleanup() noexcept
      {
        // Closing the listener releases a trapped syscall even on early assertion failure.
        if (fd >= 0) ::close(fd);
        if (thread.joinable()) thread.join();
      }
    } cleanup{listener, restricted};
    if (install_error != 0) {
      skip_if_unavailable(install_error, pause ? EBUSY : 0);
      FAIL() << "installing the write filter failed, errno=" << install_error;
    }

    SeccompNotif req{};
    if (pause) {
      pollfd pfd{listener, POLLIN, 0};
      int rc;
      do {
        rc = ::poll(&pfd, 1, 2000);
      } while (rc < 0 && errno == EINTR);
      ASSERT_GT(rc, 0) << "waiting for write notification";
      if (!(pfd.revents & POLLIN)) {
        // A can skip the write if the worker was still awake.
        ASSERT_NE(pfd.revents & POLLHUP, 0);
        restricted.join();
        ASSERT_TRUE(eventually([&] { return outcome1.load() != 0; }));
        ASSERT_EQ(outcome1.load(), 1);
        ASSERT_EQ(settlements1.load(), 1);
        continue;
      }
      std::vector<std::uint8_t> buffer(std::max<std::size_t>(sizeof(req), sizes.seccomp_notif));
      do {
        std::fill(buffer.begin(), buffer.end(), 0U);
        rc = ::ioctl(listener, seccomp_ioctl_notif_recv, buffer.data());
      } while (rc < 0 && errno == EINTR);
      if (rc < 0) skip_if_unavailable(errno);
      ASSERT_EQ(rc, 0);
      std::memcpy(&req, buffer.data(), sizeof(req));
      ASSERT_EQ(req.data.nr, SYS_write);
      ASSERT_EQ(req.data.args[2], sizeof(std::uint64_t));
      if (wake_fd >= 0) { ASSERT_EQ(req.data.args[0], static_cast<std::uint64_t>(wake_fd)); }
    } else {
      restricted.join();
    }

    // A pending notification orders B before EPERM. Retry if the worker already drained A.
    if (!can_observe_worker) std::this_thread::sleep_for(std::chrono::milliseconds{30});
    bool const caught_on_recheck = outcome1.load() != 0;
    if (repeat_close) { ASSERT_FALSE(caught_on_recheck) << "first close already completed"; }
    if (!caught_on_recheck && scenario != WakeRecovery::CLOSE) {
      if (repeat_close) {
        stdexec::start(*close2);
      } else if (cancel) {
        stop_a.request_stop();
      } else {
        op2.emplace(WakeOperation{context.read(obj, kx::ReadSlice{{0, block}, buf2.data()}),
                                  TrackedRecv{&settlements2, &outcome2, &bytes2}});
        stdexec::start(*op2);
      }
      // No further submission, close or destruction may be needed for progress.
      bool const completed_before_close =
        eventually([&] { return outcome1.load() != 0 && (cancel || outcome2.load() != 0); });
      EXPECT_TRUE(completed_before_close);
    }

    if (pause) {
      SeccompNotifResp resp{};
      resp.id    = req.id;
      resp.error = -EPERM;
      std::vector<std::uint8_t> buffer(
        std::max<std::size_t>(sizeof(resp), sizes.seccomp_notif_resp));
      std::memcpy(buffer.data(), &resp, sizeof(resp));
      int rc;
      do {
        rc = ::ioctl(listener, seccomp_ioctl_notif_send, buffer.data());
      } while (rc < 0 && errno == EINTR);
      if (rc < 0) skip_if_unavailable(errno);
      ASSERT_EQ(rc, 0);
      restricted.join();
    }
    if (caught_on_recheck) {
      ASSERT_EQ(outcome1.load(), 1);
      ASSERT_EQ(settlements1.load(), 1);
      continue;
    }

    if (!repeat_close) { ASSERT_TRUE(kvikio::test::wait_for(context.close()).succeeded()); }
    EXPECT_EQ(settlements1.load(), 1);
    if (repeat_close) {
      EXPECT_EQ(outcome1.load(), 1);
      EXPECT_EQ(settlements2.load(), 1);
      EXPECT_EQ(outcome2.load(), 1);
    } else if (scenario == WakeRecovery::CLOSE) {
      EXPECT_TRUE(outcome1.load() == 1 || outcome1.load() == 3);
    } else if (cancel) {
      EXPECT_EQ(outcome1.load(), 3);
    } else {
      EXPECT_EQ(outcome1.load(), 1);
      EXPECT_EQ(bytes1.load(), block);
      EXPECT_TRUE(holds_pattern(buf1.data(), 0, block));
      EXPECT_EQ(settlements2.load(), 1);
      EXPECT_EQ(outcome2.load(), 1);
      EXPECT_EQ(bytes2.load(), block);
      EXPECT_TRUE(holds_pattern(buf2.data(), 0, block));
    }
    if (!::testing::Test::HasFailure()) {
      std::ofstream out{marker_path};
      out << "ok\n";
    }
    return;
  }
  FAIL() << "worker did not stay idle for the denied write";
}

}  // namespace

TEST_F(IoContextTest, healthy_shutdown_recovers_after_producer_write_denial)
{
  check_wake_recovery(WakeRecovery::CLOSE);
}

TEST_F(IoContextTest, healthy_submit_after_producer_write_denial)
{
  check_wake_recovery(WakeRecovery::SUBMIT_AFTER_DENIAL);
}

TEST_F(IoContextTest, healthy_submit_during_producer_write_denial)
{
  check_wake_recovery(WakeRecovery::SUBMIT_DURING_DENIAL);
}

TEST_F(IoContextTest, request_stop_during_producer_write_denial)
{
  check_wake_recovery(WakeRecovery::STOP_DURING_DENIAL);
}

TEST_F(IoContextTest, repeated_close_after_close_write_denial)
{
  check_wake_recovery(WakeRecovery::REPEAT_CLOSE);
}

TEST_F(IoContextTest, reactor_group_cpu_affinity_respects_inherited_mask_and_rejects_disjoint_sets)
{
  if (!kvikio::test::in_child_process()) {
    auto const status = kvikio::test::run_current_test_in_child();
    if (status == kvikio::test::child_skipped) {
      GTEST_SKIP() << "need at least two allowed CPUs to test CPU affinity clamping";
    }
    EXPECT_EQ(status, 0);
    return;
  }

  cpu_set_t original{};
  CPU_ZERO(&original);
  ASSERT_EQ(::sched_getaffinity(0, sizeof(original), &original), 0);
  std::vector<int> allowed;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(static_cast<std::size_t>(cpu), &original)) { allowed.push_back(cpu); }
  }
  if (allowed.size() < 2) { std::_Exit(kvikio::test::child_skipped); }

  int const kept_cpu    = allowed[0];
  int const blocked_cpu = allowed[1];
  cpu_set_t restricted{};
  CPU_ZERO(&restricted);
  CPU_SET(static_cast<std::size_t>(kept_cpu), &restricted);
  ASSERT_EQ(::sched_setaffinity(0, sizeof(restricted), &restricted), 0);

  // 1. Disjoint ReactorGroup cpus are rejected synchronously at construction.
  {
    kx::IoContextOptions disjoint;
    kx::ReactorGroup group;
    group.device_id         = 0;
    group.cpus              = {blocked_cpu};
    group.num_read_reactors = 2;
    disjoint.reactor_groups.push_back(std::move(group));
    EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(disjoint), std::invalid_argument);
    EXPECT_THROW(kx::IoContext{disjoint}, std::invalid_argument);
  }

  // 2. Overlapping cpus succeed and clamp every reactor worker to the intersection ({kept_cpu}).
  {
    kx::IoContextOptions clamped;
    kx::ReactorGroup group;
    group.device_id         = 0;
    group.cpus              = {blocked_cpu, kept_cpu, kept_cpu};
    group.num_read_reactors = 2;
    clamped.reactor_groups.push_back(std::move(group));

    kx::IoContext context{clamped};
    PatternFile const file{16384};
    auto const object = context.open(file.path());
    AlignedBuffer buf{16384};
    std::array<kx::ReadSlice, 4> const slices{
      kx::ReadSlice{{0, 4096}, buf.data()},
      kx::ReadSlice{{4096, 4096}, buf.data() + 4096},
      kx::ReadSlice{{8192, 4096}, buf.data() + 8192},
      kx::ReadSlice{{12288, 4096}, buf.data() + 12288},
    };
    struct AffinityProbe {
      int expected_cpu{0};
      std::atomic<int> callbacks{0};
      std::atomic<bool> out_of_mask{false};
    } probe{kept_cpu};
    kx::ReadyChunkCallback const cb{
      [](std::span<kx::ReadyChunk const>, void* user) noexcept {
        auto& p = *static_cast<AffinityProbe*>(user);
        p.callbacks.fetch_add(1, std::memory_order_relaxed);
        cpu_set_t worker_mask{};
        CPU_ZERO(&worker_mask);
        if (::sched_getaffinity(0, sizeof(worker_mask), &worker_mask) != 0 ||
            !CPU_ISSET(static_cast<std::size_t>(p.expected_cpu), &worker_mask) ||
            CPU_COUNT(&worker_mask) != 1) {
          p.out_of_mask.store(true, std::memory_order_relaxed);
        }
      },
      &probe};
    auto const res = kvikio::test::wait_for(context.batch_read(object, slices, {}, cb));
    ASSERT_TRUE(res.succeeded()) << res.what();
    EXPECT_EQ(*res.value, 16384U);
    EXPECT_EQ(probe.callbacks.load(), 4);
    EXPECT_FALSE(probe.out_of_mask.load());
  }
}

TEST_F(IoContextTest, idle_local_worker_sleeps_in_ppoll_not_io_uring_enter)
{
  kx::IoContextOptions options;
  options.io_uring.num_reactors = 1;
  kx::IoContext context{options};
  PatternFile const file{65536};
  auto const object = context.open(file.path());

  // 1. Run a real disk read to obtain the worker TID and exercise the busy io_uring path, then
  //    verify that once inflight == 0 the worker disarms POLL_ADD and sleeps in ppoll(wake_fd)
  //    rather than io_uring_enter (preventing Linux false %iowait accounting).
  AlignedBuffer buf{65536};
  long worker_tid = 0;
  auto const res =
    kvikio::test::wait_for(context.read(object, kx::ReadSlice{{0, buf.size()}, buf.data()}) |
                           stdexec::then([&](std::size_t n) {
                             worker_tid = ::syscall(SYS_gettid);
                             return n;
                           }));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(*res.value, buf.size());
  ASSERT_GT(worker_tid, 0);

  auto const syscall_path = "/proc/self/task/" + std::to_string(worker_tid) + "/syscall";
  auto const ppoll_nr     = std::to_string(__NR_ppoll);
#ifdef __NR_ppoll_time64
  auto const ppoll64_nr = std::to_string(__NR_ppoll_time64);
#endif
  auto const enter_nr = std::to_string(__NR_io_uring_enter);

  std::string observed_nr;
  bool can_observe = true;
  ASSERT_TRUE(eventually([&] {
    std::ifstream in{syscall_path};
    can_observe = static_cast<bool>(in >> observed_nr);
    if (!can_observe) { return true; }
    if (observed_nr == ppoll_nr) { return true; }
#ifdef __NR_ppoll_time64
    if (observed_nr == ppoll64_nr) { return true; }
#endif
    return false;
  }));
  if (can_observe) { EXPECT_NE(observed_nr, enter_nr); }

  // 2. Wake from ppoll with another read, complete, and return cleanly to ppoll.
  std::fill(buf.data(), buf.data() + buf.size(), std::uint8_t{0});
  auto const res2 =
    kvikio::test::wait_for(context.read(object, kx::ReadSlice{{0, buf.size()}, buf.data()}));
  ASSERT_TRUE(res2.succeeded()) << res2.what();
  EXPECT_EQ(*res2.value, buf.size());
  for (std::size_t b = 0; b < buf.size(); ++b) {
    ASSERT_EQ(buf.data()[b], pattern_byte(b));
  }
}

TEST_F(IoContextTest, idle_ppoll_and_busy_uring_transitions_never_lose_wakeups)
{
  kx::IoContextOptions options;
  options.io_uring.num_reactors = 2;
  kx::IoContext context{options};
  PatternFile const file{131072};
  auto const object = context.open(file.path());

  // Drive hundreds of rapid busy <-> idle transitions (repeatedly arming and disarming
  // POLL_ADD across concurrent submissions and stop_token cancellations) so any lost wakeup
  // between disarm_wake_poll(), sleep publication, and ppoll() would deadlock immediately.
  constexpr int k_threads    = 4;
  constexpr int k_iterations = 150;
  std::atomic<int> failures{0};
  std::vector<std::thread> producers;
  producers.reserve(k_threads);
  for (int t = 0; t < k_threads; ++t) {
    producers.emplace_back([&, t] {
      AlignedBuffer buf{8192};
      for (int i = 0; i < k_iterations; ++i) {
        std::size_t const off = static_cast<std::size_t>((t * 17 + i * 31) % 24) * 4096U;
        if ((i % 7) == 0) {
          stdexec::inplace_stop_source src;
          auto sender = context.read(object, kx::ReadSlice{{off, buf.size()}, buf.data()});
          auto op     = kvikio::test::start_with_stop(std::move(sender), src.get_token());
          if ((i % 14) == 0) { src.request_stop(); }
          auto const r = op.wait();
          if (!r.stopped() && (!r.succeeded() || *r.value != buf.size())) {
            failures.fetch_add(1, std::memory_order_relaxed);
            return;
          }
        } else {
          auto const r = kvikio::test::wait_for(
            context.read(object, kx::ReadSlice{{off, buf.size()}, buf.data()}));
          if (!r.succeeded() || *r.value != buf.size()) {
            failures.fetch_add(1, std::memory_order_relaxed);
            return;
          }
          for (std::size_t b = 0; b < buf.size(); b += 512U) {
            if (buf.data()[b] != pattern_byte(off + b)) {
              failures.fetch_add(1, std::memory_order_relaxed);
              return;
            }
          }
        }
        // Brief staggered gap to encourage frequent busy -> idle disarm -> ppoll transitions.
        if ((i % 5) == 0) { std::this_thread::sleep_for(std::chrono::microseconds{50}); }
      }
    });
  }
  for (auto& th : producers) {
    th.join();
  }
  EXPECT_EQ(failures.load(), 0);
  auto const close_res = kvikio::test::wait_for(context.close());
  EXPECT_TRUE(close_res.succeeded()) << close_res.what();
}

#ifndef KVIKIO_IO_URING_HTTP_FOUND
TEST_F(IoContextTest, http_options_throw_enotsup_when_built_without_http_support)
{
  // Remote-only context with http options throws ENOTSUP in both construction and staging planner.
  {
    kx::IoContextOptions opts;
    opts.enable_local = false;
    opts.http         = kx::HttpOptions{};
    EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)kx::IoContext{opts}; },
                                                  std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)kx::IoContext::planned_host_staging_bytes(opts); }, std::errc::not_supported));
  }

  // Dual-channel context (enable_local = true + http) also throws ENOTSUP.
  {
    kx::IoContextOptions opts;
    opts.enable_local          = true;
    opts.io_uring.num_reactors = 1;
    opts.http                  = kx::HttpOptions{};
    EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)kx::IoContext{opts}; },
                                                  std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)kx::IoContext::planned_host_staging_bytes(opts); }, std::errc::not_supported));
  }

  // Local-only context reports false for remote URIs and throws ENOTSUP on open() and HTTP
  // control-plane APIs, while warmup/getters stay no-op/zero.
  {
    kx::IoContext ctx;
    EXPECT_FALSE(ctx.supports("http://127.0.0.1:8080/a.bin"));
    EXPECT_FALSE(ctx.supports("https://127.0.0.1:8443/a.bin"));
    EXPECT_FALSE(ctx.supports("s3://bucket/key"));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)ctx.open("https://127.0.0.1:8443/a.bin"); }, std::errc::not_supported));

    ctx.warmup("s3://bucket");
    EXPECT_EQ(ctx.list_max_matches(), 0U);
    EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
    EXPECT_EQ(ctx.footer_stash_reserved_peak_bytes(), 0U);
    auto const st = ctx.http_stats();
    EXPECT_EQ(st.passes, 0U);
    EXPECT_EQ(st.control_requests, 0U);

    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] {
        ctx.list_objects_paged(
          "bucket", "", 100, [](kx::ListObjectsV2Page const&) { return true; });
      },
      std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error([&] { (void)ctx.list_objects("bucket", ""); },
                                                  std::errc::not_supported));
    std::array<std::string, 1> const paths{"s3://bucket/a.parquet"};
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { ctx.resolve_footer_objects(paths, [](kx::FooterResolveResult) {}); },
      std::errc::not_supported));

    ASSERT_TRUE(kvikio::test::wait_for(ctx.close()).succeeded());
    ctx.warmup("s3://bucket");
    EXPECT_THROW(
      ctx.list_objects_paged("bucket", "", 100, [](kx::ListObjectsV2Page const&) { return true; }),
      std::logic_error);
    EXPECT_THROW((void)ctx.list_objects("bucket", ""), std::logic_error);
    EXPECT_THROW(ctx.resolve_footer_objects(paths, [](kx::FooterResolveResult) {}),
                 std::logic_error);
  }
}
#else
TEST_F(IoContextTest, http_worker_mask_matches_grouped_local_semantics)
{
  cpu_set_t inherited{};
  ASSERT_EQ(::sched_getaffinity(0, sizeof(inherited), &inherited), 0);
  std::vector<int> cpus;
  for (std::size_t cpu = 0; cpu < CPU_SETSIZE && cpus.size() < 2; ++cpu) {
    if (CPU_ISSET(cpu, &inherited)) { cpus.push_back(static_cast<int>(cpu)); }
  }
  ASSERT_FALSE(cpus.empty());
  kx::IoContextOptions opts;
  opts.enable_local    = false;
  auto& http           = opts.http.emplace();
  http.num_reactors    = 3;
  http.pin_to_irq_cpus = false;
  http.cpus            = {cpus.back(), cpus.front(), cpus.back()};
  EXPECT_EQ(kx::planned_http_reactor_cpus(http), cpus);
  http.host_staging.budget_bytes = 2U << 20;
  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 6U << 20);
  http.host_staging.budget_bytes = 0;
  kx::IoContext ctx{opts};
  std::size_t seen = 0;
  for (auto const& task : std::filesystem::directory_iterator{"/proc/self/task"}) {
    std::ifstream name(task.path() / "comm");
    std::string line;
    if (!std::getline(name, line) || !line.starts_with("kvikio-http-")) { continue; }
    cpu_set_t mask{};
    ASSERT_EQ(::sched_getaffinity(std::stoi(task.path().filename().string()), sizeof(mask), &mask),
              0);
    EXPECT_EQ(static_cast<std::size_t>(CPU_COUNT(&mask)), cpus.size());
    for (int cpu : cpus) {
      EXPECT_TRUE(CPU_ISSET(static_cast<std::size_t>(cpu), &mask));
    }
    ++seen;
  }
  EXPECT_EQ(seen, http.num_reactors);
  ASSERT_TRUE(kvikio::test::wait_for(ctx.close()).succeeded());
  http.cpus = {CPU_SETSIZE};
  EXPECT_THROW((void)kx::planned_http_reactor_cpus(http), std::invalid_argument);
  EXPECT_THROW((void)kx::IoContext::planned_host_staging_bytes(opts), std::invalid_argument);
  EXPECT_THROW(kx::IoContext{opts}, std::invalid_argument);
}

TEST_F(IoContextTest, http_public_dso_smoke_zero_rtt_open_and_object_queries)
{
  // Exercises exported public HTTP symbols across the `libkvikio.so` DSO boundary.
  kx::IoContextOptions opts;
  opts.enable_local = false;
  kx::HttpOptions http_opts;
  http_opts.num_reactors     = 1;
  http_opts.pin_to_irq_cpus  = false;
  http_opts.list_max_matches = 12345U;
  opts.http                  = http_opts;

  EXPECT_EQ(kx::IoContext::planned_host_staging_bytes(opts), 0U);
  kx::IoContext ctx{opts};
  EXPECT_EQ(ctx.host_staging_bytes(), 0U);
  EXPECT_EQ(ctx.list_max_matches(), 12345U);
  EXPECT_EQ(ctx.footer_stash_reserved_bytes(), 0U);
  EXPECT_EQ(ctx.footer_stash_reserved_peak_bytes(), 0U);
  ctx.warmup("http://127.0.0.1:8080/not-s3");
  (void)ctx.http_stats();

  EXPECT_FALSE(ctx.supports("/tmp/local.bin"));
  EXPECT_FALSE(ctx.supports("file:///tmp/local.bin"));
  EXPECT_TRUE(ctx.supports("http://127.0.0.1:8080/bucket/key.parquet"));
  EXPECT_TRUE(ctx.supports("https://127.0.0.1:8443/bucket/key.parquet"));
  EXPECT_FALSE(ctx.supports("s3://bucket/key.parquet"));

  kx::OpenOptions open_opts;
  open_opts.known_size = 4096U;
  open_opts.etag       = "\"dso-smoke-etag\"";
  auto const obj       = ctx.open("https://127.0.0.1:8443/bucket/key.parquet", open_opts);
  EXPECT_EQ(obj.size(), 4096U);
  EXPECT_EQ(obj.etag(), "\"dso-smoke-etag\"");
  EXPECT_EQ(obj.retained_bytes(), 0U);
  EXPECT_FALSE(obj.host_read_is_local(0, 1));
  EXPECT_FALSE(obj.identity().empty());

  std::vector<std::string> const empty_paths;
  EXPECT_THROW(ctx.resolve_footer_objects(empty_paths, [](kx::FooterResolveResult) {}),
               std::invalid_argument);
  EXPECT_THROW(
    ctx.list_objects_paged("bucket", "", 100, [](kx::ListObjectsV2Page const&) { return true; }),
    kx::CredentialError);
  EXPECT_THROW((void)ctx.list_objects("bucket", ""), kx::CredentialError);

  auto const closed = kvikio::test::wait_for(ctx.close());
  ASSERT_TRUE(closed.succeeded()) << closed.what();

  std::array<std::string, 1> const paths{"http://127.0.0.1:8080/a.parquet"};
  EXPECT_THROW(ctx.resolve_footer_objects(paths, [](kx::FooterResolveResult) {}), std::logic_error);
  EXPECT_THROW(
    ctx.list_objects_paged("bucket", "", 100, [](kx::ListObjectsV2Page const&) { return true; }),
    std::logic_error);
  EXPECT_THROW((void)ctx.list_objects("bucket", ""), std::logic_error);

  // Also verify local-only context control-plane defaults/ENOTSUP in HTTP-enabled builds.
  {
    kx::IoContext local_ctx;
    local_ctx.warmup("s3://bucket");
    EXPECT_EQ(local_ctx.list_max_matches(), 0U);
    EXPECT_EQ(local_ctx.footer_stash_reserved_bytes(), 0U);
    EXPECT_EQ(local_ctx.footer_stash_reserved_peak_bytes(), 0U);
    EXPECT_EQ(local_ctx.http_stats().passes, 0U);
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { local_ctx.resolve_footer_objects(paths, [](kx::FooterResolveResult) {}); },
      std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] {
        local_ctx.list_objects_paged(
          "bucket", "", 100, [](kx::ListObjectsV2Page const&) { return true; });
      },
      std::errc::not_supported));
    EXPECT_TRUE(kvikio::test::throws_system_error(
      [&] { (void)local_ctx.list_objects("bucket", ""); }, std::errc::not_supported));
  }
}
#endif

TEST_F(IoContextTest, host_only_suite_does_not_load_libcuda)
{
  ASSERT_TRUE(is_shared_object_loaded("libc.so.6"))
    << "dlopen(RTLD_NOLOAD | RTLD_LAZY) positive self-check failed for libc.so.6";
  if (g_libcuda_loaded_before_main) {
    GTEST_SKIP() << "libcuda.so.1 was already loaded before main (e.g. via LD_PRELOAD)";
  }

  kx::IoContext context;
  PatternFile const file{16384};
  auto const object = context.open(file.path());
  AlignedBuffer buf{16384};
  auto const res = kvikio::test::wait_for(context.read(object, {{0, 16384}, buf.data()}));
  ASSERT_TRUE(res.succeeded()) << res.what();
  EXPECT_EQ(*res.value, 16384U);
  EXPECT_TRUE(holds_pattern(buf.data(), 0, 16384));
  auto const closed = kvikio::test::wait_for(context.close());
  ASSERT_TRUE(closed.succeeded()) << closed.what();

  EXPECT_FALSE(is_shared_object_loaded("libcuda.so.1"))
    << "NO_GPU CPU suite IO_CONTEXT_TEST unexpectedly loaded libcuda.so.1";
}
