/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <unistd.h>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <future>
#include <stdexcept>

#include <benchmark/benchmark.h>

#include <kvikio/defaults.hpp>
#include <kvikio/file_handle.hpp>
#include <kvikio/threadpool_wrapper.hpp>

namespace {
constexpr std::size_t read_size = 4096;
constexpr std::size_t max_depth = 32;

class fixture {
 public:
  fixture()
  {
    auto const fd = ::mkstemp(path_);
    if (fd < 0) { throw std::runtime_error{"mkstemp failed"}; }
    std::array<char, read_size + 128> data{};
    auto const count = ::write(fd, data.data(), data.size());
    ::close(fd);
    if (count != static_cast<ssize_t>(data.size())) {
      ::unlink(path_);
      throw std::runtime_error{"could not write the benchmark file"};
    }
  }

  ~fixture() { ::unlink(path_); }

  char const* path() const { return path_; }

 private:
  char path_[sizeof("/tmp/kvikio-pread-host-XXXXXX")] = "/tmp/kvikio-pread-host-XXXXXX";
};

void HostPread(benchmark::State& state)
{
  kvikio::defaults::set_auto_direct_io_read(false);
  fixture input;
  kvikio::FileHandle file{input.path(), "r", kvikio::FileHandle::m644, kvikio::CompatMode::ON};
  kvikio::ThreadPool pool{1};
  std::array<std::array<char, read_size>, max_depth> buffers{};
  std::array<std::future<std::size_t>, max_depth> futures;
  auto const depth = static_cast<std::size_t>(state.range(0));

  for (auto _ : state) {
    for (std::size_t i = 0; i < depth; ++i) {
      futures[i] = file.pread(buffers[i].data(), read_size, 128, read_size, 0, false, &pool);
    }
    for (std::size_t i = 0; i < depth; ++i) {
      if (futures[i].get() != read_size) { throw std::runtime_error{"short benchmark read"}; }
    }
  }
  state.SetItemsProcessed(state.iterations() * depth);
}
BENCHMARK(HostPread)->Arg(1)->Arg(32)->UseRealTime();
}  // namespace

BENCHMARK_MAIN();
