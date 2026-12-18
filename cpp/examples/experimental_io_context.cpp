/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>

#include <stdexec/execution.hpp>

#include <kvikio/experimental/io_context.hpp>

namespace kx = kvikio::experimental;

int main()
{
  std::error_code tmp_ec;
  auto const tmp_root = std::filesystem::temp_directory_path(tmp_ec);
  if (tmp_ec) {
    std::cerr << "Failed to locate temporary directory: " << tmp_ec.message() << '\n';
    return 1;
  }
  auto dir_template = (tmp_root / "kvikio_experimental_example.XXXXXX").string();
  if (::mkdtemp(dir_template.data()) == nullptr) {
    int const error = errno;
    std::cerr << "Failed to create temporary directory: " << std::generic_category().message(error)
              << '\n';
    return 1;
  }
  std::filesystem::path const temp_dir{dir_template};
  struct TempDirGuard {
    std::filesystem::path const& dir;
    ~TempDirGuard() noexcept
    {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } const cleanup{temp_dir};

  auto const path           = temp_dir / "payload.bin";
  std::string const content = "KvikIO experimental lazy stdexec IoContext example payload.";
  {
    std::ofstream out(path, std::ios::binary);
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.close();
    if (!out) {
      std::cerr << "Failed to write example payload: " << path << '\n';
      return 1;
    }
  }

  try {
    kx::IoContext ctx;
    auto const obj = ctx.open(path.string());
    if (obj.size() != content.size()) {
      std::cerr << "Unexpected example payload size: " << obj.size() << '\n';
      return 1;
    }
    // The binary view can contain NULs. Copy it to a std::string to outlive the last handle.
    auto const identity = obj.identity();
    std::cout << "Object identity: " << identity.size() << " bytes\n";

    // 1. Single contiguous read using a lazy sender.
    std::string single_buf(obj.size(), '\0');
    auto const single =
      stdexec::sync_wait(ctx.read(obj, kx::ReadSlice{{0, single_buf.size()}, single_buf.data()}));
    std::cout << "Single read (" << std::get<0>(*single) << " B): " << single_buf << '\n';

    // 2. Read one range into two chunks, then leave the reactor thread before doing heavy work.
    stdexec::run_loop compute_loop;
    std::jthread compute_thread([&] { compute_loop.run(); });
    // Declared after `compute_thread` so `finish()` runs before `~jthread()` joins even on throw.
    struct LoopGuard {
      stdexec::run_loop& loop;
      ~LoopGuard() noexcept { loop.finish(); }
    } const finish_loop{compute_loop};

    std::string part_a(16, '\0');
    std::string part_b(obj.size() - 16, '\0');
    std::array chunks{kx::HostChunk{{0, part_a.size()}, part_a.data()},
                      kx::HostChunk{{part_a.size(), part_b.size()}, part_b.data()}};
    // let_value owns both borrowed arrays until completion. Form the span only after the
    // arrays have moved into their final storage. The strings stay alive through sync_wait.
    auto batch_sender = stdexec::just(std::move(chunks), std::array<kx::ReadSlice, 1>{}) |
                        stdexec::let_value([&ctx, obj](auto& targets, auto& slices) {
                          slices[0] = kx::ReadSlice{{0, obj.size()}, nullptr, targets};
                          return ctx.batch_read(obj, slices);
                        }) |
                        stdexec::continues_on(compute_loop.get_scheduler());

    auto const batch = stdexec::sync_wait(std::move(batch_sender));
    std::cout << "Batch read  (" << std::get<0>(*batch) << " B): " << part_a << part_b << '\n';

    stdexec::sync_wait(ctx.close());
    return 0;
  } catch (std::system_error const& e) {
    auto const ec = e.code();
    if (ec == std::errc::not_supported || ec == std::errc::operation_not_permitted ||
        ec == std::errc::permission_denied || ec == std::errc::function_not_supported) {
      std::cerr << "Skipping example: " << e.what() << '\n';
      return 0;
    }
    throw;
  }
}
