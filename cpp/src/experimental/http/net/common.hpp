/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file common.hpp
 * @brief Shared vocabulary, byte-size units, and debug assertions for the internal io_uring HTTP
 *        networking layer.
 */

#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include "experimental/http/errc.hpp"

namespace kvikio::experimental::detail::net {

inline constexpr std::size_t KiB = 1024;
inline constexpr std::size_t MiB = 1024 * KiB;
inline constexpr std::size_t GiB = 1024 * MiB;

using http::errc;
using http::make_error_code;
using http::result;

}  // namespace kvikio::experimental::detail::net

#ifdef NDEBUG
#define KVIKIO_NET_ASSERT(cond) ((void)0)
#else
#define KVIKIO_NET_ASSERT(cond)                                                         \
  do {                                                                                  \
    if (!(cond)) {                                                                      \
      std::fprintf(stderr, "%s:%d: assertion failed: %s\n", __FILE__, __LINE__, #cond); \
      std::abort();                                                                     \
    }                                                                                   \
  } while (0)
#endif
