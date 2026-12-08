# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

include(FetchContent)

rapids_find_package(
  absl CONFIG REQUIRED
  BUILD_EXPORT_SET kvikio-exports
  INSTALL_EXPORT_SET kvikio-exports
)

# Use the same upstream version as the existing pool. Generate a separately
# named header so an installed BS::thread_pool can coexist with this POC.
FetchContent_Declare(
  kvikio_move_only_pool
  GIT_REPOSITORY https://github.com/bshoshany/thread-pool.git
  GIT_TAG 097aa718f25d44315cadb80b407144ad455ee4f9
  SOURCE_SUBDIR kvikio-headers-only
)
FetchContent_MakeAvailable(kvikio_move_only_pool)

set(_pool_source "${kvikio_move_only_pool_SOURCE_DIR}/include/BS_thread_pool.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_pool_source}")
file(READ "${_pool_source}" _pool)
string(REPLACE "BS_THREAD_POOL" "KVIKIO_BS_THREAD_POOL" _pool "${_pool}")
string(REPLACE "#define KVIKIO_BS_THREAD_POOL_HPP"
               "#define KVIKIO_BS_THREAD_POOL_HPP\n#define KVIKIO_BS_THREAD_POOL_ENABLE_PAUSE"
               _pool "${_pool}")
string(REPLACE "#include <functional>"
               "#include <functional>\n#include <absl/functional/any_invocable.h>"
               _pool "${_pool}")
string(REPLACE "namespace BS {" "namespace kvikio::detail::move_only_pool {" _pool "${_pool}")
string(REPLACE "BS::" "move_only_pool::" _pool "${_pool}")
# Return types do not normally participate in mangling. Tag the pool type so
# the symbol for defaults::thread_pool() also distinguishes the two builds.
string(REPLACE "\nclass thread_pool;\n"
               "\nclass [[gnu::abi_tag(\"kvikio_move_only_pool\")]] thread_pool;\n"
               _pool "${_pool}")
string(REPLACE "const std::function<void()> task = std::move"
               "absl::AnyInvocable<void()> task = std::move" _pool "${_pool}")
string(REPLACE "std::queue<std::function<void()>>"
               "std::queue<absl::AnyInvocable<void()>>" _pool "${_pool}")

# The exported pool uses the FIFO configuration, with pausing enabled.
set(kvikio_move_only_pool_header
    "${KvikIO_BINARY_DIR}/include/kvikio/detail/move_only_thread_pool.hpp")
file(READ "${kvikio_move_only_pool_SOURCE_DIR}/LICENSE.txt" _pool_license)
file(CONFIGURE OUTPUT "${kvikio_move_only_pool_header}"
     CONTENT "/*
${_pool_license}
*/

${_pool}" @ONLY)
