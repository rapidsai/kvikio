# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

set(TEST_INSTALL_PATH bin/tests/libkvikio)

# Example: basic_io

if(CUDAToolkit_FOUND)
  add_executable(BASIC_IO_EXAMPLE basic_io.cpp)
  set_target_properties(
    BASIC_IO_EXAMPLE
    PROPERTIES INSTALL_RPATH "\$ORIGIN/../../../lib"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
  )
  target_link_libraries(BASIC_IO_EXAMPLE PRIVATE kvikio::kvikio CUDA::cudart_static)

  target_compile_options(BASIC_IO_EXAMPLE PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>")

  install(
    TARGETS BASIC_IO_EXAMPLE
    COMPONENT testing
    DESTINATION ${TEST_INSTALL_PATH}
    EXCLUDE_FROM_ALL
  )
else()
  message(STATUS "Cannot build the basic_io example when CUDA is not found")
endif()

# Example: basic_no_cuda

add_executable(BASIC_NO_CUDA_EXAMPLE basic_no_cuda.cpp)
set_target_properties(
  BASIC_NO_CUDA_EXAMPLE
  PROPERTIES INSTALL_RPATH "\$ORIGIN/../../../lib"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
)
target_link_libraries(BASIC_NO_CUDA_EXAMPLE PRIVATE kvikio::kvikio)

target_compile_options(
  BASIC_NO_CUDA_EXAMPLE PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>"
)

install(
  TARGETS BASIC_NO_CUDA_EXAMPLE
  COMPONENT testing
  DESTINATION ${TEST_INSTALL_PATH}
  EXCLUDE_FROM_ALL
)

if(_kvikio_build_experimental_io)
  # Example: experimental_io_context
  add_executable(EXPERIMENTAL_IO_CONTEXT_EXAMPLE experimental_io_context.cpp)
  set_target_properties(
    EXPERIMENTAL_IO_CONTEXT_EXAMPLE
    PROPERTIES INSTALL_RPATH "\$ORIGIN/../../../lib"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
  )
  target_link_libraries(EXPERIMENTAL_IO_CONTEXT_EXAMPLE PRIVATE kvikio::kvikio)
  target_compile_options(
    EXPERIMENTAL_IO_CONTEXT_EXAMPLE PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>"
  )
  install(
    TARGETS EXPERIMENTAL_IO_CONTEXT_EXAMPLE
    COMPONENT testing
    DESTINATION ${TEST_INSTALL_PATH}
    EXCLUDE_FROM_ALL
  )
endif()
