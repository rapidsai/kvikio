# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

enable_testing()

include(rapids-test)
rapids_test_init()

#[=======================================================================[.rst:
kvikio_add_test
--------------------

Create a KvikIO test.

.. code-block:: cmake

   kvikio_add_test(NAME <name> SOURCES <sources>)

   ``NAME``
   Test name. Single-value argument.

   ``SOURCES``
   List of source files for the test. Multi-value argument.
#]=======================================================================]
function(kvikio_add_test)
  cmake_parse_arguments(
    _KVIKIO # prefix
    "NO_GPU" # options
    "NAME" # single value
    "SOURCES" # multi-value
    ${ARGN}
  )

  if(DEFINED _KVIKIO_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "Unknown argument: ${_KVIKIO_UNPARSED_ARGUMENTS}")
  endif()

  add_executable(${_KVIKIO_NAME} ${_KVIKIO_SOURCES})
  set_target_properties(
    ${_KVIKIO_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${KvikIO_BINARY_DIR}/gtests>"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
  )
  target_compile_options(${_KVIKIO_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>")
  target_link_libraries(
    ${_KVIKIO_NAME}
    PRIVATE kvikio::kvikio GTest::gmock GTest::gmock_main GTest::gtest GTest::gtest_main
            CUDA::cudart_static $<TARGET_NAME_IF_EXISTS:CURL::libcurl>
  )

  set(_gpu_args "")
  if(NOT _KVIKIO_NO_GPU)
    set(_gpu_args GPUS 1)
  endif()

  rapids_test_add(
    NAME ${_KVIKIO_NAME}
    COMMAND ${_KVIKIO_NAME} ${_gpu_args}
    INSTALL_COMPONENT_SET testing
  )
endfunction()

#[=======================================================================[.rst:
kvikio_add_nsys_plugin_test
---------------------------

Create a test for the support code of a KvikIO Nsight Systems plugin.

Plugin support code (under ``cpp/nsys_plugins/<plugin dir>``) deliberately does not depend on
libkvikio or CUDA, so this test links only GoogleTest and compiles the plugin sources directly,
rather than going through ``kvikio_add_test``.

.. code-block:: cmake

   kvikio_add_nsys_plugin_test(NAME <name> SOURCES <sources> PLUGIN_SOURCES <sources>)

   ``NAME``
   Test name. Single-value argument.

   ``SOURCES``
   List of test source files, relative to ``cpp/tests``. Multi-value argument.

   ``PLUGIN_SOURCES``
   List of plugin source files, relative to ``cpp/nsys_plugins`` (for example
   ``nic/nic_monitor.cpp``). The parent directory of each file is added as an include
   directory. Multi-value argument.
#]=======================================================================]
function(kvikio_add_nsys_plugin_test)
  cmake_parse_arguments(
    _KVIKIO # prefix
    "" # optional
    "NAME" # single value
    "SOURCES;PLUGIN_SOURCES" # multi-value
    ${ARGN}
  )

  if(DEFINED _KVIKIO_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "Unknown argument: ${_KVIKIO_UNPARSED_ARGUMENTS}")
  endif()

  set(_plugin_root "${KvikIO_SOURCE_DIR}/nsys_plugins")
  set(_plugin_sources "")
  set(_plugin_include_dirs "")
  foreach(_src IN LISTS _KVIKIO_PLUGIN_SOURCES)
    list(APPEND _plugin_sources "${_plugin_root}/${_src}")
    cmake_path(GET _src PARENT_PATH _src_dir)
    list(APPEND _plugin_include_dirs "$<BUILD_INTERFACE:${_plugin_root}/${_src_dir}>")
  endforeach()
  list(REMOVE_DUPLICATES _plugin_include_dirs)

  add_executable(${_KVIKIO_NAME} ${_KVIKIO_SOURCES} ${_plugin_sources})
  set_target_properties(
    ${_KVIKIO_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${KvikIO_BINARY_DIR}/gtests>"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(${_KVIKIO_NAME} PRIVATE ${_plugin_include_dirs})
  target_compile_options(${_KVIKIO_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>")
  target_link_libraries(
    ${_KVIKIO_NAME} PRIVATE GTest::gmock GTest::gmock_main GTest::gtest GTest::gtest_main
  )

  rapids_test_add(
    NAME ${_KVIKIO_NAME}
    COMMAND ${_KVIKIO_NAME}
    INSTALL_COMPONENT_SET testing
  )
endfunction()

kvikio_add_test(NAME BASIC_IO_TEST SOURCES test_basic_io.cpp utils/env.cpp)

kvikio_add_test(NAME BOUNCE_BUFFER_TEST SOURCES test_bounce_buffer.cpp)

kvikio_add_test(NAME BOUNCE_BUFFER_CACHE_TEST SOURCES test_bounce_buffer_cache.cpp)

kvikio_add_test(NAME DEFAULTS_TEST SOURCES test_defaults.cpp utils/env.cpp)

kvikio_add_test(NAME DETAIL_UTILS_TEST SOURCES test_detail_utils.cpp)

kvikio_add_test(NAME ERROR_TEST SOURCES test_error.cpp)

kvikio_add_test(NAME EVENT_POOL_TEST SOURCES test_event_pool.cpp)

kvikio_add_test(NAME FILE_UTILS_TEST SOURCES test_file_utils.cpp)

kvikio_add_test(NAME IO_EVENT_BARRIER_TEST SOURCES test_io_event_barrier.cpp)

kvikio_add_test(NAME OBSERVATION_TEST SOURCES test_observation.cpp)

kvikio_add_test(NAME SUMMARY_TEST SOURCES test_summary.cpp)

kvikio_add_test(NAME STRING_UTILS_TEST SOURCES test_string_utils.cpp)

kvikio_add_test(NAME COUNTERS_TEST SOURCES test_counters.cpp)

kvikio_add_test(NAME MMAP_TEST SOURCES test_mmap.cpp)

kvikio_add_test(NAME SHIM_CUDA_TEST SOURCES test_shim_cuda.cpp)

kvikio_add_test(NAME CONCURRENT_REQUEST_LIMITER_TEST SOURCES test_concurrent_request_limiter.cpp)

kvikio_add_nsys_plugin_test(
  NAME NIC_MONITOR_TEST SOURCES test_nic_monitor.cpp PLUGIN_SOURCES nic/nic_monitor.cpp
)

if(_kvikio_build_experimental_io)
  add_custom_target(kvikio_experimental_tests COMMENT "Build experimental I/O tests and examples")
  add_custom_target(
    kvikio_experimental_asan_tests
    COMMENT "Build experimental I/O tests compatible with sanitizers and Debug builds"
  )
  add_custom_target(
    kvikio_experimental_exp_only_tests
    COMMENT "Build experimental I/O tests and examples without io_uring"
  )

  if(TARGET EXPERIMENTAL_IO_CONTEXT_EXAMPLE)
    add_dependencies(kvikio_experimental_tests EXPERIMENTAL_IO_CONTEXT_EXAMPLE)
    add_dependencies(kvikio_experimental_exp_only_tests EXPERIMENTAL_IO_CONTEXT_EXAMPLE)
  endif()

  kvikio_add_test(NAME IO_EXPERIMENTAL_BUILD_TEST NO_GPU SOURCES test_io_experimental_build.cpp)
  if(KvikIO_IO_URING_SUPPORT)
    target_link_libraries(IO_EXPERIMENTAL_BUILD_TEST PRIVATE PkgConfig::liburing)
  endif()
  set_tests_properties(IO_EXPERIMENTAL_BUILD_TEST PROPERTIES LABELS "experimental_io")
  add_dependencies(kvikio_experimental_tests IO_EXPERIMENTAL_BUILD_TEST)
  add_dependencies(kvikio_experimental_asan_tests IO_EXPERIMENTAL_BUILD_TEST)
  add_dependencies(kvikio_experimental_exp_only_tests IO_EXPERIMENTAL_BUILD_TEST)
endif()

if(KvikIO_REMOTE_SUPPORT)
  kvikio_add_test(NAME HTTP_RETRY_TEST SOURCES test_http_retry.cpp utils/env.cpp)
  kvikio_add_test(NAME REMOTE_CALLBACK_TEST SOURCES test_remote_callback.cpp)
  kvikio_add_test(NAME REMOTE_HANDLE_TEST SOURCES test_remote_handle.cpp utils/env.cpp)
  kvikio_add_test(NAME HDFS_TEST SOURCES test_hdfs.cpp utils/hdfs_helper.cpp)
  kvikio_add_test(NAME TLS_TEST SOURCES test_tls.cpp utils/env.cpp)
  kvikio_add_test(NAME URL_TEST SOURCES test_url.cpp)
  kvikio_add_test(NAME CURL_SHARE_TEST SOURCES test_curl_share.cpp)
  kvikio_add_test(NAME MULTI_POLL_REACTOR_TEST SOURCES test_multi_poll_reactor.cpp utils/env.cpp)
  kvikio_add_test(NAME TRANSFER_PLAN_TEST SOURCES test_transfer_plan.cpp)
  kvikio_add_test(NAME AZURE_SHARED_KEY_TEST SOURCES test_azure_shared_key.cpp)
  kvikio_add_test(NAME AZURE_TEST SOURCES test_azure.cpp utils/env.cpp)
  kvikio_add_test(NAME CRYPTO_TEST SOURCES test_crypto.cpp)

  # Rerun the tests that read remote files under the non-default backend.
  foreach(_test IN ITEMS REMOTE_HANDLE_TEST HDFS_TEST)
    rapids_test_add(
      NAME ${_test}_EASY_THREADPOOL
      COMMAND ${_test}
      GPUS 1
      INSTALL_COMPONENT_SET testing
    )
    set_tests_properties(
      ${_test}_EASY_THREADPOOL PROPERTIES ENVIRONMENT "KVIKIO_REMOTE_IO_BACKEND=EASY_THREADPOOL"
    )
  endforeach()
endif()

rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/tests/libkvikio)
