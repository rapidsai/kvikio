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

#[=======================================================================[.rst:
kvikio_add_io_whitebox_test
---------------------------

Create a white-box unit test of the low-level I/O internals (``cpp/src``).

White-box tests link ``kvikio_experimental_objects`` (compiled with hidden default visibility)
plus ``logger.cpp`` directly — without linking ``kvikio::kvikio`` (``libkvikio.so``)
— so every experimental symbol and static cache has a single definition per test binary (no
cross-DSO ODR duplication), while public API black-box tests use ``kvikio_add_test`` to exercise
the exported ``libkvikio.so`` boundary.

.. code-block:: cmake

   kvikio_add_io_whitebox_test(NAME <name> [NO_GPU] SOURCES <sources>)
#]=======================================================================]
if(_kvikio_build_experimental_io)
  add_library(
    kvikio_experimental_whitebox_support OBJECT
    "${KvikIO_SOURCE_DIR}/src/error.cpp" "${KvikIO_SOURCE_DIR}/src/logger.cpp"
    "${KvikIO_SOURCE_DIR}/src/shim/cuda.cpp" "${KvikIO_SOURCE_DIR}/src/shim/utils.cpp"
  )
  target_include_directories(
    kvikio_experimental_whitebox_support
    PRIVATE "${KvikIO_SOURCE_DIR}/include" "${KvikIO_BINARY_DIR}/include"
            "${KvikIO_SOURCE_DIR}/src" ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_compile_definitions(
    kvikio_experimental_whitebox_support
    PRIVATE "KVIKIO_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${KVIKIO_LOGGING_LEVEL}"
            $<$<BOOL:${cuFile_FOUND}>:KVIKIO_CUFILE_FOUND>
            $<$<BOOL:${cuFile_VERSION_API_FOUND}>:KVIKIO_CUFILE_VERSION_API_FOUND>
  )
  target_compile_options(
    kvikio_experimental_whitebox_support PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>"
  )
  target_link_libraries(kvikio_experimental_whitebox_support PRIVATE rapids_logger::rapids_logger)
  set_target_properties(
    kvikio_experimental_whitebox_support
    PROPERTIES CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               POSITION_INDEPENDENT_CODE ON
  )
endif()

# Compile white-box tests with the same features and logging level as the objects they link.
function(kvikio_add_io_whitebox_test)
  cmake_parse_arguments(_KVIKIO "NO_GPU" "NAME" "SOURCES" ${ARGN})
  if(DEFINED _KVIKIO_UNPARSED_ARGUMENTS)
    message(FATAL_ERROR "Unknown argument: ${_KVIKIO_UNPARSED_ARGUMENTS}")
  endif()

  add_executable(
    ${_KVIKIO_NAME} ${_KVIKIO_SOURCES} $<TARGET_OBJECTS:kvikio_experimental_objects>
                    $<TARGET_OBJECTS:kvikio_experimental_whitebox_support>
  )
  set_target_properties(
    ${_KVIKIO_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${KvikIO_BINARY_DIR}/gtests>"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
  )
  target_include_directories(
    ${_KVIKIO_NAME} PRIVATE "${KvikIO_SOURCE_DIR}/include" "${KvikIO_BINARY_DIR}/include"
                            "${KvikIO_SOURCE_DIR}/src" ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_compile_definitions(
    ${_KVIKIO_NAME}
    PRIVATE "KVIKIO_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${KVIKIO_LOGGING_LEVEL}"
            $<$<BOOL:${cuFile_FOUND}>:KVIKIO_CUFILE_FOUND>
            $<$<BOOL:${cuFile_VERSION_API_FOUND}>:KVIKIO_CUFILE_VERSION_API_FOUND>
            KVIKIO_EXPERIMENTAL_IO_FOUND
            $<$<BOOL:${_kvikio_build_io_uring_support}>:KVIKIO_IO_URING_FOUND>
            $<$<BOOL:${_kvikio_build_io_uring_http_support}>:KVIKIO_IO_URING_HTTP_FOUND>
  )
  target_compile_options(${_KVIKIO_NAME} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>")
  target_link_libraries(
    ${_KVIKIO_NAME}
    PRIVATE Threads::Threads
            STDEXEC::stdexec
            rapids_logger::rapids_logger
            ${CMAKE_DL_LIBS}
            GTest::gmock
            GTest::gmock_main
            GTest::gtest
            GTest::gtest_main
            $<$<BOOL:${_kvikio_build_io_uring_support}>:PkgConfig::liburing>
            $<$<BOOL:${_kvikio_build_io_uring_http_support}>:OpenSSL::SSL>
            $<$<BOOL:${_kvikio_build_io_uring_http_support}>:OpenSSL::Crypto>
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

  kvikio_add_io_whitebox_test(NAME IO_REQUEST_TEST NO_GPU SOURCES test_io_request.cpp)
  set_tests_properties(IO_REQUEST_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 120)
  add_dependencies(kvikio_experimental_tests IO_REQUEST_TEST)
  add_dependencies(kvikio_experimental_asan_tests IO_REQUEST_TEST)
  add_dependencies(kvikio_experimental_exp_only_tests IO_REQUEST_TEST)

  # Compile a dedicated TU with ONLY KvikIO's public include directories (no CUDA, no stdexec, no
  # OpenSSL, no liburing, no GTest) to enforce at build time that http_options.hpp is pure STL.
  add_library(http_options_pure_stl_check OBJECT http/http_options_pure_stl_check.cpp)
  target_include_directories(
    http_options_pure_stl_check PRIVATE "${KvikIO_SOURCE_DIR}/include"
                                        "${KvikIO_BINARY_DIR}/include"
  )
  target_compile_options(
    http_options_pure_stl_check PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>"
  )
  set_target_properties(
    http_options_pure_stl_check
    PROPERTIES CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               POSITION_INDEPENDENT_CODE ON
  )

  kvikio_add_test(
    NAME HTTP_OPTIONS_STANDALONE_TEST NO_GPU SOURCES http/test_http_options_standalone.cpp
    $<TARGET_OBJECTS:http_options_pure_stl_check>
  )
  set_tests_properties(HTTP_OPTIONS_STANDALONE_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 60)
  add_dependencies(kvikio_experimental_tests HTTP_OPTIONS_STANDALONE_TEST)
  add_dependencies(kvikio_experimental_asan_tests HTTP_OPTIONS_STANDALONE_TEST)
  add_dependencies(kvikio_experimental_exp_only_tests HTTP_OPTIONS_STANDALONE_TEST)

  kvikio_add_test(
    NAME HTTP_HEADER_ORDER_TEST NO_GPU SOURCES http/test_http_header_order.cpp
    http/http_header_order_reverse.cpp
  )
  set_tests_properties(HTTP_HEADER_ORDER_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 60)
  add_dependencies(kvikio_experimental_tests HTTP_HEADER_ORDER_TEST)
  add_dependencies(kvikio_experimental_asan_tests HTTP_HEADER_ORDER_TEST)
  add_dependencies(kvikio_experimental_exp_only_tests HTTP_HEADER_ORDER_TEST)

  if(_kvikio_build_io_uring_support)
    kvikio_add_io_whitebox_test(
      NAME IO_URING_COMPONENTS_TEST NO_GPU SOURCES test_io_uring_components.cpp
    )
    set_tests_properties(IO_URING_COMPONENTS_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 30)
    add_dependencies(kvikio_experimental_tests IO_URING_COMPONENTS_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_URING_COMPONENTS_TEST)

    kvikio_add_io_whitebox_test(NAME IO_HOST_STAGING_TEST SOURCES test_io_host_staging.cpp)
    set_tests_properties(IO_HOST_STAGING_TEST PROPERTIES LABELS "experimental_io_gpu" TIMEOUT 30)
    add_dependencies(kvikio_experimental_tests IO_HOST_STAGING_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_HOST_STAGING_TEST)

    # Public API tests link only `kvikio::kvikio` so GTest exercises the exported DSO boundary.
    kvikio_add_test(NAME IO_CONTEXT_TEST NO_GPU SOURCES test_io_context.cpp utils/child_process.cpp)
    set_tests_properties(IO_CONTEXT_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 120)
    add_dependencies(kvikio_experimental_tests IO_CONTEXT_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_CONTEXT_TEST)

    kvikio_add_test(NAME IO_CONTEXT_GPU_TEST SOURCES test_io_context_gpu.cpp)
    set_tests_properties(IO_CONTEXT_GPU_TEST PROPERTIES LABELS "experimental_io_gpu" TIMEOUT 60)
    add_dependencies(kvikio_experimental_tests IO_CONTEXT_GPU_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_CONTEXT_GPU_TEST)

    kvikio_add_io_whitebox_test(
      NAME IO_URING_REACTOR_TEST NO_GPU SOURCES test_io_uring_reactor.cpp utils/child_process.cpp
    )
    # Inject partial submissions and drain failures only in this white-box binary.
    target_link_options(
      IO_URING_REACTOR_TEST
      PRIVATE
      "LINKER:--wrap=io_uring_submit"
      "LINKER:--wrap=io_uring_submit_and_wait"
      "LINKER:--wrap=io_uring_register_sync_cancel"
      "LINKER:--wrap=io_uring_get_events"
    )
    set_tests_properties(IO_URING_REACTOR_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 120)
    add_dependencies(kvikio_experimental_tests IO_URING_REACTOR_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_URING_REACTOR_TEST)

    kvikio_add_io_whitebox_test(
      NAME IO_URING_GPU_REACTOR_TEST SOURCES test_io_uring_gpu_reactor.cpp
    )
    target_link_options(
      IO_URING_GPU_REACTOR_TEST PRIVATE "LINKER:--wrap=io_uring_submit"
      "LINKER:--wrap=io_uring_submit_and_wait_timeout"
    )
    set_tests_properties(
      IO_URING_GPU_REACTOR_TEST PROPERTIES LABELS "experimental_io_gpu" TIMEOUT 60
    )
    add_dependencies(kvikio_experimental_tests IO_URING_GPU_REACTOR_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_URING_GPU_REACTOR_TEST)

    kvikio_add_io_whitebox_test(NAME IO_ALLOC_TEST NO_GPU SOURCES test_io_alloc.cpp)
    set_tests_properties(IO_ALLOC_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 120)
    add_dependencies(kvikio_experimental_tests IO_ALLOC_TEST)

    kvikio_add_io_whitebox_test(NAME IO_GPU_ALLOC_TEST SOURCES test_io_gpu_alloc.cpp)
    set_tests_properties(IO_GPU_ALLOC_TEST PROPERTIES LABELS "experimental_io_gpu" TIMEOUT 60)
    add_dependencies(kvikio_experimental_tests IO_GPU_ALLOC_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_GPU_ALLOC_TEST)
  else()
    kvikio_add_test(
      NAME IO_CONTEXT_WITHOUT_IO_URING_TEST NO_GPU SOURCES test_io_context_without_io_uring.cpp
    )
    set_tests_properties(IO_CONTEXT_WITHOUT_IO_URING_TEST PROPERTIES LABELS "experimental_io")
    add_dependencies(kvikio_experimental_tests IO_CONTEXT_WITHOUT_IO_URING_TEST)
    add_dependencies(kvikio_experimental_asan_tests IO_CONTEXT_WITHOUT_IO_URING_TEST)
    add_dependencies(kvikio_experimental_exp_only_tests IO_CONTEXT_WITHOUT_IO_URING_TEST)
  endif()

  if(_kvikio_build_io_uring_http_support)
    kvikio_add_io_whitebox_test(
      NAME
      HTTP_CODEC_TEST
      NO_GPU
      SOURCES
      http/http_test_support.cpp
      http/test_http_conformance_vectors.cpp
      http/test_http_content_range.cpp
      http/test_http_iovec_sink.cpp
      http/test_http_request_head.cpp
      http/test_http_s3_responses.cpp
      http/test_http_split_fuzz.cpp
    )
    set_tests_properties(HTTP_CODEC_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 120)
    add_dependencies(kvikio_experimental_tests HTTP_CODEC_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_CODEC_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_PLACEMENT_TEST NO_GPU SOURCES http/test_http_placement.cpp
    )
    target_link_options(HTTP_PLACEMENT_TEST PRIVATE "LINKER:--wrap=io_uring_register_iowq_aff")
    set_tests_properties(HTTP_PLACEMENT_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 60)
    add_dependencies(kvikio_experimental_tests HTTP_PLACEMENT_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_PLACEMENT_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_TLS_TEST NO_GPU SOURCES http/test_ktls.cpp http/test_tls_provider.cpp
      http/test_tls_record_layer.cpp http/test_tls_session.cpp
    )
    set_tests_properties(HTTP_TLS_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 180)
    add_dependencies(kvikio_experimental_tests HTTP_TLS_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_TLS_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_AUTH_URI_TEST NO_GPU SOURCES http/test_http_auth_and_uri.cpp
    )
    set_tests_properties(HTTP_AUTH_URI_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 60)
    add_dependencies(kvikio_experimental_tests HTTP_AUTH_URI_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_AUTH_URI_TEST)

    kvikio_add_io_whitebox_test(NAME HTTP_DNS_TEST NO_GPU SOURCES http/test_http_dns.cpp)
    set_tests_properties(HTTP_DNS_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 120)
    add_dependencies(kvikio_experimental_tests HTTP_DNS_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_DNS_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_NET_TRANSPORT_TEST NO_GPU SOURCES http/test_http_net_transport.cpp
    )
    set_tests_properties(HTTP_NET_TRANSPORT_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 180)
    add_dependencies(kvikio_experimental_tests HTTP_NET_TRANSPORT_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_NET_TRANSPORT_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_HOST_READ_TEST NO_GPU SOURCES http/test_http_host_read.cpp
    )
    set_tests_properties(HTTP_HOST_READ_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 180)
    add_dependencies(kvikio_experimental_tests HTTP_HOST_READ_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_HOST_READ_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_CONTROL_PLANE_TEST NO_GPU SOURCES http/test_http_control_plane.cpp
    )
    set_tests_properties(HTTP_CONTROL_PLANE_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 180)
    add_dependencies(kvikio_experimental_tests HTTP_CONTROL_PLANE_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_CONTROL_PLANE_TEST)

    kvikio_add_io_whitebox_test(
      NAME HTTP_CONTROL_OOM_TEST NO_GPU SOURCES http/test_http_control_oom.cpp
    )
    set_tests_properties(HTTP_CONTROL_OOM_TEST PROPERTIES LABELS "experimental_io" TIMEOUT 180)
    add_dependencies(kvikio_experimental_tests HTTP_CONTROL_OOM_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_CONTROL_OOM_TEST)

    kvikio_add_io_whitebox_test(NAME HTTP_GPU_READ_TEST SOURCES http/test_http_gpu_read.cpp)
    target_link_options(
      HTTP_GPU_READ_TEST PRIVATE "LINKER:--wrap=io_uring_submit_and_wait_timeout"
    )
    set_tests_properties(HTTP_GPU_READ_TEST PROPERTIES LABELS "experimental_io_gpu" TIMEOUT 180)
    add_dependencies(kvikio_experimental_tests HTTP_GPU_READ_TEST)
    add_dependencies(kvikio_experimental_asan_tests HTTP_GPU_READ_TEST)
  endif()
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
