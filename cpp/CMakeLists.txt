# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2021-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

include(../cmake/rapids_config.cmake)
include(rapids-cmake)
include(rapids-cpm)
include(rapids-export)
include(rapids-find)

project(
  KvikIO
  VERSION "${RAPIDS_VERSION}"
  LANGUAGES C CXX
)

# Find CMake packages provided by installed wheels.
find_package(Python COMPONENTS Interpreter)
if(Python_FOUND)
  include(${rapids-cmake-dir}/cython-core/find_prefix_paths.cmake)
  rapids_cython_find_prefix_paths("${Python_EXECUTABLE}" wheel_prefix_paths)
  set_property(GLOBAL PROPERTY FIND_LIBRARY_USE_LIB64_PATHS TRUE)
  list(PREPEND CMAKE_PREFIX_PATH ${wheel_prefix_paths})
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Modules/")

# For now, disable CMake's automatic module scanning for C++ files. There is an sccache bug in the
# version RAPIDS uses in CI that causes it to handle the resulting -M* flags incorrectly with
# gcc>=14. We can remove this once we upgrade to a newer sccache version.
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

# Set logging level
set(KVIKIO_LOGGING_LEVEL
    "TRACE"
    CACHE STRING "Choose the logging level."
)
set_property(
  CACHE KVIKIO_LOGGING_LEVEL PROPERTY STRINGS "TRACE" "DEBUG" "INFO" "WARN" "ERROR" "CRITICAL"
                                      "OFF"
)
message(VERBOSE "KVIKIO: KVIKIO_LOGGING_LEVEL = '${KVIKIO_LOGGING_LEVEL}'.")

# Write the version header
rapids_cmake_write_version_file(include/kvikio/version_config.hpp)

# Set a default build type if none was specified
rapids_cmake_build_type(Release)

# ##################################################################################################
# * build options ----------------------------------------------------------------------------------

option(BUILD_SHARED_LIBS "Build KvikIO shared library" ON)
option(KvikIO_BUILD_BENCHMARKS "Configure CMake to build benchmarks" OFF)
option(KvikIO_BUILD_EXAMPLES "Configure CMake to build examples" ON)
option(KvikIO_BUILD_TESTS "Configure CMake to build tests" ON)
option(KvikIO_USE_STATIC_OPENSSL "Bundle pinned OpenSSL static libraries for wheels" OFF)
option(KvikIO_REMOTE_SUPPORT "Configure CMake to build with remote IO support" ON)
option(KvikIO_BUILD_NSYS_PLUGIN "Configure CMake to build the Nsight Systems NIC plugin" ON)
# Off by default so that local and downstream source builds (CPM, vcpkg, ...) are not broken by new
# warnings from a different compiler. KvikIO's own CI and package builds turn it on explicitly.
option(KvikIO_WARNINGS_AS_ERRORS "Treat compiler warnings as errors for KvikIO's own targets" OFF)
# Off by default so that default builds and packages do not pull stdexec or change libkvikio's ABI
# until portable transports are ready. Enabling KvikIO_IO_URING_HTTP_SUPPORT cascades to
# `_kvikio_build_io_uring_support` and `_kvikio_build_experimental_io` (and KvikIO_IO_URING_SUPPORT
# cascades to `_kvikio_build_experimental_io`) without shadowing the cache.
option(KvikIO_EXPERIMENTAL_IO "Build the experimental low-level asynchronous I/O API" OFF)
# Off by default so that projects building KvikIO from source (and the default conda/wheel packages)
# do not need liburing. KvikIO's io_uring C++ CI job turns it on explicitly.
option(KvikIO_IO_URING_SUPPORT
       "Build the io_uring transport of the low-level I/O API (requires liburing >= 2.3)" OFF
)
option(
  KvikIO_IO_URING_HTTP_SUPPORT
  "Build the io_uring HTTP/S3 transport of the low-level I/O API (requires liburing >= 2.3 and OpenSSL >= 3.0)"
  OFF
)
set(_kvikio_build_io_uring_http_support OFF)
if(KvikIO_IO_URING_HTTP_SUPPORT)
  set(_kvikio_build_io_uring_http_support ON)
endif()
set(_kvikio_build_io_uring_support OFF)
if(KvikIO_IO_URING_SUPPORT OR _kvikio_build_io_uring_http_support)
  set(_kvikio_build_io_uring_support ON)
endif()
set(_kvikio_build_experimental_io OFF)
if(KvikIO_EXPERIMENTAL_IO OR _kvikio_build_io_uring_support)
  set(_kvikio_build_experimental_io ON)
endif()

# Warning flags for KvikIO's own targets (library, tests, benchmarks, examples, plugins). They are
# applied as PRIVATE compile options, so they never propagate to consumers of kvikio::kvikio.
set(KVIKIO_CXX_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  list(APPEND KVIKIO_CXX_FLAGS -Wall -Wextra -Wno-unknown-pragmas)
  if(KvikIO_WARNINGS_AS_ERRORS)
    list(APPEND KVIKIO_CXX_FLAGS -Werror)
  endif()
endif()
message(VERBOSE "KVIKIO: KVIKIO_CXX_FLAGS = '${KVIKIO_CXX_FLAGS}'.")

# ##################################################################################################
# * conda environment ------------------------------------------------------------------------------
rapids_cmake_support_conda_env(conda_env MODIFY_PREFIX_PATH)

# ##################################################################################################
# * dependencies -----------------------------------------------------------------------------------

rapids_cpm_init()

include(${rapids-cmake-dir}/cpm/rapids_logger.cmake)
rapids_cpm_rapids_logger(BUILD_EXPORT_SET kvikio-exports INSTALL_EXPORT_SET kvikio-exports)
create_logger_macros(KVIKIO "kvikio::default_logger()" include/kvikio)

rapids_find_package(
  Threads REQUIRED
  BUILD_EXPORT_SET kvikio-exports
  INSTALL_EXPORT_SET kvikio-exports
)

if(_kvikio_build_io_uring_http_support)
  if(KvikIO_USE_STATIC_OPENSSL)
    include(cmake/thirdparty/get_openssl.cmake)
  else()
    find_package(OpenSSL 3.0 REQUIRED COMPONENTS SSL Crypto)
  endif()
endif()

if(KvikIO_REMOTE_SUPPORT)
  include(cmake/thirdparty/get_libcurl.cmake)
  if(TARGET libcurl_static)
    set_target_properties(libcurl_static PROPERTIES POSITION_INDEPENDENT_CODE ON)
  endif()
  # KvikIO calls libcrypto directly for HMAC-SHA256 and base64. Wheel builds use the bundled static
  # OpenSSL, and HTTP transport builds already resolved OpenSSL >= 3.0 above.
  if(NOT KvikIO_USE_STATIC_OPENSSL AND NOT _kvikio_build_io_uring_http_support)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  endif()
endif()

# CUDA is now required
rapids_find_package(
  CUDAToolkit REQUIRED
  BUILD_EXPORT_SET kvikio-exports
  INSTALL_EXPORT_SET kvikio-exports
)
include(cmake/thirdparty/get_nvtx.cmake)

if(NOT TARGET CUDA::cuFile)
  set(cuFile_FOUND 0)
  message(
    WARNING "Cannot find cuFile - KvikIO will still work but won't use GPUDirect Storage (GDS)"
  )
else()
  set(cuFile_FOUND 1)

  # Check API support
  try_compile(
    cuFile_BATCH_API_FOUND SOURCE_FROM_CONTENT
    batch.cpp
    [[#include <cufile.h>
    int main() {
      cuFileBatchIOSetUp(nullptr, 0);
      return 0;
    }
    ]]
    LINK_LIBRARIES CUDA::cuFile rt ${CMAKE_DL_LIBS}
    OUTPUT_VARIABLE batch_output
  )
  message(STATUS "Found cuFile Batch API: ${cuFile_BATCH_API_FOUND}")
  if(NOT cuFile_BATCH_API_FOUND)
    message(FATAL_ERROR "Missing cuFile Batch API")
  endif()

  try_compile(
    cuFile_STREAM_API_FOUND SOURCE_FROM_CONTENT
    stream.cpp
    [[#include <cufile.h>
    int main() {
      CUfileHandle_t fh;
      CUstream stream;
      cuFileReadAsync(fh, nullptr, nullptr, nullptr, nullptr, nullptr, stream);
      return 0;
    }
    ]]
    LINK_LIBRARIES CUDA::cuFile rt ${CMAKE_DL_LIBS}
    OUTPUT_VARIABLE stream_output
  )
  message(STATUS "Found cuFile Stream API: ${cuFile_STREAM_API_FOUND}")
  if(NOT cuFile_STREAM_API_FOUND)
    message(FATAL_ERROR "Missing cuFile Stream API")
  endif()

  try_compile(
    cuFile_VERSION_API_FOUND SOURCE_FROM_CONTENT
    version.cpp
    [[#include <cufile.h>
    int main() {
      int version;
      cuFileGetVersion(&version);
      return 0;
    }
    ]]
    LINK_LIBRARIES CUDA::cuFile rt ${CMAKE_DL_LIBS}
    OUTPUT_VARIABLE version_output
  )
  message(STATUS "Found cuFile Version API: ${cuFile_VERSION_API_FOUND}")
endif()

include(cmake/thirdparty/get_thread_pool.cmake)

if(_kvikio_build_experimental_io)
  include(cmake/thirdparty/get_stdexec.cmake)
endif()

if(_kvikio_build_io_uring_support)
  # Finding liburing requires pkg-config because it ships no CMake package. Version >= 2.3 is
  # required because io_uring_reactor calls io_uring_get_events and io_uring_register_sync_cancel,
  # which were first exported in 2.3.
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(liburing REQUIRED IMPORTED_TARGET liburing>=2.3)
endif()

# ##################################################################################################
# * library targets --------------------------------------------------------------------------------

set(SOURCES
    "src/batch.cpp"
    "src/bounce_buffer.cpp"
    "src/buffer.cpp"
    "src/compat_mode.cpp"
    "src/compat_mode_manager.cpp"
    "src/http_status_codes.cpp"
    "src/cufile/config.cpp"
    "src/cufile/driver.cpp"
    "src/defaults.cpp"
    "src/error.cpp"
    "src/file_handle.cpp"
    "src/file_utils.cpp"
    "src/logger.cpp"
    "src/mmap.cpp"
    "src/observation.cpp"
    "src/statistics/counters.cpp"
    "src/statistics/summary.cpp"
    "src/detail/bounce_buffer_cache.cpp"
    "src/detail/concurrent_request_limiter.cpp"
    "src/detail/env.cpp"
    "src/detail/event.cpp"
    "src/detail/io_event_barrier.cpp"
    "src/detail/nvtx.cpp"
    "src/detail/observation_recorder.cpp"
    "src/detail/posix_io.cpp"
    "src/detail/stream.cpp"
    "src/detail/string_utils.cpp"
    "src/detail/utils.cpp"
    "src/shim/cuda.cpp"
    "src/shim/cufile.cpp"
    "src/shim/utils.cpp"
    "src/stream.cpp"
    "src/utils.cpp"
)

if(KvikIO_REMOTE_SUPPORT)
  list(
    APPEND
    SOURCES
    "src/azure.cpp"
    "src/hdfs.cpp"
    "src/remote_handle.cpp"
    "src/detail/azure_shared_key.cpp"
    "src/detail/crypto.cpp"
    "src/detail/curl_header_list.cpp"
    "src/detail/curl_share.cpp"
    "src/detail/http_retry.cpp"
    "src/detail/multi_poll_reactor.cpp"
    "src/detail/remote_callback.cpp"
    "src/detail/remote_handle.cpp"
    "src/detail/tls.cpp"
    "src/detail/transfer_plan.cpp"
    "src/detail/url.cpp"
    "src/shim/libcurl.cpp"
  )
endif()

if(_kvikio_build_experimental_io)
  set(_experimental_sources
      "src/experimental/io_context.cpp"
      "src/experimental/local_file.cpp"
      "src/experimental/read_request.cpp"
      "src/experimental/http/header_validation.cpp"
      "src/experimental/http/http_options.cpp"
      "src/experimental/http/uri_parser.cpp"
  )
  if(_kvikio_build_io_uring_support)
    list(
      APPEND
      _experimental_sources
      "src/experimental/io_uring/dynamic_staging.cpp"
      "src/experimental/io_uring/gpu_staging_planner.cpp"
      "src/experimental/io_uring/host_staging.cpp"
      "src/experimental/io_uring/io_uring_planner.cpp"
      "src/experimental/io_uring/io_uring_reactor.cpp"
      "src/experimental/io_uring/io_uring_ring.cpp"
      "src/experimental/io_uring/io_uring_transport.cpp"
      "src/experimental/io_uring/worker_cuda_context.cpp"
    )
  endif()
  if(_kvikio_build_io_uring_http_support)
    list(
      APPEND
      _experimental_sources
      "src/experimental/http/errc.cpp"
      "src/experimental/http/http_object.cpp"
      "src/experimental/http/http_reactor.cpp"
      "src/experimental/http/http_transport.cpp"
      "src/experimental/http/codec/chunked_decoder.cpp"
      "src/experimental/http/codec/classify.cpp"
      "src/experimental/http/codec/content_range.cpp"
      "src/experimental/http/codec/iovec_sink.cpp"
      "src/experimental/http/codec/request_head.cpp"
      "src/experimental/http/codec/response_parser.cpp"
      "src/experimental/http/net/dns_resolver.cpp"
      "src/experimental/http/net/shared_services.cpp"
      "src/experimental/http/net/tls_stream.cpp"
      "src/experimental/http/net/uring_transport.cpp"
      "src/experimental/http/placement/net_topology.cpp"
      "src/experimental/http/placement/reactor_placement.cpp"
      "src/experimental/http/s3/list_parser.cpp"
      "src/experimental/http/s3/object_store_lister.cpp"
      "src/experimental/http/s3/sigv4.cpp"
      "src/experimental/http/s3/sigv4_authorizer.cpp"
      "src/experimental/http/tls/evp_aead.cpp"
      "src/experimental/http/tls/key_schedule.cpp"
      "src/experimental/http/tls/ktls.cpp"
      "src/experimental/http/tls/openssl_context.cpp"
      "src/experimental/http/tls/openssl_session.cpp"
      "src/experimental/http/tls/openssl_session_cache.cpp"
      "src/experimental/http/tls/openssl_trust_store.cpp"
      "src/experimental/http/tls/record_opener.cpp"
      "src/experimental/http/tls/tls.cpp"
    )
  endif()
  # Compile experimental sources with hidden default visibility so only explicitly exported public
  # API classes appear in libkvikio.so's dynamic symbol table, while white-box tests can link the
  # object files directly.
  add_library(kvikio_experimental_objects OBJECT ${_experimental_sources})
  target_include_directories(
    kvikio_experimental_objects
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/include"
            "${CMAKE_CURRENT_SOURCE_DIR}/src" ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_compile_definitions(
    kvikio_experimental_objects
    PRIVATE "KVIKIO_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${KVIKIO_LOGGING_LEVEL}"
            $<$<BOOL:${cuFile_FOUND}>:KVIKIO_CUFILE_FOUND>
            $<$<BOOL:${cuFile_VERSION_API_FOUND}>:KVIKIO_CUFILE_VERSION_API_FOUND>
            KVIKIO_EXPERIMENTAL_IO_FOUND
            $<$<BOOL:${_kvikio_build_io_uring_support}>:KVIKIO_IO_URING_FOUND>
            $<$<BOOL:${_kvikio_build_io_uring_http_support}>:KVIKIO_IO_URING_HTTP_FOUND>
  )
  target_compile_options(
    kvikio_experimental_objects PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>"
  )
  target_link_libraries(
    kvikio_experimental_objects
    PRIVATE Threads::Threads
            STDEXEC::stdexec
            rapids_logger::rapids_logger
            $<$<BOOL:${_kvikio_build_io_uring_support}>:PkgConfig::liburing>
            $<$<BOOL:${_kvikio_build_io_uring_http_support}>:OpenSSL::SSL>
            $<$<BOOL:${_kvikio_build_io_uring_http_support}>:OpenSSL::Crypto>
  )
  set_target_properties(
    kvikio_experimental_objects
    PROPERTIES CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CXX_VISIBILITY_PRESET hidden
               VISIBILITY_INLINES_HIDDEN ON
               POSITION_INDEPENDENT_CODE ON
  )
  list(APPEND SOURCES $<TARGET_OBJECTS:kvikio_experimental_objects>)
endif()

add_library(kvikio ${SOURCES})

# To avoid symbol conflicts when statically linking to libcurl.a (see get_libcurl.cmake) and its
# dependency OpenSSL, we exclude them when building libkvikio.so. This way, libkvikio.so will not
# expose any OpenSSL symbols that could conflict with downstream users like CPython that also links
# to (another version of) OpenSSL.
target_link_options(kvikio PRIVATE "LINKER:--exclude-libs,ALL")

add_library(kvikio::kvikio ALIAS kvikio)

target_include_directories(
  kvikio
  PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
         "$<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>"
         "$<BUILD_INTERFACE:${CUDAToolkit_INCLUDE_DIRS}>"
  INTERFACE "$<INSTALL_INTERFACE:include>"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

# Define logging level
target_compile_definitions(
  kvikio PRIVATE "KVIKIO_LOG_ACTIVE_LEVEL=RAPIDS_LOGGER_LOG_LEVEL_${KVIKIO_LOGGING_LEVEL}"
)

target_compile_options(kvikio PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${KVIKIO_CXX_FLAGS}>")

# Notice, we do not link to cuda or cufile since KvikIO opens them manually using `dlopen()`.
target_link_libraries(
  kvikio
  PUBLIC Threads::Threads
         BS::thread_pool
         $<$<BOOL:${_kvikio_build_experimental_io}>:STDEXEC::stdexec>
         ${CMAKE_DL_LIBS}
         $<TARGET_NAME_IF_EXISTS:nvtx3::nvtx3-cpp>
         rapids_logger::rapids_logger
)

if(KvikIO_REMOTE_SUPPORT)
  target_link_libraries(kvikio PRIVATE $<TARGET_NAME_IF_EXISTS:CURL::libcurl> OpenSSL::Crypto)
endif()

if(_kvikio_build_io_uring_support)
  # liburing is a link-only dependency of the static library (see the final code block of the
  # package config).
  target_link_libraries(kvikio PRIVATE PkgConfig::liburing)
endif()

if(_kvikio_build_io_uring_http_support)
  # OpenSSL::SSL and OpenSSL::Crypto are link-only dependencies of the static library (see the final
  # code block of the package config).
  target_link_libraries(kvikio PRIVATE OpenSSL::SSL OpenSSL::Crypto)
endif()

target_compile_definitions(
  kvikio
  PUBLIC $<$<BOOL:${KvikIO_REMOTE_SUPPORT}>:KVIKIO_LIBCURL_FOUND>
         $<$<BOOL:${cuFile_FOUND}>:KVIKIO_CUFILE_FOUND>
         $<$<BOOL:${cuFile_VERSION_API_FOUND}>:KVIKIO_CUFILE_VERSION_API_FOUND>
         $<$<BOOL:${_kvikio_build_experimental_io}>:KVIKIO_EXPERIMENTAL_IO_FOUND>
         $<$<BOOL:${_kvikio_build_io_uring_support}>:KVIKIO_IO_URING_FOUND>
         $<$<BOOL:${_kvikio_build_io_uring_http_support}>:KVIKIO_IO_URING_HTTP_FOUND>
)

set_target_properties(
  kvikio
  PROPERTIES BUILD_RPATH "\$ORIGIN"
             INSTALL_RPATH "\$ORIGIN"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
             INTERFACE_POSITION_INDEPENDENT_CODE ON
)

# ##################################################################################################
# * add benchmarks --------------------------------------------------------------------------------

if(KvikIO_BUILD_BENCHMARKS)
  # Find or install GoogleBench
  include(${rapids-cmake-dir}/cpm/gbench.cmake)
  rapids_cpm_gbench(BUILD_STATIC)

  add_subdirectory(benchmarks)
endif()

# ##################################################################################################
# * add examples -----------------------------------------------------------------------------------

# optionally build examples
if(KvikIO_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# ##################################################################################################
# * add Nsight Systems plugin ----------------------------------------------------------------------

if(KvikIO_BUILD_NSYS_PLUGIN)
  add_subdirectory(nsys_plugins/nic)
endif()

if(KvikIO_BUILD_TESTS AND CMAKE_PROJECT_NAME STREQUAL PROJECT_NAME)
  include(cmake/thirdparty/get_gtest.cmake)

  # include CTest module -- automatically calls enable_testing()
  include(CTest)

  # Always print verbose output when tests fail if run using `make test`.
  list(APPEND CMAKE_CTEST_ARGUMENTS "--output-on-failure")
  add_subdirectory(tests)
endif()

# ##################################################################################################
# * install targets --------------------------------------------------------------------------------

rapids_cmake_install_lib_dir(lib_dir)
include(CPack)
include(GNUInstallDirs)

set(CMAKE_INSTALL_DEFAULT_COMPONENT_NAME kvikio)

install(
  TARGETS kvikio
  DESTINATION ${lib_dir}
  EXPORT kvikio-exports
)

if(_kvikio_build_experimental_io)
  install(DIRECTORY include/kvikio/ DESTINATION include/kvikio)
else()
  install(
    DIRECTORY include/kvikio/
    DESTINATION include/kvikio
    PATTERN "experimental" EXCLUDE
  )
endif()
install(FILES ${KvikIO_BINARY_DIR}/include/kvikio/version_config.hpp DESTINATION include/kvikio)

set(doc_string
    [=[
Provide targets for KvikIO.
]=]
)

set(final_code_string
    "
set(KvikIO_CUFILE_SUPPORT [=[${cuFile_FOUND}]=])
set(KvikIO_REMOTE_SUPPORT [=[${KvikIO_REMOTE_SUPPORT}]=])
set(KvikIO_EXPERIMENTAL_IO [=[${_kvikio_build_experimental_io}]=])
set(KvikIO_IO_URING_SUPPORT [=[${_kvikio_build_io_uring_support}]=])
set(KvikIO_IO_URING_HTTP_SUPPORT [=[${_kvikio_build_io_uring_http_support}]=])
set(KvikIO_BUILT_SHARED [=[${BUILD_SHARED_LIBS}]=])
"
)
string(
  APPEND
  final_code_string
  [=[
find_package(CUDAToolkit REQUIRED QUIET)
target_include_directories(kvikio::kvikio INTERFACE ${CUDAToolkit_INCLUDE_DIRS})

if(KvikIO_CUFILE_SUPPORT AND NOT TARGET CUDA::cuFile)
  message(FATAL_ERROR "Compiled with cuFile support but cuFile not found")
endif()

if(NOT KvikIO_BUILT_SHARED)
  # A static libkvikio with the io_uring transport links liburing into its consumers.
  if(KvikIO_IO_URING_SUPPORT AND NOT TARGET PkgConfig::liburing)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(liburing REQUIRED IMPORTED_TARGET liburing>=2.3)
  endif()

  # A static libkvikio with the io_uring HTTP transport links OpenSSL >= 3.0 into its consumers.
  # Always invoke find_package(OpenSSL 3.0 ...) so version >= 3.0 is enforced even if a consumer
  # already created older OpenSSL::SSL / OpenSSL::Crypto targets.
  if(KvikIO_IO_URING_HTTP_SUPPORT)
    find_package(OpenSSL 3.0 REQUIRED COMPONENTS SSL Crypto)
  endif()

  if(KvikIO_REMOTE_SUPPORT)
    if(NOT TARGET OpenSSL::Crypto)
      find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    endif()
    if(NOT TARGET CURL::libcurl)
      find_package(CURL REQUIRED)
    endif()
  endif()
endif()
]=]
)

rapids_export(
  INSTALL kvikio
  EXPORT_SET kvikio-exports
  GLOBAL_TARGETS kvikio
  NAMESPACE kvikio::
  DOCUMENTATION doc_string
  FINAL_CODE_BLOCK final_code_string
)

rapids_export(
  BUILD kvikio
  EXPORT_SET kvikio-exports
  GLOBAL_TARGETS kvikio
  NAMESPACE kvikio::
  DOCUMENTATION doc_string
  FINAL_CODE_BLOCK final_code_string
)
