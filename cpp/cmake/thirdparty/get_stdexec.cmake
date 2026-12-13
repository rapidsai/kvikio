# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# Generate stdexec_version_config.hpp to match stdexec's own install layout.
function(write_stdexec_version_file path version)
  include(${rapids-cmake-dir}/cmake/write_version_file.cmake)
  set(PROJECT_NAME STDEXEC)
  string(REPLACE "." ";" _version_parts "${version}")
  list(GET _version_parts 0 PROJECT_VERSION_MAJOR)
  list(GET _version_parts 1 PROJECT_VERSION_MINOR)
  list(GET _version_parts 2 PROJECT_VERSION_PATCH)
  rapids_cmake_write_version_file("${path}")
endfunction()

# Prefer a pre-installed stdexec (`find_package(stdexec 0.11.0)` via `rapids_cpm_find`); when none
# is installed, mirror `rapids_cpm_bs_thread_pool`: fetch headers with `DOWNLOAD_ONLY` (skipping
# stdexec's own CMakeLists.txt, which probes optional TBB/Catch2/modules), synthesize the same
# `STDEXEC::stdexec` compiler flags, and export/install it alongside KvikIO.
function(find_and_configure_stdexec)
  set(version 0.11.0)

  include(${rapids-cmake-dir}/cpm/find.cmake)
  rapids_cpm_find(
    stdexec ${version}
    GLOBAL_TARGETS STDEXEC::stdexec
    BUILD_EXPORT_SET kvikio-exports
    INSTALL_EXPORT_SET kvikio-exports
    CPM_ARGS
    GIT_REPOSITORY https://github.com/NVIDIA/stdexec.git
    GIT_TAG v${version}
    GIT_SHALLOW TRUE
    DOWNLOAD_ONLY YES
  )

  if(stdexec_ADDED AND NOT TARGET kvikio_stdexec)
    include(GNUInstallDirs)
    set(_version_dir "${CMAKE_CURRENT_BINARY_DIR}/stdexec/include")
    write_stdexec_version_file("${_version_dir}/stdexec_version_config.hpp" ${version})

    add_library(kvikio_stdexec INTERFACE)
    target_include_directories(
      kvikio_stdexec SYSTEM
      INTERFACE "$<BUILD_INTERFACE:${stdexec_SOURCE_DIR}/include>"
                "$<BUILD_INTERFACE:${_version_dir}>"
                "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
    )
    target_link_libraries(kvikio_stdexec INTERFACE Threads::Threads)
    target_compile_features(kvikio_stdexec INTERFACE cxx_std_20)
    # Match stdexec v0.11.0's own CMakeLists.txt compiler options on `STDEXEC::stdexec`.
    target_compile_options(
      kvikio_stdexec
      INTERFACE
        $<$<COMPILE_LANG_AND_ID:CXX,GNU>:-fcoroutines;-fconcepts-diagnostics-depth=10>
        $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/Zc:__cplusplus;/Zc:preprocessor;/Zc:externConstexpr>
        $<$<COMPILE_LANG_AND_ID:CXX,MSVC>:/bigobj>
    )
    set_property(TARGET kvikio_stdexec PROPERTY EXPORT_NAME stdexec)
    install(TARGETS kvikio_stdexec EXPORT stdexec-targets)

    include(${rapids-cmake-dir}/export/export.cmake)
    include(${rapids-cmake-dir}/export/find_package_root.cmake)
    rapids_export(
      BUILD stdexec
      VERSION ${version}
      EXPORT_SET stdexec-targets
      GLOBAL_TARGETS stdexec
      NAMESPACE STDEXEC::
    )
    rapids_export_find_package_root(
      BUILD stdexec [=[${CMAKE_CURRENT_LIST_DIR}]=] EXPORT_SET kvikio-exports
    )

    install(DIRECTORY "${stdexec_SOURCE_DIR}/include/stdexec"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )
    # exec/asio needs Asio, which stdexec's own install puts in a separate target.
    install(
      DIRECTORY "${stdexec_SOURCE_DIR}/include/exec"
      DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
      PATTERN "asio" EXCLUDE
    )
    install(FILES "${_version_dir}/stdexec_version_config.hpp"
            DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    # Install the stdexec CMake package directly under the default component (`kvikio`) rather than
    # `rapids_export(INSTALL stdexec ...)`, which hardcodes `COMPONENT stdexec` and would be omitted
    # by `cmake --install --component kvikio`.
    include(CMakePackageConfigHelpers)
    rapids_cmake_install_lib_dir(_stdexec_lib_dir)
    set(_stdexec_cmake_dir "${_stdexec_lib_dir}/cmake/stdexec")
    set(_stdexec_export_dir "${CMAKE_CURRENT_BINARY_DIR}/stdexec/cmake")
    file(
      WRITE "${_stdexec_export_dir}/stdexec-config.cmake"
      [=[
include(CMakeFindDependencyMacro)
find_dependency(Threads)
include("${CMAKE_CURRENT_LIST_DIR}/stdexec-targets.cmake")
if(TARGET STDEXEC::stdexec)
  get_target_property(_stdexec_global STDEXEC::stdexec IMPORTED_GLOBAL)
  if(NOT _stdexec_global)
    set_target_properties(STDEXEC::stdexec PROPERTIES IMPORTED_GLOBAL TRUE)
  endif()
endif()
]=]
    )
    write_basic_package_version_file(
      "${_stdexec_export_dir}/stdexec-config-version.cmake"
      VERSION ${version}
      COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT
    )
    install(
      EXPORT stdexec-targets
      NAMESPACE STDEXEC::
      DESTINATION "${_stdexec_cmake_dir}"
    )
    install(
      FILES "${_stdexec_export_dir}/stdexec-config.cmake"
            "${_stdexec_export_dir}/stdexec-config-version.cmake"
      DESTINATION "${_stdexec_cmake_dir}"
    )
    rapids_export_find_package_root(
      INSTALL stdexec [=[${CMAKE_CURRENT_LIST_DIR}/../stdexec]=] EXPORT_SET kvikio-exports
    )
  endif()

  if(NOT TARGET STDEXEC::stdexec AND TARGET kvikio_stdexec)
    add_library(STDEXEC::stdexec ALIAS kvikio_stdexec)
  endif()
endfunction()

find_and_configure_stdexec()
