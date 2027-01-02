# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# This function finds libcurl and sets any additional necessary environment variables.
function(find_and_configure_libcurl)
  # Keep the native/conda floor low enough for environments using older ICU builds. Wheels override
  # this default because they bundle curl rather than use the conda package.
  set(KvikIO_CURL_VERSION
      8.13.0
      CACHE STRING "Minimum curl version and CPM source version"
  )
  string(REPLACE "." "_" curl_tag_version "${KvikIO_CURL_VERSION}")

  if(KvikIO_USE_STATIC_OPENSSL)
    # This function-local setting ensures curl uses the same private TLS backend.
    set(CPM_DOWNLOAD_ALL ON)
    if(NOT _kvikio_static_openssl_resolved)
      include(${CMAKE_CURRENT_LIST_DIR}/get_openssl.cmake)
    endif()
  endif()

  include(${rapids-cmake-dir}/cpm/find.cmake)

  # Work around https://github.com/curl/curl/issues/15351
  if(DEFINED CACHE{BUILD_TESTING})
    set(CACHE_HAS_BUILD_TESTING $CACHE{BUILD_TESTING})
  endif()

  rapids_cpm_find(
    CURL ${KvikIO_CURL_VERSION}
    GLOBAL_TARGETS libcurl
    CPM_ARGS
    GIT_REPOSITORY https://github.com/curl/curl
    GIT_TAG curl-${curl_tag_version}
    OPTIONS "BUILD_CURL_EXE OFF" "BUILD_SHARED_LIBS OFF" "BUILD_TESTING OFF" "CURL_USE_LIBPSL OFF"
            "CURL_DISABLE_LDAP ON" "CMAKE_POSITION_INDEPENDENT_CODE ON"
    EXCLUDE_FROM_ALL YES # Don't install libcurl.a (only needed when building libkvikio.so)
  )
  if(DEFINED CACHE_HAS_BUILD_TESTING)
    set(BUILD_TESTING
        ${CACHE_HAS_BUILD_TESTING}
        CACHE BOOL "" FORCE
    )
  else()
    unset(BUILD_TESTING CACHE)
  endif()
endfunction()

find_and_configure_libcurl()
