#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

rapids-logger "Generate C++ io_uring testing dependencies"
rapids-dependency-file-generator \
  --output conda \
  --file-key test_cpp_io_uring \
  --matrix "cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch)" \
  | tee env.yaml

rapids-mamba-retry env create --yes -f env.yaml -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

rapids-print-env

if command -v rapids-configure-sccache >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source rapids-configure-sccache
fi

# Share CPM downloads (stdexec, gtest) across the builds below so stdexec is downloaded only once.
export CPM_SOURCE_CACHE="${PWD}/cpp/.cpm-cache"

ctest_log=$(mktemp)
gpu_stage_root=$(mktemp -d)
install_prefix=$(mktemp -d)
consumer_dir=$(mktemp -d)
trap 'rm -rf "${ctest_log}" "${gpu_stage_root}" "${install_prefix}" "${consumer_dir}"' EXIT

gpu_artifact_dir="${PWD}/cpp/io-uring-gpu-test-artifacts"
rm -rf "${gpu_artifact_dir}"
mkdir -p "${gpu_artifact_dir}"

stage_gpu_test_variant() {
  local variant="$1"
  local build_dir="$2"
  local stage_dir="${gpu_stage_root}/${variant}"
  mkdir -p "${stage_dir}/gtests"

  cp -a "${build_dir}"/libkvikio.so* "${stage_dir}/"

  # Keep discovery in the pipefail pipeline so partial ctest output cannot be staged.
  local tests_list="${stage_dir}/tests.list"
  ctest --test-dir "${build_dir}" -L '^experimental_io_gpu$' -N \
    | sed -nE 's/^[[:space:]]*Test[[:space:]]+#[0-9]+:[[:space:]]+([^[:space:]]+).*$/\1/p' \
    | sed '/^generate_resource_spec$/d' > "${tests_list}"

  local test_name
  for test_name in IO_HOST_STAGING_TEST IO_CONTEXT_GPU_TEST IO_URING_GPU_REACTOR_TEST IO_GPU_ALLOC_TEST HTTP_GPU_READ_TEST; do
    if [[ $(grep -Fxc "${test_name}" "${tests_list}") != 1 ]]; then
      echo "ERROR: expected exactly one ${test_name} in ${tests_list}." >&2
      exit 1
    fi
  done
  while IFS= read -r test_name; do
    if [[ ! -x "${build_dir}/gtests/${test_name}" ]]; then
      echo "ERROR: experimental_io_gpu test '${test_name}' was not built at '${build_dir}/gtests/${test_name}'." >&2
      exit 1
    fi
    cp -a "${build_dir}/gtests/${test_name}" "${stage_dir}/gtests/"
  done < "${tests_list}"
}

assert_no_dt_needed() {
  local lib_path="$1"
  local forbidden_regex="$2"
  local label="$3"
  local needed
  needed=$("${READELF:-readelf}" -d "${lib_path}" | awk '/\(NEEDED\)/ { print $NF }')
  if grep -Eq "${forbidden_regex}" <<< "${needed}"; then
    echo "ERROR: ${label} (${lib_path}) has unexpected DT_NEEDED entries:" >&2
    printf '%s\n' "${needed}" >&2
    exit 1
  fi
}

assert_no_internal_symbol_leaks() {
  local lib_path="$1"
  local leaks
  leaks=$(
    "${NM:-nm}" -DC --defined-only "${lib_path}" \
      | grep -E 'for_testing|experimental::detail::(http|tls|net|s3|codec|placement|Http|IoUring|HostStaging|LocalFile|WorkerCuda|RemoteObject)' \
      || true
  )
  if [[ -n "${leaks}" ]]; then
    echo "ERROR: ${lib_path} leaked internal experimental symbols:" >&2
    printf '%s\n' "${leaks}" >&2
    exit 1
  fi
}

verify_static_http_consumer() {
  local label="$1"
  local use_static_openssl="$2"
  local remote_support="$3"
  local build_dir="cpp/build-static-${label}"
  local prefix_dir curl_prefix src_dir bld_dir
  prefix_dir=$(mktemp -d)
  curl_prefix=$(mktemp -d)
  src_dir=$(mktemp -d)
  bld_dir=$(mktemp -d)

  rapids-logger "Build static libkvikio and link external consumer (${label}: STATIC_OPENSSL=${use_static_openssl}, REMOTE=${remote_support})"
  cmake -S cpp -B "${build_dir}" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DBUILD_SHARED_LIBS=OFF \
    -DKvikIO_WARNINGS_AS_ERRORS=ON \
    -DKvikIO_IO_URING_HTTP_SUPPORT=ON \
    -DKvikIO_USE_STATIC_OPENSSL="${use_static_openssl}" \
    -DKvikIO_REMOTE_SUPPORT="${remote_support}" \
    -DKvikIO_BUILD_EXAMPLES=OFF \
    -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
    -DKvikIO_BUILD_TESTS=OFF

  cmake --build "${build_dir}" --target kvikio
  cmake --install "${build_dir}" --prefix "${prefix_dir}"

  cat > "${src_dir}/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.26)
project(kvikio_static_http_consumer LANGUAGES CXX)
find_package(kvikio REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE kvikio::kvikio)
EOF
  cat > "${src_dir}/main.cpp" <<'EOF'
#include <unistd.h>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <stdexec/execution.hpp>
#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#ifndef KVIKIO_EXPERIMENTAL_IO_FOUND
#error "KVIKIO_EXPERIMENTAL_IO_FOUND must be defined"
#endif
#ifndef KVIKIO_IO_URING_FOUND
#error "KVIKIO_IO_URING_FOUND must be defined"
#endif
#ifndef KVIKIO_IO_URING_HTTP_FOUND
#error "KVIKIO_IO_URING_HTTP_FOUND must be defined"
#endif
int main() {
  namespace kx = kvikio::experimental;
  auto const path = std::filesystem::temp_directory_path() /
                    ("kvikio_static_http_smoke_" + std::to_string(static_cast<long>(::getpid())) +
                     ".bin");
  std::string const payload = "kvikio-static-http-consumer-check";
  {
    std::ofstream out(path, std::ios::binary);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }
  kx::IoContextOptions opts{};
  opts.enable_local = true;
  opts.http         = kx::HttpOptions{};
  opts.http->num_reactors = 1;
  opts.http->max_connections = 2;
  opts.http->authorizer = std::make_shared<kx::SigV4HeaderAuthorizer>(
    kx::S3Credentials{"ak", "sk", {}}, "us-east-1", "http://127.0.0.1:1");
  opts.http->validate();
  (void)kx::planned_http_reactor_cpus(*opts.http);
  kx::IoContext ctx{opts};
  assert(ctx.supports(path.string()));
  assert(ctx.supports("s3://bucket/key"));
  assert(ctx.supports("https://example.invalid/object"));
  auto obj = ctx.open(path.string());
  std::vector<char> buf(payload.size(), '\0');
  auto res = stdexec::sync_wait(ctx.read(obj, {{0, buf.size()}, buf.data()}));
  assert(res.has_value() && std::get<0>(*res) == payload.size());
  assert(std::string(buf.data(), buf.size()) == payload);
  auto done = stdexec::sync_wait(ctx.close());
  std::filesystem::remove(path);
  return done.has_value() ? 0 : 1;
}
EOF

  local -a consumer_cmake_args=(
    -S "${src_dir}"
    -B "${bld_dir}"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Debug
  )
  local prefix_path="${prefix_dir}"
  if [[ "${use_static_openssl}" == "ON" ]]; then
    if [[ "${remote_support}" == "ON" && -d "${build_dir}/_deps/curl-build" ]]; then
      cmake --install "${build_dir}/_deps/curl-build" --prefix "${curl_prefix}"
      prefix_path="${prefix_path};${curl_prefix}"
    fi
    consumer_cmake_args+=(
      -DOPENSSL_USE_STATIC_LIBS=ON
      "-DOPENSSL_ROOT_DIR=${PWD}/${build_dir}/_deps/openssl-install"
    )
  fi
  consumer_cmake_args+=("-DCMAKE_PREFIX_PATH=${prefix_path};${CONDA_PREFIX}")

  cmake "${consumer_cmake_args[@]}"
  cmake --build "${bld_dir}"
  LD_LIBRARY_PATH="${prefix_dir}/lib:${prefix_dir}/lib64:${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    "${bld_dir}/consumer"

  rm -rf "${build_dir}" "${prefix_dir}" "${curl_prefix}" "${src_dir}" "${bld_dir}"
}

rapids-logger "Build KvikIO (Release) with io_uring HTTP and remote support"
cmake -S cpp -B cpp/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_IO_URING_HTTP_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=ON \
  -DKvikIO_BUILD_EXAMPLES=ON \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

cmake --build cpp/build \
  --target kvikio_experimental_tests

assert_no_internal_symbol_leaks cpp/build/libkvikio.so
stage_gpu_test_variant release cpp/build

if [[ -x cpp/build/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE ]]; then
  rapids-logger "Run experimental IoContext example"
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    cpp/build/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE
fi

rapids-logger "Run io_uring + HTTP C++ tests (Release)"
LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    | tee "${ctest_log}"

if grep -Fq "io_uring_setup is not allowed here" "${ctest_log}"; then
  echo "ERROR: io_uring tests were skipped because io_uring_setup is not allowed in this container." >&2
  exit 1
fi

rapids-logger "Verify cmake --install and external find_package(kvikio) Debug-vs-Release consumer"
cmake --install cpp/build --prefix "${install_prefix}"
cat > "${consumer_dir}/CMakeLists.txt" <<'EOF'
cmake_minimum_required(VERSION 3.26)
project(kvikio_exp_consumer LANGUAGES CXX)
find_package(kvikio REQUIRED)
add_executable(consumer main.cpp)
target_link_libraries(consumer PRIVATE kvikio::kvikio)
EOF
if [[ -x cpp/build/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE ]]; then
  cat > "${consumer_dir}/main.cpp" <<'EOF'
#include <unistd.h>
#include <cassert>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>
#include <stdexec/execution.hpp>
#include <kvikio/experimental/http_options.hpp>
#include <kvikio/experimental/io_context.hpp>
#ifndef KVIKIO_IO_URING_HTTP_FOUND
#error "KVIKIO_IO_URING_HTTP_FOUND must be defined"
#endif
int main() {
  namespace kx = kvikio::experimental;
  auto const path = std::filesystem::temp_directory_path() /
                    ("kvikio_exp_install_smoke_" + std::to_string(static_cast<long>(::getpid())) +
                     ".bin");
  std::string const payload = "kvikio-experimental-abi-check";
  {
    std::ofstream out(path, std::ios::binary);
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }
  kx::IoContextOptions opts{};
  opts.enable_local = true;
  opts.http         = kx::HttpOptions{};
  opts.http->num_reactors = 1;
  opts.http->max_connections = 2;
  opts.http->authorizer = std::make_shared<kx::SigV4HeaderAuthorizer>(
    kx::S3Credentials{"ak", "sk", {}}, "us-east-1", "http://127.0.0.1:1");
  opts.http->validate();
  (void)kx::planned_http_reactor_cpus(*opts.http);
  kx::IoContext ctx{opts};
  assert(ctx.supports(path.string()));
  assert(ctx.supports("s3://bucket/key"));
  assert(ctx.supports("https://example.invalid/object"));
  auto obj = ctx.open(path.string());
  std::vector<char> buf(payload.size(), '\0');
  auto res = stdexec::sync_wait(ctx.read(obj, {{0, buf.size()}, buf.data()}));
  assert(res.has_value() && std::get<0>(*res) == payload.size());
  assert(std::string(buf.data(), buf.size()) == payload);
  auto done = stdexec::sync_wait(ctx.close());
  std::filesystem::remove(path);
  return done.has_value() ? 0 : 1;
}
EOF
else
  cat > "${consumer_dir}/main.cpp" <<'EOF'
#include <cassert>
#include <stdexec/execution.hpp>
#include <kvikio/version_config.hpp>
#ifndef KVIKIO_EXPERIMENTAL_IO_FOUND
#error "KVIKIO_EXPERIMENTAL_IO_FOUND must be defined"
#endif
#ifndef KVIKIO_IO_URING_FOUND
#error "KVIKIO_IO_URING_FOUND must be defined"
#endif
#ifndef KVIKIO_IO_URING_HTTP_FOUND
#error "KVIKIO_IO_URING_HTTP_FOUND must be defined"
#endif
int main() {
  auto res = stdexec::sync_wait(stdexec::just(42));
  assert(res.has_value() && std::get<0>(*res) == 42);
  return 0;
}
EOF
fi
cmake -S "${consumer_dir}" -B "${consumer_dir}/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_PREFIX_PATH="${install_prefix};${CONDA_PREFIX}"
cmake --build "${consumer_dir}/build"
LD_LIBRARY_PATH="${install_prefix}/lib:${install_prefix}/lib64:${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  "${consumer_dir}/build/consumer"

rapids-logger "Build and run io_uring + HTTP C++ tests (Debug, logging compiled out)"
cmake -S cpp -B cpp/build-debug -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DKVIKIO_LOGGING_LEVEL=OFF \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_IO_URING_HTTP_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

# IO_ALLOC_TEST, HTTP_CONTROL_OOM_TEST, and IoGpuAllocTest require an optimized build without
# sanitizer allocator interceptors; IoGpuAllocLifetimeTest runs in Debug/ASan too.
cmake --build cpp/build-debug \
  --target kvikio_experimental_asan_tests

stage_gpu_test_variant debug cpp/build-debug

LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-debug \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    -E '^(IO_ALLOC_TEST|HTTP_CONTROL_OOM_TEST)$'

# GCC emits false-positive -Wmaybe-uninitialized in libstdc++ <regex> under -O2 -fsanitize=address;
# Release, Debug, and exp-only builds already enforce -DKvikIO_WARNINGS_AS_ERRORS=ON.
rapids-logger "Build and run io_uring + HTTP C++ tests under ASan + UBSan"
cmake -S cpp -B cpp/build-asan -G Ninja \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined" \
  -DKvikIO_WARNINGS_AS_ERRORS=OFF \
  -DKvikIO_IO_URING_HTTP_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

cmake --build cpp/build-asan \
  --target kvikio_experimental_asan_tests

stage_gpu_test_variant asan cpp/build-asan

ASAN_OPTIONS=detect_leaks=0 \
UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-asan \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    -E '^(IO_ALLOC_TEST|HTTP_CONTROL_OOM_TEST)$'

rapids-logger "Build and run io_uring + HTTP CPU C++ tests under TSan"
cmake -S cpp -B cpp/build-tsan -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON \
  -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread" \
  -DCMAKE_SHARED_LINKER_FLAGS="-fsanitize=thread" \
  -DKvikIO_WARNINGS_AS_ERRORS=OFF \
  -DKvikIO_IO_URING_HTTP_SUPPORT=ON \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

mapfile -t tsan_targets < <(
  ctest --test-dir cpp/build-tsan -L '^experimental_io$' -E '^(IO_ALLOC_TEST|HTTP_CONTROL_OOM_TEST)$' -N \
    | sed -nE 's/^[[:space:]]*Test[[:space:]]+#[0-9]+:[[:space:]]+([^[:space:]]+).*$/\1/p' \
    | sed '/^generate_resource_spec$/d'
)
if [[ "${#tsan_targets[@]}" -eq 0 ]]; then
  echo "ERROR: discovered 0 TSan experimental_io targets." >&2
  exit 1
fi
cmake --build cpp/build-tsan --target "${tsan_targets[@]}"

TSAN_OPTIONS=halt_on_error=1 \
LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-tsan \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$' \
    -E '^(IO_ALLOC_TEST|HTTP_CONTROL_OOM_TEST)$'
rm -rf cpp/build-tsan

rapids-logger "Verify default-off build adds zero liburing/OpenSSL DT_NEEDED dependencies"
cmake -S cpp -B cpp/build-default-off -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_EXPERIMENTAL_IO=OFF \
  -DKvikIO_IO_URING_SUPPORT=OFF \
  -DKvikIO_IO_URING_HTTP_SUPPORT=OFF \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=OFF
cmake --build cpp/build-default-off --target kvikio
assert_no_dt_needed cpp/build-default-off/libkvikio.so 'lib(uring|ssl|crypto)\.so' "default-off"
rm -rf cpp/build-default-off

rapids-logger "Verify io-uring-only build adds zero OpenSSL DT_NEEDED dependencies and passes local CPU tests"
cmake -S cpp -B cpp/build-io-uring-only -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_EXPERIMENTAL_IO=OFF \
  -DKvikIO_IO_URING_SUPPORT=ON \
  -DKvikIO_IO_URING_HTTP_SUPPORT=OFF \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=OFF \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON
cmake --build cpp/build-io-uring-only --target kvikio kvikio_experimental_tests
assert_no_dt_needed cpp/build-io-uring-only/libkvikio.so 'lib(ssl|crypto)\.so' "io-uring-only"
LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-io-uring-only \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$'
rm -rf cpp/build-io-uring-only

verify_static_http_consumer openssl-shared-remote-off OFF OFF
verify_static_http_consumer openssl-shared-remote-on OFF ON
verify_static_http_consumer openssl-static-remote-off ON OFF
verify_static_http_consumer openssl-static-remote-on ON ON

rapids-logger "Package io_uring + HTTP GPU test artifacts for GPU runner"
tar -czf "${gpu_artifact_dir}/io-uring-gpu-tests.tar.gz" \
  -C "${gpu_stage_root}" \
  release debug asan
ls -lh "${gpu_artifact_dir}/io-uring-gpu-tests.tar.gz"

# Keep this build last. Remove only liburing from the disposable CI environment without
# re-solving the other dependencies or relying on cached channel metadata.
rapids-logger "Remove liburing and check that the toolchain can no longer find it"
# conda remove reactivates the environment. CUDA activation hooks can read unset variables.
set +u
conda remove --yes --offline --force-remove liburing
set -u
if pkg-config --exists liburing ||
  "${CXX}" -E -x c++ -include liburing.h /dev/null &>/dev/null ||
  "${CXX}" -x c++ - -luring -o /dev/null <<< 'int main() {}' 2>/dev/null; then
  echo "ERROR: liburing is still available to the experimental-only build." >&2
  exit 1
fi

rapids-logger "Build and test experimental API without io_uring support"
cmake -S cpp -B cpp/build-exp-only -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DKvikIO_WARNINGS_AS_ERRORS=ON \
  -DKvikIO_EXPERIMENTAL_IO=ON \
  -DKvikIO_IO_URING_SUPPORT=OFF \
  -DKvikIO_IO_URING_HTTP_SUPPORT=OFF \
  -DKvikIO_REMOTE_SUPPORT=OFF \
  -DKvikIO_BUILD_EXAMPLES=ON \
  -DKvikIO_BUILD_NSYS_PLUGIN=OFF \
  -DKvikIO_BUILD_TESTS=ON

cmake --build cpp/build-exp-only \
  --target kvikio_experimental_exp_only_tests

if [[ -x cpp/build-exp-only/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE ]]; then
  LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
    cpp/build-exp-only/examples/EXPERIMENTAL_IO_CONTEXT_EXAMPLE
fi

LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  ctest --test-dir cpp/build-exp-only \
    --no-tests=error \
    --output-on-failure \
    --verbose \
    -L '^experimental_io$'

if command -v sccache >/dev/null 2>&1; then
  sccache --show-adv-stats || true
  sccache --stop-server >/dev/null 2>&1 || true
fi
