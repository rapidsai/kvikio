#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

rapids-logger "Generate C++ io_uring GPU runtime dependencies"
rapids-dependency-file-generator \
  --output conda \
  --file-key test_cpp_io_uring_gpu \
  --matrix "cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch)" \
  | tee env.yaml

rapids-mamba-retry env create --yes -f env.yaml -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

rapids-print-env

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  echo "ERROR: no CUDA GPU is available (nvidia-smi -L failed)." >&2
  exit 1
fi

gpu_count=$(nvidia-smi -L | grep -c '^GPU ')
rapids-logger "Check GPU usage (${gpu_count} GPU(s) detected)"
nvidia-smi

case "$(arch)" in
  x86_64) artifact_arch="amd64" ;;
  aarch64) artifact_arch="arm64" ;;
  *)
    echo "ERROR: unsupported architecture '$(arch)' for io_uring GPU test artifacts." >&2
    exit 1
    ;;
esac

artifact_name="kvikio_io_uring_gpu_tests_${artifact_arch}"
rapids-logger "Download prebuilt io_uring GPU test artifact (${artifact_name})"
artifact_dir=$(rapids-download-from-github "${artifact_name}")

unpack_dir=$(mktemp -d)
gpu_log=$(mktemp)
trap 'rm -rf "${artifact_dir}" "${unpack_dir}" "${gpu_log}"' EXIT

tarball="${artifact_dir}/io-uring-gpu-tests.tar.gz"
if [[ ! -f "${tarball}" ]]; then
  echo "ERROR: expected GPU test tarball at '${tarball}'." >&2
  ls -la "${artifact_dir}" >&2 || true
  exit 1
fi

tar -xzf "${tarball}" -C "${unpack_dir}"

assert_no_gpu_skips() {
  local log_file="$1"
  local build_label="$2"
  if grep -Eq 'Running 0 tests|no CUDA GPU available|io_uring_setup is not allowed here|io_uring unavailable|allocation counting requires' "${log_file}"; then
    echo "ERROR: experimental_io_gpu tests (${build_label}) ran 0 tests or had forbidden skips." >&2
    exit 1
  fi
  local -a allowed_skips=()
  if [[ -z "${KVIKIO_TEST_S3_URI:-}" ]]; then
    allowed_skips+=('HttpGpuReadTest\.real_s3_gpu_read_if_configured')
  fi
  if [[ "${gpu_count}" -lt 2 ]]; then
    allowed_skips+=('IoContextGpuTest\.multi_gpu_grouping_auto_routing_and_cross_device_checks')
  fi

  local unexpected_skips
  if [[ "${#allowed_skips[@]}" -eq 0 ]]; then
    unexpected_skips=$(grep -F '[  SKIPPED ]' "${log_file}" || true)
  else
    local allow_regex
    allow_regex=$(IFS='|'; printf '%s' "${allowed_skips[*]}")
    unexpected_skips=$(
      grep -F '[  SKIPPED ]' "${log_file}" \
        | grep -Ev '\[  SKIPPED \] [0-9]+ tests?, listed below:' \
        | grep -Ev "\\[  SKIPPED \\] (${allow_regex})([[:space:]]|\$)" \
        || true
    )
  fi
  if [[ -n "${unexpected_skips}" ]]; then
    echo "ERROR: experimental_io_gpu tests (${build_label}) had unexpected skips:" >&2
    printf '%s\n' "${unexpected_skips}" >&2
    exit 1
  fi
}

run_gpu_gtest() {
  local binary="$1"
  local filter="$2"
  local log_file="$3"
  local sub_log
  sub_log=$(mktemp)
  local -a cmd=(timeout --signal=TERM --kill-after=15 180 "${binary}" --gtest_color=no "--gtest_filter=${filter:-*}")
  if ! "${cmd[@]}" | tee "${sub_log}"; then
    cat "${sub_log}" >> "${log_file}"
    rm -f "${sub_log}"
    exit 1
  fi
  cat "${sub_log}" >> "${log_file}"
  if ! grep -Eq '\[==========\] Running [1-9][0-9]* tests? from [1-9][0-9]* test suite' "${sub_log}"; then
    echo "ERROR: ${binary} (filter='${filter}') executed 0 tests." >&2
    rm -f "${sub_log}"
    exit 1
  fi
  rm -f "${sub_log}"
}

run_gpu_variant() {
  local variant="$1"
  local build_label="$2"
  local mode="$3"
  local variant_dir="${unpack_dir}/${variant}"
  local tests_list="${variant_dir}/tests.list"

  if [[ ! -f "${variant_dir}/libkvikio.so" || ! -s "${tests_list}" ]]; then
    echo "ERROR: incomplete staged GPU test variant '${variant}' in '${variant_dir}'." >&2
    exit 1
  fi

  local variant_ld_path="${variant_dir}:${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  local expected_lib
  local resolved_lib
  expected_lib=$(realpath "${variant_dir}/libkvikio.so")
  resolved_lib=$(
    LD_LIBRARY_PATH="${variant_ld_path}" ldd "${variant_dir}/gtests/IO_CONTEXT_GPU_TEST" \
      | awk '$1 == "libkvikio.so" && $2 == "=>" { print $3; exit }'
  )
  if [[ -z "${resolved_lib}" || "$(realpath "${resolved_lib}")" != "${expected_lib}" ]]; then
    echo "ERROR: IO_CONTEXT_GPU_TEST (${build_label}) resolved libkvikio.so to '${resolved_lib}', expected '${expected_lib}'." >&2
    exit 1
  fi

  rapids-logger "Run prebuilt io_uring GPU C++ tests (${build_label})"
  : > "${gpu_log}"

  local test_name filter
  for test_name in IO_HOST_STAGING_TEST IO_CONTEXT_GPU_TEST IO_URING_GPU_REACTOR_TEST IO_GPU_ALLOC_TEST HTTP_GPU_READ_TEST; do
    if [[ $(grep -Fxc "${test_name}" "${tests_list}") != 1 ]]; then
      echo "ERROR: expected exactly one ${test_name} in ${tests_list}." >&2
      exit 1
    fi
  done
  if LD_LIBRARY_PATH="${variant_ld_path}" ldd "${variant_dir}/gtests/HTTP_GPU_READ_TEST" | grep -Fq 'not found'; then
    echo "ERROR: HTTP_GPU_READ_TEST (${build_label}) has unresolved shared library dependencies:" >&2
    LD_LIBRARY_PATH="${variant_ld_path}" ldd "${variant_dir}/gtests/HTTP_GPU_READ_TEST" >&2 || true
    exit 1
  fi
  while IFS= read -r test_name || [[ -n "${test_name}" ]]; do
    local binary="${variant_dir}/gtests/${test_name}"
    if [[ ! -x "${binary}" ]]; then
      echo "ERROR: missing GPU test binary '${binary}' listed in '${tests_list}'." >&2
      exit 1
    fi
    filter=""
    if [[ "${mode}" == "filtered_alloc" && "${test_name}" == "IO_GPU_ALLOC_TEST" ]]; then
      filter='IoGpuAllocLifetimeTest.*'
    fi
    if [[ "${variant}" == "asan" ]]; then
      # CUDA maps pages near the ASan shadow gap; restrict protect_shadow_gap=0 to GPU suites
      # so CPU ASan suites retain full shadow-gap protection.
      ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0 \
      UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
      LD_LIBRARY_PATH="${variant_ld_path}" \
        run_gpu_gtest "${binary}" "${filter}" "${gpu_log}"
    else
      LD_LIBRARY_PATH="${variant_ld_path}" \
        run_gpu_gtest "${binary}" "${filter}" "${gpu_log}"
    fi
  done < "${tests_list}"

  assert_no_gpu_skips "${gpu_log}" "${build_label}"
}

run_gpu_variant release "Release" full
run_gpu_variant debug "Debug" filtered_alloc
run_gpu_variant asan "ASan" filtered_alloc
