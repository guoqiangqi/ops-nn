#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Portable name-lookup regression only; this does not compile an NPU binary.
set -euo pipefail

test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${test_dir}/../../../.." && pwd)"
tensor_root="${1:-${repo_root}/../ops-tensor}"
compiler="${CXX:-c++}"
header="${tensor_root}/include/blaze/epilogue/tile/arch35/situ.h"
if [[ ! -f "${header}" ]]; then
    echo "ERROR: SiTU component header not found: ${header}" >&2
    exit 1
fi

for devkit_major in 8 9; do
    "${compiler}" -std=c++17 -fsyntax-only -D__CCE_AICORE__=3510 \
        -DASC_DEVKIT_MAJOR="${devkit_major}" \
        -I"${test_dir}/stubs" -I"${tensor_root}/include" \
        "${test_dir}/situ_header_smoke.cpp"
    echo "PASS: SiTU header resolves both linear-beta branches (devkit include branch ${devkit_major})"
done
test_binary="$(mktemp "${TMPDIR:-/tmp}/gmsq_scale_layout.XXXXXX")"
trap 'rm -f -- "${test_binary}"' EXIT
"${compiler}" -std=c++17 -DASC_DEVKIT_MAJOR=9 \
    -I"${test_dir}/stubs" -I"${tensor_root}/include" \
    "${test_dir}/situ_scale_layout_test.cpp" -o "${test_binary}"
"${test_binary}"
"${compiler}" -std=c++17 "${test_dir}/gmm_mx_descriptors_test.cpp" -o "${test_binary}"
"${test_binary}"
"${compiler}" -std=c++17 -I"${test_dir}/stubs" -I"${tensor_root}/include" \
    "${test_dir}/situ_mx_sync_test.cpp" -o "${test_binary}"
"${test_binary}"
"${compiler}" -std=c++17 -O2 -I"${test_dir}/situ_store_stubs" \
    -I"${test_dir}/stubs" -I"${tensor_root}/include" \
    "${test_dir}/situ_l0c_store_test.cpp" -o "${test_binary}"
"${test_binary}"
"${compiler}" -std=c++17 -O2 -I"${tensor_root}/include" \
    "${test_dir}/situ_perf_policy_test.cpp" -o "${test_binary}"
"${test_binary}"
echo "This checks C++ declarations using stubs; CANN device compilation and NPU accuracy are separate checks."
