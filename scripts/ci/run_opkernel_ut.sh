#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under
# the terms and conditions of CANN Open Software License Agreement Version 2.0
# (the "License"). Please refer to the License for details. You may not use this
# file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# ----------------------------------------------------------------------------
# Run per-operator kernel UT executables sequentially with full isolation.
# Each operator runs in its own process, preventing:
#   - Large binary addr2line hang
#   - Memory leak cascade from earlier test cases
#   - Crash cascade killing remaining tests
# Usage: run_opkernel_ut.sh <ut_dir> <manifest_file>
#   ut_dir       - build directory for op_kernel UT executables
#   manifest_file - file listing per-op entries: exe_name|tiling_so_path|op_name
# ----------------------------------------------------------------------------

set -o pipefail

UT_DIR="$1"
MANIFEST="$2"

if [[ -z "${UT_DIR}" || -z "${MANIFEST}" ]]; then
    echo "[ERROR] Usage: $0 <ut_dir> <manifest_file>"
    exit 1
fi

if [[ ! -f "${MANIFEST}" ]]; then
    echo "[ERROR] Manifest file not found: ${MANIFEST}"
    exit 1
fi

# Per-op timeout in seconds (default 600 = 10 min). Override via env.
PER_OP_TIMEOUT="${OPKERNEL_UT_PER_OP_TIMEOUT:-600}"

# ASAN support
if [[ "${ENABLE_ASAN}" == "TRUE" ]]; then
    LIBASAN_PATH=$(${CC:-gcc} -print-file-name=libasan.so 2>/dev/null)
    if [[ -n "${LIBASAN_PATH}" && -f "${LIBASAN_PATH}" ]]; then
        export LD_PRELOAD="${LIBASAN_PATH}:/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
        export ASAN_OPTIONS=detect_leaks=0
    fi
fi

# Ensure BUILD_PATH is set for test_op_kernel_main
if [[ -z "${BUILD_PATH}" ]]; then
    # Try to derive from ut_dir (strip /tests/ut/op_kernel suffix)
    export BUILD_PATH="${UT_DIR%/tests/ut/op_kernel}"
    if [[ "${BUILD_PATH}" == "${UT_DIR}" ]]; then
        # Fallback: use parent of parent of parent
        export BUILD_PATH="$(dirname $(dirname $(dirname ${UT_DIR})))"
    fi
fi

echo "============================================================"
echo "[OpKernelUT] Per-operator mode"
echo "  UT_DIR:       ${UT_DIR}"
echo "  MANIFEST:     ${MANIFEST}"
echo "  BUILD_PATH:   ${BUILD_PATH}"
echo "  TIMEOUT/op:   ${PER_OP_TIMEOUT}s"
echo "  LD_PRELOAD:   ${LD_PRELOAD:-<none>}"
echo "============================================================"

total=0
passed=0
failed=0
timed_out=0
failed_ops=()

while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "${line}" ]] && continue
    exe_name=$(echo "${line}" | cut -d'|' -f1)
    tiling_so=$(echo "${line}" | cut -d'|' -f2)
    op_name=$(echo "${line}" | cut -d'|' -f3)

    total=$((total + 1))

    exe_path="${UT_DIR}/${exe_name}"
    if [[ ! -x "${exe_path}" ]]; then
        echo "[FAIL] ${op_name}: executable not found at ${exe_path}"
        failed=$((failed + 1))
        failed_ops+=("${op_name} (exe not found)")
        continue
    fi

    echo ""
    echo "------------------------------------------------------------"
    echo "[${total}] Running: ${op_name} (${exe_name})"
    echo "------------------------------------------------------------"

    # Set tiling .so path for this op
    if [[ -n "${tiling_so}" && -f "${tiling_so}" ]]; then
        export OPKERNEL_UT_TILING_SO_PATH="${tiling_so}"
    else
        unset OPKERNEL_UT_TILING_SO_PATH
    fi

    # Run with timeout. Capture exit code.
    # Use a subshell to isolate environment mutations and prevent hangs.
    if [[ "${ENABLE_VALGRIND}" == "TRUE" ]]; then
        (
            cd "${UT_DIR}"
            timeout "${PER_OP_TIMEOUT}" valgrind --undef-value-errors=no --leak-check=full "./${exe_name}" 2>&1
        )
    else
        (
            cd "${UT_DIR}"
            timeout "${PER_OP_TIMEOUT}" "./${exe_name}" 2>&1
        )
    fi
    exit_code=$?

    if [[ ${exit_code} -eq 0 ]]; then
        echo "[PASS] ${op_name}"
        passed=$((passed + 1))
    elif [[ ${exit_code} -eq 124 ]]; then
        echo "[TIMEOUT] ${op_name} (exceeded ${PER_OP_TIMEOUT}s)"
        timed_out=$((timed_out + 1))
        failed_ops+=("${op_name} (timeout)")
    else
        echo "[FAIL] ${op_name} (exit code: ${exit_code})"
        failed=$((failed + 1))
        failed_ops+=("${op_name} (exit ${exit_code})")
    fi
done < "${MANIFEST}"

echo ""
echo "============================================================"
echo "[OpKernelUT] Summary"
echo "  Total:    ${total}"
echo "  Passed:   ${passed}"
echo "  Failed:   ${failed}"
echo "  Timeout:  ${timed_out}"
if [[ ${#failed_ops[@]} -gt 0 ]]; then
    echo "  Failed operators:"
    for op in "${failed_ops[@]}"; do
        echo "    - ${op}"
    done
fi
echo "============================================================"

if [[ ${failed} -gt 0 || ${timed_out} -gt 0 ]]; then
    exit 1
fi
exit 0
