# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# Usage: bash run_kernel_ut.sh <exe_path> [SYMBOLIZE] [TIMEOUT] [ASAN_PRELOAD]
#   exe_path      : path to the kernel ut executable
#   SYMBOLIZE     : TRUE/FALSE, whether to enable addr2line symbolization (default TRUE)
#   TIMEOUT       : per-case timeout in seconds (default 120)
#   ASAN_PRELOAD  : LD_PRELOAD string for ASAN mode (optional)
set -o pipefail

EXE_PATH="$1"
ENABLE_SYMBOLIZE="${2:-TRUE}"
CASE_TIMEOUT="${3:-120}"
ASAN_PRELOAD="$4"

DOTTED_LINE="----------------------------------------------------------------"
PASS_COUNT=0
FAIL_COUNT=0
TIMEOUT_COUNT=0
FAILED_CASES=()
TIMEOUT_CASES=()

if [[ -z "$EXE_PATH" || ! -x "$EXE_PATH" ]]; then
    echo "[ERROR] Invalid executable: ${EXE_PATH}"
    exit 1
fi

# Disable core dump to avoid filling disk
ulimit -c 0 2>/dev/null || true

# Reduce CANN log verbosity to minimize output
export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"

# When symbolization is disabled, create a fake addr2line that echoes the address.
# libcpudebug.so calls popen("addr2line -e <bin> -f -p -a -i -C 0x<addr>"),
# so the fake script must accept those flags and print the raw address.
FAKE_DIR=""
if [[ "$ENABLE_SYMBOLIZE" == "FALSE" ]]; then
    FAKE_DIR=$(mktemp -d)
    cat > "${FAKE_DIR}/addr2line" <<'EOF'
#!/bin/bash
# Fake addr2line: skip symbolization, echo last argument (the address)
for arg in "$@"; do
    last="$arg"
done
echo "??:0"
echo "${last}"
EOF
    chmod +x "${FAKE_DIR}/addr2line"
    export PATH="${FAKE_DIR}:${PATH}"
    echo "[INFO] Symbolization disabled (fake addr2line at ${FAKE_DIR})"
else
    echo "[INFO] Symbolization enabled"
fi

cleanup() {
    if [[ -n "$FAKE_DIR" && -d "$FAKE_DIR" ]]; then
        rm -rf "$FAKE_DIR"
    fi
}
trap cleanup EXIT

# List all test cases
RAW_LIST=$("$EXE_PATH" --gtest_list_tests 2>/dev/null)
if [[ $? -ne 0 ]]; then
    echo "[ERROR] Failed to list test cases from ${EXE_PATH}"
    exit 1
fi

# Parse gtest list into fully-qualified "Suite.Case" names
CASES=()
CURRENT_SUITE=""
while IFS= read -r line; do
    # GoogleTest appends # TypeParam / # GetParam annotations after the name.
    line="${line%%#*}"
    if [[ "$line" =~ ^([^[:space:]]+\.)[[:space:]]*$ ]]; then
        CURRENT_SUITE="${BASH_REMATCH[1]}"
    elif [[ -n "$CURRENT_SUITE" && "$line" =~ ^[[:space:]]+([^[:space:]]+)[[:space:]]*$ ]]; then
        local_case="${BASH_REMATCH[1]}"
        if [[ "${GTEST_ALSO_RUN_DISABLED_TESTS-0}" == 0 && "/${CURRENT_SUITE%.}/${local_case}" == */DISABLED_* ]]; then
            continue
        fi
        CASES+=("${CURRENT_SUITE}${local_case}")
    else
        CURRENT_SUITE=""
    fi
done <<< "$RAW_LIST"

TOTAL=${#CASES[@]}
if [[ $TOTAL -eq 0 ]]; then
    echo "[ERROR] No runnable test cases found"
    exit 1
fi

# GoogleTest lists all matching tests, but assigns only runnable tests to shards.
# Partition that list once, before single-case filters reset the test ordinal to zero.
if [[ -v GTEST_TOTAL_SHARDS || -v GTEST_SHARD_INDEX ]]; then
    if [[ ! ${GTEST_TOTAL_SHARDS-} =~ ^[+]?[0-9]+$ || ! ${GTEST_SHARD_INDEX-} =~ ^[+]?[0-9]+$ ]]; then
        echo "[ERROR] Expected numeric GTEST_TOTAL_SHARDS and GTEST_SHARD_INDEX"
        exit 1
    fi
    shard_count=$((10#${GTEST_TOTAL_SHARDS#+}))
    shard_index=$((10#${GTEST_SHARD_INDEX#+}))
    if (( shard_index >= shard_count )); then
        echo "[ERROR] GTEST_SHARD_INDEX must be less than GTEST_TOTAL_SHARDS"
        exit 1
    fi
    shard_cases=()
    for (( i=shard_index; i<TOTAL; i+=shard_count )); do
        shard_cases+=("${CASES[i]}")
    done
    CASES=("${shard_cases[@]}")
    TOTAL=${#CASES[@]}
    unset GTEST_TOTAL_SHARDS GTEST_SHARD_INDEX GTEST_SHARD_STATUS_FILE
fi

echo "$DOTTED_LINE"
echo "Running ${TOTAL} test cases (timeout=${CASE_TIMEOUT}s, symbolize=${ENABLE_SYMBOLIZE})"
echo "$DOTTED_LINE"

run_with_preload() {
    if [[ -n "$ASAN_PRELOAD" ]]; then
        LD_PRELOAD="${ASAN_PRELOAD}" ASAN_OPTIONS=detect_leaks=0 timeout --foreground "${CASE_TIMEOUT}" "$@"
    else
        timeout --foreground "${CASE_TIMEOUT}" "$@"
    fi
}

for case_name in "${CASES[@]}"; do
    echo "[RUN]   ${case_name}"
    # A filter matching zero tests still exits 0 in GoogleTest 1.14.
    run_with_preload "$EXE_PATH" "--gtest_filter=${case_name}" 2>&1 | awk '
        {
            print
            fflush()
            gsub(/\033\[[0-9;]*m/, "")
            if ($0 ~ /^\[==========\] 1 test from 1 test suite ran\./) ran = 1
        }
        END { exit !ran }
    '
    status=("${PIPESTATUS[@]}")
    rc=${status[0]}
    if [[ $rc -eq 0 && ${status[1]} -ne 0 ]]; then
        echo "[ERROR] GoogleTest did not report one completed test: ${case_name}"
        rc=1
    fi

    if [[ $rc -eq 124 ]]; then
        TIMEOUT_COUNT=$((TIMEOUT_COUNT + 1))
        TIMEOUT_CASES+=("$case_name")
        echo "[ERROR] Test case TIMEOUT (${CASE_TIMEOUT}s): ${case_name}"
    elif [[ $rc -eq 0 ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
        echo "[OK]    ${case_name}"
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_CASES+=("$case_name")
        echo "[FAIL]  ${case_name} (exit=${rc})"
    fi
done

echo "$DOTTED_LINE"
echo "Summary: total=${TOTAL}, pass=${PASS_COUNT}, fail=${FAIL_COUNT}, timeout=${TIMEOUT_COUNT}"
if [[ ${#FAILED_CASES[@]} -gt 0 ]]; then
    echo "Failed cases:"
    printf '  %s\n' "${FAILED_CASES[@]}"
fi
if [[ ${#TIMEOUT_CASES[@]} -gt 0 ]]; then
    echo "Timeout cases:"
    printf '  %s\n' "${TIMEOUT_CASES[@]}"
fi
echo "$DOTTED_LINE"

if [[ $FAIL_COUNT -gt 0 || $TIMEOUT_COUNT -gt 0 ]]; then
    exit 1
fi
exit 0
