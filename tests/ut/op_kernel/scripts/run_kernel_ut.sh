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
SKIP_COUNT=0
FAIL_COUNT=0
DISABLED_COUNT=0
TIMEOUT_COUNT=0
FAILED_CASES=()
TIMEOUT_CASES=()
DISABLED_CASES=()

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

# Parse gtest names, excluding the trailing "# GetParam()" and "# TypeParam" descriptions.
# GoogleTest also lists DISABLED_ tests. Its disable filter is "DISABLED_*:*/DISABLED_*",
# so a parameterized suite whose fixture part is disabled (Inst/DISABLED_Fixture) is listed
# too. Running such a test with an exact filter executes zero tests, so disabled suites and
# cases are recorded separately instead of being reported as failures.
CASES=()
CURRENT_SUITE=""
CURRENT_SUITE_DISABLED=0
while IFS= read -r line; do
    if [[ "$line" =~ ^([^[:space:]]+\.)($|[[:space:]]) ]]; then
        CURRENT_SUITE="${BASH_REMATCH[1]}"
        CURRENT_SUITE_DISABLED=0
        if [[ "$CURRENT_SUITE" == DISABLED_* || "$CURRENT_SUITE" == */DISABLED_* ]]; then
            CURRENT_SUITE_DISABLED=1
        fi
    elif [[ -n "$CURRENT_SUITE" && "$line" =~ ^[[:space:]]+([^[:space:]]+) ]]; then
        DISABLED_CASE_NAME="${CURRENT_SUITE}${BASH_REMATCH[1]}"
        if [[ $CURRENT_SUITE_DISABLED -eq 1 || "${BASH_REMATCH[1]}" == DISABLED_* ||
              "${BASH_REMATCH[1]}" == */DISABLED_* ]]; then
            DISABLED_CASES+=("${DISABLED_CASE_NAME}")
        else
            CASES+=("${DISABLED_CASE_NAME}")
        fi
    fi
done <<< "$RAW_LIST"

TOTAL=${#CASES[@]}
DISABLED_COUNT=${#DISABLED_CASES[@]}
if [[ $TOTAL -eq 0 ]]; then
    echo "[WARN] No enabled test cases found (disabled=${DISABLED_COUNT})"
    exit 0
fi

echo "$DOTTED_LINE"
echo "Running ${TOTAL} test cases (disabled=${DISABLED_COUNT}, timeout=${CASE_TIMEOUT}s, symbolize=${ENABLE_SYMBOLIZE})"
for case_name in "${DISABLED_CASES[@]}"; do
    echo "[DISABLED] ${case_name}"
done
echo "$DOTTED_LINE"

run_with_preload() {
    if [[ -n "$ASAN_PRELOAD" ]]; then
        LD_PRELOAD="${ASAN_PRELOAD}" ASAN_OPTIONS=detect_leaks=0 timeout --foreground "${CASE_TIMEOUT}" "$@"
    else
        timeout --foreground "${CASE_TIMEOUT}" "$@"
    fi
}

export LD_LIBRARY_PATH
for case_name in "${CASES[@]}"; do
    echo "[RUN]   ${case_name}"
    output=$(run_with_preload "$EXE_PATH" --gtest_color=no "--gtest_filter=${case_name}" 2>&1)
    rc=$?
    printf '%s\n' "$output"
    # A filtered GTest invocation can exit successfully after skipping or running zero tests.
    result=$(awk -v name="$case_name" '
        $1 == "[" && $3 == "]" && $4 == name && ($2 == "OK" || $2 == "SKIPPED") {
            print $2
            exit
        }
    ' <<< "$output")

    if [[ $rc -eq 124 ]]; then
        TIMEOUT_COUNT=$((TIMEOUT_COUNT + 1))
        TIMEOUT_CASES+=("$case_name")
        echo "[ERROR] Test case TIMEOUT (${CASE_TIMEOUT}s): ${case_name}"
    elif [[ $rc -eq 0 && "$result" == "OK" ]]; then
        PASS_COUNT=$((PASS_COUNT + 1))
        echo "[OK]    ${case_name}"
    elif [[ $rc -eq 0 && "$result" == "SKIPPED" ]]; then
        SKIP_COUNT=$((SKIP_COUNT + 1))
        echo "[SKIP]  ${case_name}"
    else
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_CASES+=("$case_name")
        echo "[FAIL]  ${case_name} (exit=${rc}, gtest result=${result:-missing})"
    fi
done

echo "$DOTTED_LINE"
echo "Summary: total=${TOTAL}, pass=${PASS_COUNT}, skip=${SKIP_COUNT}, disabled=${DISABLED_COUNT}, fail=${FAIL_COUNT}, timeout=${TIMEOUT_COUNT}"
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
