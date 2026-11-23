#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#
# Negative / edge cases (L2-01, L2-06..L2-09) — 2.1 §4.3 E-1..E-5, §5.3.
#
# ttk CSV has no "expect failure" column, so:
#   1. run the negative CSV through the repo ST entry (operator package required);
#   2. assert "no crash / no timeout / expected keyword" with check_negative.py;
#   3. L2-01 (Di=0) records the observed behaviour for back-filling (E-5 freeze).
#
# Usage:
#   bash run_negative.sh [--ops-dir <repo>] [--soc ascend950] [--out DIR]
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TESTS_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
TEST_ROOT="${TESTS_DIR}"
OP_ROOT="$(cd "${TESTS_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${OP_ROOT}/../.." && pwd)"
CASE_NAME="ttk_kernel_conv3d_backprop_input_v2_streamk_negative"
SOC="ascend950"
OUT_DIR="${TEST_ROOT}/tmp/negative"
OP_NAME="conv3d_backprop_input_v2"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --ops-dir) REPO_ROOT="$2"; shift 2 ;;
    --soc) SOC="$2"; shift 2 ;;
    --out) OUT_DIR="$2"; shift 2 ;;
    -h|--help) sed -n '16,28p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "${OUT_DIR}"
LOG="${OUT_DIR}/negative_run.log"

echo "== run negative CSV via the standard ST entry =="
set +e
bash "${REPO_ROOT}/scripts/ci/ops_st_test.sh" --soc_version="${SOC}" --ops="${OP_NAME}" \
    --test_type=kernel --testcase="${CASE_NAME}" > "${LOG}" 2>&1
rc=$?
set -e

echo "== assert expected failures =="
python3 "${SCRIPT_DIR}/check_negative.py" --log "${LOG}" \
    --out "${OUT_DIR}/negative_check.csv" || rc=1

RESULT=$(find "${REPO_ROOT}" -path "*log*" -name "${CASE_NAME}_result.csv" -newermt "-2 hours" 2>/dev/null | head -1 || true)
if [[ -n "${RESULT}" ]]; then
  echo "result CSV: ${RESULT}"
  cp "${RESULT}" "${OUT_DIR}/" || true
fi
echo "log: ${LOG}"
exit "${rc}"
