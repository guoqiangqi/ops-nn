#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "${SCRIPT_DIR}"

if [ -f /etc/profile ]; then
    # shellcheck disable=SC1091
    . /etc/profile
fi

chmod +x run_cases.sh
./run_cases.sh --list >/dev/null

OUT_ROOT="${1:-ascendc_msprof_results_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "${OUT_ROOT}"

CASES=(
    case_001_ndhwc_float32_c16
    case_002_ndhwc_float16_c32
    case_003_ndhwc_bfloat16_c32
    case_004_ncdhw_float32
    case_005_ndhwc_float16_batch8
    case_006_ndhwc_float32_medium
    case_007_ndhwc_float16_typical
    case_008_ndhwc_float32_large_hw
    case_009_ndhwc_float16_large_d
    case_010_ndhwc_float16_stress
    case_011_ndhwc_float32_non_aligned
    case_012_ncdhw_float32_asymmetric
    case_013_ncdhw_float32_dilation
    case_014_ncdhw_float32_calculated
)

FAILED_CASES=()

for CASE in "${CASES[@]}"; do
    CASE_DIR="${OUT_ROOT}/${CASE}"
    mkdir -p "${CASE_DIR}"

    set +e
    ./run_cases.sh --case "${CASE}" > "${CASE_DIR}/accuracy.log" 2>&1
    ACC_STATUS=$?
    set -e
    if [ "${ACC_STATUS}" -ne 0 ]; then
        echo "[WARN] ${CASE}: accuracy run failed with status ${ACC_STATUS}; skip profiling."
        echo "accuracy_failed:${ACC_STATUS}" > "${CASE_DIR}/case_status.txt"
        FAILED_CASES+=("${CASE}:accuracy")
        continue
    fi

    set +e
    msprof \
        --application="./run_cases.sh --case ${CASE} --no-check" \
        --output="${CASE_DIR}/OPPROF" \
        > "${CASE_DIR}/msprof.log" 2>&1
    MSPROF_STATUS=$?
    set -e
    if [ "${MSPROF_STATUS}" -ne 0 ]; then
        echo "[WARN] ${CASE}: msprof failed with status ${MSPROF_STATUS}; continue."
        echo "msprof_failed:${MSPROF_STATUS}" > "${CASE_DIR}/case_status.txt"
        FAILED_CASES+=("${CASE}:msprof")
        continue
    fi

    SUMMARY_CSV=$(find "${CASE_DIR}/OPPROF" -iname 'op_summary*.csv' 2>/dev/null | head -n 1 || true)
    if [ -z "${SUMMARY_CSV}" ]; then
        echo "[WARN] ${CASE}: op_summary csv not found."
        echo "summary_missing" > "${CASE_DIR}/case_status.txt"
        FAILED_CASES+=("${CASE}:summary")
        continue
    fi

    echo "${SUMMARY_CSV}" > "${CASE_DIR}/summary_path.txt"
    grep -i 'MaxPool3d\|MaxPool3D\|TransData' "${SUMMARY_CSV}" > "${CASE_DIR}/op_rows.txt" || true
    python3 format_op_summary_report.py \
        --csv "${SUMMARY_CSV}" \
        --case "${CASE}" \
        --result-dir "${CASE_DIR}/OPPROF" \
        --op-pattern 'MaxPool3d|MaxPool3D' \
        | tee "${CASE_DIR}/formatted_report.txt"
    echo "pass" > "${CASE_DIR}/case_status.txt"
done

if [ "${#FAILED_CASES[@]}" -eq 0 ]; then
    echo "All cases finished."
else
    echo "Cases finished with warnings:"
    for FAILED in "${FAILED_CASES[@]}"; do
        echo "  ${FAILED}"
    done
fi
echo "Result root: ${SCRIPT_DIR}/${OUT_ROOT}"
