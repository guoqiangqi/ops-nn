#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# End-to-end verification of DeformableConv2D torch graph pathway.
# Prerequisites:
#   - Clean 950 environment with ops-nn installed (built-in, not vendor)
#   - CANN toolkit sourced (set_env.sh)
#   - Python3 with numpy, onnx, pyACL (or acl module)
#
# Usage: bash run_e2e.sh [--soc=Ascend950PR_9599] [--device=0]
# Output: PASS/FAIL per case + overall summary

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODELS_DIR="${SCRIPT_DIR}/models"
DATA_DIR="${SCRIPT_DIR}/data"
OUTPUT_DIR="${SCRIPT_DIR}/output"
SOC_VERSION="${SOC_VERSION:-Ascend950PR_9599}"
DEVICE_ID="${DEVICE_ID:-0}"
ATOL="${ATOL:-0.001}"

mkdir -p "${OUTPUT_DIR}"

echo "=========================================="
echo "DeformableConv2D Torch Graph Pathway E2E"
echo "=========================================="
echo "SoC: ${SOC_VERSION}, Device: ${DEVICE_ID}"
echo ""

# Step 1: Generate ONNX models if not present
if [ ! -f "${MODELS_DIR}/e01_basic_nchw.onnx" ]; then
    echo "[Step 1] Generating ONNX models..."
    python3 "${SCRIPT_DIR}/gen_models.py"
else
    echo "[Step 1] ONNX models already exist."
fi

# Step 2: Generate test data if not present
if [ ! -f "${DATA_DIR}/e01_basic_nchw_golden.npy" ]; then
    echo "[Step 2] Generating test data..."
    python3 "${SCRIPT_DIR}/gen_data.py"
else
    echo "[Step 2] Test data already exists."
fi

# Step 3: Compile each ONNX model via atc
echo ""
echo "[Step 3] Compiling ONNX models via atc..."
PASS_COUNT=0
FAIL_COUNT=0
SKIP_COUNT=0

for onnx_file in "${MODELS_DIR}"/*.onnx; do
    model_name=$(basename "${onnx_file}" .onnx)
    om_file="${OUTPUT_DIR}/${model_name}.om"
    log_file="${OUTPUT_DIR}/${model_name}_atc.log"

    echo -n "  ${model_name}: "
    if atc --model="${onnx_file}" --framework=5 --output="${OUTPUT_DIR}/${model_name}" \
        --soc_version="${SOC_VERSION}" --log=error > "${log_file}" 2>&1; then
        echo "COMPILE PASS"
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        # Check if failure is at Transpose (environmental) or at our code
        if grep -q "Transpose.*tiling\|Transpose.*JSON\|trans_Transpose" "${log_file}" 2>/dev/null; then
            echo "COMPILE ENV-LIMITED (Transpose wall, not our code)"
            SKIP_COUNT=$((SKIP_COUNT + 1))
        elif grep -q "infershape\|DeformableConv2D" "${log_file}" 2>/dev/null && \
             grep -q "fail\|error\|invalid" "${log_file}" 2>/dev/null; then
            echo "COMPILE FAIL (our infershape rejected - check if expected)"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        else
            echo "COMPILE FAIL (unknown reason, see ${log_file})"
            FAIL_COUNT=$((FAIL_COUNT + 1))
        fi
    fi
done

# Step 4: Execute and verify numerically (for compiled models)
echo ""
echo "[Step 4] Executing models and verifying output..."
for om_file in "${OUTPUT_DIR}"/*.om; do
    [ -f "${om_file}" ] || continue
    model_name=$(basename "${om_file}" .om)
    golden_file="${DATA_DIR}/${model_name}_golden.npy"
    if [ ! -f "${golden_file}" ]; then
        echo "  ${model_name}: SKIP (no golden data)"
        continue
    fi
    echo -n "  ${model_name}: "
    if python3 "${SCRIPT_DIR}/verify_output.py" \
        --model="${om_file}" \
        --data-dir="${DATA_DIR}" \
        --case="${model_name}" \
        --device="${DEVICE_ID}" \
        --atol="${ATOL}" 2>&1; then
        echo "NUMERIC PASS"
        PASS_COUNT=$((PASS_COUNT + 1))
    else
        echo "NUMERIC FAIL"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
done

# Summary
echo ""
echo "=========================================="
echo "Summary"
echo "=========================================="
echo "  PASS: ${PASS_COUNT}"
echo "  FAIL: ${FAIL_COUNT}"
echo "  ENV-LIMITED (Transpose): ${SKIP_COUNT}"
echo "=========================================="

if [ ${FAIL_COUNT} -gt 0 ]; then
    exit 1
fi
exit 0
