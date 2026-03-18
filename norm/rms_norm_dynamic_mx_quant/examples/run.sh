#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Run cansim test for rms_norm_dynamic_mx_quant

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
BUILD_DIR="${PROJECT_ROOT}/build_cansim_test"

SOC_VERSION="Ascend950"

# Check if CANN environment is set (support both ASCEND_HOME_DIR and ASCEND_HOME_PATH)
CANN_ENV_SOURCED=false
if [ -z "$ASCEND_HOME_DIR" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    # Try to auto-detect CANN installation
    if [ -f "/usr/local/Ascend/cann/set_env.sh" ]; then
        echo "Auto-detected CANN at /usr/local/Ascend"
        source /usr/local/Ascend/cann/set_env.sh
        CANN_ENV_SOURCED=true
    elif [ -f "$HOME/Ascend/cann/set_env.sh" ]; then
        echo "Auto-detected CANN at $HOME/Ascend"
        source $HOME/Ascend/cann/set_env.sh
        CANN_ENV_SOURCED=true
    else
        echo "Error: ASCEND_HOME_DIR/ASCEND_HOME_PATH is not set and CANN installation not found."
        echo "Please source the CANN environment first:"
        echo "  source /usr/local/Ascend/cann/set_env.sh"
        exit 1
    fi
fi

# Use ASCEND_HOME_PATH if ASCEND_HOME_DIR is not set
if [ -z "$ASCEND_HOME_DIR" ] && [ -n "$ASCEND_HOME_PATH" ]; then
    ASCEND_HOME_DIR="$ASCEND_HOME_PATH"
fi

# Source set_env.sh to ensure cannsim works properly
if [ "$CANN_ENV_SOURCED" = false ] && [ -f "${ASCEND_HOME_DIR}/set_env.sh" ]; then
    source "${ASCEND_HOME_DIR}/set_env.sh"
fi

echo "=========================================="
echo "RmsNormDynamicMxQuant Cansim Test"
echo "=========================================="
echo "CANN Home: $ASCEND_HOME_DIR"
echo ""

echo "=== Building test_aclnn_rms_norm_dynamic_mx_quant ==="

mkdir -p "${BUILD_DIR}"

# Determine architecture
ARCH=$(uname -m)
if [ "$ARCH" = "aarch64" ]; then
    ARCH_DIR="aarch64-linux"
else
    ARCH_DIR="x86_64-linux"
fi

# Detect Ascend installation root (parent of cann directory)
ASCEND_ROOT=$(dirname "$ASCEND_HOME_DIR")

g++ -O2 -std=c++17 \
    -I"${ASCEND_HOME_DIR}/${ARCH_DIR}/include" \
    -I"${ASCEND_ROOT}/vendors/custom_nn/op_api/include" \
    -I"${ASCEND_ROOT}/vendors/custom_nn/op_api/include/aclnnop" \
    "${SCRIPT_DIR}/test_aclnn_rms_norm_dynamic_mx_quant.cpp" \
    -L"${ASCEND_HOME_DIR}/${ARCH_DIR}/lib64" \
    -L"${ASCEND_HOME_DIR}/${ARCH_DIR}/devlib" \
    -L"${ASCEND_ROOT}/vendors/custom_nn/op_api/lib" \
    -lascendcl -lnnopbase -lacl_op_executor -lcust_opapi \
    -Wl,-rpath,${ASCEND_HOME_DIR}/${ARCH_DIR}/lib64:${ASCEND_HOME_DIR}/${ARCH_DIR}/devlib:${ASCEND_ROOT}/vendors/custom_nn/op_api/lib \
    -o "${BUILD_DIR}/test_aclnn_rms_norm_dynamic_mx_quant"

echo "=== Running cansim simulation ==="
echo ""

rm -rf cansim_output

export ASCEND_GLOBAL_LOG_LEVEL=0
export ASCEND_SLOG_PRINT_TO_STDOUT=1

# Set library path for runtime
export LD_LIBRARY_PATH=${ASCEND_HOME_DIR}/lib64:${ASCEND_HOME_DIR}/lib64/plugin/opskernel:${ASCEND_HOME_DIR}/lib64/plugin/nnengine:${ASCEND_HOME_DIR}/devlib:${LD_LIBRARY_PATH}

# Check if cannsim is available
if ! command -v cannsim &> /dev/null; then
    echo "Error: cannsim command not found."
    echo "Please ensure CANN simulator is installed and in PATH."
    exit 1
fi

cannsim record "${BUILD_DIR}/test_aclnn_rms_norm_dynamic_mx_quant" -s ${SOC_VERSION} --gen-report -o cansim_output

echo ""
echo "=== Simulation complete ==="
echo "Check results at: cansim_output/"
echo ""

# Extract key information from log
echo "=== Test Summary ==="
CANNSIM_LOG=$(find cansim_output -name "cannsim.log" -type f 2>/dev/null | head -1)
if [ -n "$CANNSIM_LOG" ]; then
    echo "Test Results:"
    grep -A 5 "Test Case" "$CANNSIM_LOG" 2>/dev/null || echo "No test results found in log"
    echo ""
    echo "Workspace Usage:"
    grep "Workspace size" "$CANNSIM_LOG" 2>/dev/null || echo "No workspace info found"
else
    echo "Warning: cannsim.log not found in cansim_output/"
fi
