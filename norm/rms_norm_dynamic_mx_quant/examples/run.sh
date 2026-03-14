#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Run cansim test for rms_norm_dynamic_mx_quant

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
BUILD_DIR="${PROJECT_ROOT}/build_cansim_test"

SOC_VERSION="Ascend950"

# Setup environment
source /home/zzz/Ascend/cann-9.0.0/set_env.sh

echo "=========================================="
echo "RmsNormDynamicMxQuant Cansim Test"
echo "=========================================="
echo ""

echo "=== Building test_aclnn_rms_norm_dynamic_mx_quant ==="

mkdir -p "${BUILD_DIR}"

g++ -O2 -std=c++17 \
    -I"/home/zzz/Ascend/cann-9.0.0/x86_64-linux/include" \
    -I"/home/zzz/Ascend/vendors/custom_nn/op_api/include" \
    "${SCRIPT_DIR}/test_aclnn_rms_norm_dynamic_mx_quant.cpp" \
    -L"/home/zzz/Ascend/cann-9.0.0/x86_64-linux/lib64" \
    -L"/home/zzz/Ascend/cann-9.0.0/x86_64-linux/devlib" \
    -L"/home/zzz/Ascend/vendors/custom_nn/op_api/lib" \
    -lascendcl -lnnopbase -lacl_op_executor -lcust_opapi \
    -Wl,-rpath,/home/zzz/Ascend/cann-9.0.0/x86_64-linux/lib64:/home/zzz/Ascend/cann-9.0.0/x86_64-linux/devlib:/home/zzz/Ascend/vendors/custom_nn/op_api/lib \
    -o "${BUILD_DIR}/test_aclnn_rms_norm_dynamic_mx_quant"

echo "=== Running cansim simulation ==="
echo ""

rm -rf cansim_output

export ASCEND_GLOBAL_LOG_LEVEL=0 && export ASCEND_SLOG_PRINT_TO_STDOUT=1
cannsim record "${BUILD_DIR}/test_aclnn_rms_norm_dynamic_mx_quant" -s ${SOC_VERSION} --gen-report -o cansim_output

echo ""
echo "=== Simulation complete ==="
echo "Check results at: cansim_output/"
echo ""

# Extract key information from log
echo "=== Test Summary ==="
if [ -f cansim_output/cannsim_*/cannsim.log ]; then
    echo "Test Results:"
    grep -A 5 "Test Case" cansim_output/cannsim_*/cannsim.log 2>/dev/null || echo "No test results found in log"
    echo ""
    echo "Workspace Usage:"
    grep "Workspace size" cansim_output/cannsim_*/cannsim.log 2>/dev/null || echo "No workspace info found"
fi
