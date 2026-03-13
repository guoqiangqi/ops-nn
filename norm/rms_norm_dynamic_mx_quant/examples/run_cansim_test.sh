#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Run cansim test for rms_norm_dynamic_mx_quant FP8

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
BUILD_DIR="${PROJECT_ROOT}/build_test"

SOC_VERSION="Ascend950"

source /home/zzz/Ascend/cann-9.0.0/set_env.sh
source /home/zzz/Ascend/cann-9.0.0/vendors/custom_nn/bin/set_env.bash

echo "=== Building test_rms_norm_dynamic_mx_quant_fp8 ==="

mkdir -p "${BUILD_DIR}"

g++ -O2 -std=c++17 \
    -I"/home/zzz/Ascend/cann-9.0.0/x86_64-linux/include" \
    -I"/home/zzz/Ascend/cann-9.0.0/vendors/custom_nn/op_api/include" \
    "${SCRIPT_DIR}/test_rms_norm_dynamic_mx_quant_fp8.cpp" \
    -L"/home/zzz/Ascend/cann-9.0.0/x86_64-linux/lib64" \
    -L"/home/zzz/Ascend/cann-9.0.0/x86_64-linux/devlib" \
    -L"/home/zzz/Ascend/cann-9.0.0/vendors/custom_nn/op_api/lib" \
    -lascendcl -lnnopbase -lacl_op_executor -lcust_opapi \
    -Wl,-rpath,/home/zzz/Ascend/cann-9.0.0/x86_64-linux/lib64:/home/zzz/Ascend/cann-9.0.0/x86_64-linux/devlib:/home/zzz/Ascend/cann-9.0.0/vendors/custom_nn/op_api/lib \
    -o "${BUILD_DIR}/test_rms_norm_dynamic_mx_quant_fp8"

echo "=== Running cansim simulation ==="

rm -rf cansim_output

export ASCEND_GLOBAL_LOG_LEVEL=0 && export ASCEND_SLOG_PRINT_TO_STDOUT=1
cannsim record "${BUILD_DIR}/test_rms_norm_dynamic_mx_quant_fp8" -s ${SOC_VERSION} --gen-report -o cansim_output

echo "=== Simulation complete ==="
echo "Check results at: cansim_output/"
