#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

set -euo pipefail

CURRENT_DIR=$(
    cd "$(dirname "${BASH_SOURCE:-$0}")"
    pwd
)

ASCEND_ROOT="${ASCEND_HOME_PATH:-${ASCEND_INSTALL_PATH:-/usr/local/Ascend/cann}}"
source "${ASCEND_ROOT}/set_env.sh"
export ASCEND_INSTALL_PATH="${ASCEND_ROOT}"
export DDK_PATH="${ASCEND_ROOT}"
export NPU_HOST_LIB="${ASCEND_ROOT}/$(arch)-$(uname -s | tr '[:upper:]' '[:lower:]')/devlib"

if [ -n "${ASCEND_CUSTOM_OPP_PATH:-}" ] && [ -f "${ASCEND_CUSTOM_OPP_PATH}/op_api/include/aclnn_fused_matmul_silu.h" ]; then
    export FUSED_MATMUL_SILU_VENDOR_PATH="${ASCEND_CUSTOM_OPP_PATH}"
elif [ -f "${ASCEND_ROOT}/opp/vendors/custom_nn_nn/op_api/include/aclnn_fused_matmul_silu.h" ]; then
    export FUSED_MATMUL_SILU_VENDOR_PATH="${ASCEND_ROOT}/opp/vendors/custom_nn_nn"
else
    export FUSED_MATMUL_SILU_VENDOR_PATH="${ASCEND_ROOT}/opp/vendors/custom_nn"
fi
export ASCEND_CUSTOM_OPP_PATH="${FUSED_MATMUL_SILU_VENDOR_PATH}${ASCEND_CUSTOM_OPP_PATH:+:${ASCEND_CUSTOM_OPP_PATH}}"
export LD_LIBRARY_PATH="${FUSED_MATMUL_SILU_VENDOR_PATH}/op_api/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

cd "${CURRENT_DIR}"
mkdir -p input output
rm -f input/*.bin output/*.bin output/*.txt

python3 scripts/gen_data.py

rm -rf build
mkdir build
cd build
cmake ../src -DCMAKE_SKIP_RPATH=TRUE
make -j

cd "${CURRENT_DIR}/output"
../build/execute_fused_matmul_silu_op | tee output_msg.txt

cd "${CURRENT_DIR}"
python3 scripts/verify_result.py output/output_y.bin output/golden.bin
echo "test pass"
