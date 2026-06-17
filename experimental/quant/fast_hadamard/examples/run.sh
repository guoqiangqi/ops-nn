#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

CURRENT_DIR=$(
    cd $(dirname ${BASH_SOURCE:-$0})
    pwd
)

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi

source $_ASCEND_INSTALL_PATH/set_env.sh
export NPU_HOST_LIB=$_ASCEND_INSTALL_PATH/$(arch)-$(uname -s | tr '[:upper:]' '[:lower:]')/devlib

# Custom-op aclnn package produced by build.sh --experimental (vendor dir defaults to custom_nn).
VENDOR_NAME=${VENDOR_NAME:-custom_nn}
CUSTOM_OPAPI=$_ASCEND_INSTALL_PATH/opp/vendors/${VENDOR_NAME}/op_api
export LD_LIBRARY_PATH=$CUSTOM_OPAPI/lib:$LD_LIBRARY_PATH

function main {
    cd $CURRENT_DIR
    rm -rf build && mkdir -p build && cd build

    # Compile the self-contained aclnn example (correctness + perf).
    # Library search order matters: lib64 (full host libs) must precede devlib
    # (compile-only stubs) so the real libnnopbase is linked. Library set mirrors
    # the cann-ops-nn aclnn single-op example.
    g++ -std=c++17 -O2 $CURRENT_DIR/test_aclnn_fast_hadamard.cpp \
        -I$_ASCEND_INSTALL_PATH/include \
        -I$CUSTOM_OPAPI/include \
        -L$_ASCEND_INSTALL_PATH/lib64 \
        -L$NPU_HOST_LIB \
        -L$CUSTOM_OPAPI/lib \
        -lnnopbase -lcust_opapi -lascendcl -lacl_op_compiler -lstdc++ \
        -o execute_fast_hadamard_op
    if [ $? -ne 0 ]; then
        echo "[ERROR]: Compile failed!"
        return 1
    fi
    echo "[INFO]: Compile success!"

    # Run: prints correctness + the fast_hadamard-vs-copy bandwidth table.
    ./execute_fast_hadamard_op | tee output_msg.txt
    if [ $? -ne 0 ]; then
        echo "[ERROR]: Execution failed!"
        return 1
    fi

    # Collect kernel pipe utilization (MTE2/MTE3 vs Vector) to confirm memory-bound.
    msprof --output=./msprof_result ./execute_fast_hadamard_op
    if [ $? -ne 0 ]; then
        echo "[ERROR]: Msprof failed!"
        return 1
    fi
    echo "[INFO]: Msprof collected performance data under ./build/msprof_result"
}

main
