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
#
# Shared correctness + bandwidth harness for the fast Hadamard transform family
# (standard, int4 quant, int4 dynamic quant). Requires the ops installed via:
#   bash build.sh --pkg --experimental --soc=ascend910b \
#       --ops=fast_hadamard,fast_hadamard_quant,fast_hadamard_dynamic_quant
# RunPerf also times the RotateQuant baseline (cube matmul rotate + int8 quant) for
# an apples-to-apples comparison, so build that non-experimental op into the package too:
#   bash build.sh --pkg --soc=ascend910b --ops=rotate_quant
#   ./build_out/cann-ops-nn-custom_linux-aarch64.run
# Target a free NPU with: ASCEND_RT_VISIBLE_DEVICES=<id> bash run.sh

CURRENT_DIR=$(cd $(dirname ${BASH_SOURCE:-$0}); pwd)

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi
source $_ASCEND_INSTALL_PATH/set_env.sh
export NPU_HOST_LIB=$_ASCEND_INSTALL_PATH/$(arch)-$(uname -s | tr '[:upper:]' '[:lower:]')/devlib
CUST_OPAPI=$_ASCEND_INSTALL_PATH/opp/vendors/custom_nn/op_api
export LD_LIBRARY_PATH=$CUST_OPAPI/lib:$LD_LIBRARY_PATH

cd $CURRENT_DIR

# 1. Generate input + goldens (numpy references matching pto-kernels).
python3 scripts/gen_data.py || { echo "[ERROR] gen_data failed"; exit 1; }

# 2. Compile the aclnn runner (lib64 before devlib so the real libnnopbase links).
g++ -std=c++17 -O2 runner.cpp \
    -I$_ASCEND_INSTALL_PATH/include \
    -I$CUST_OPAPI/include \
    -L$_ASCEND_INSTALL_PATH/lib64 \
    -L$NPU_HOST_LIB \
    -L$CUST_OPAPI/lib \
    -lnnopbase -lcust_opapi -lascendcl -lacl_op_compiler -lstdc++ \
    -o execute_fast_hadamard_op || { echo "[ERROR] compile failed"; exit 1; }

# 3. Run: writes output/out_*.bin and prints per-op latency.
./execute_fast_hadamard_op | tee output_msg.txt || { echo "[ERROR] run failed"; exit 1; }

# 4. Correctness: compare outputs against the goldens.
python3 scripts/verify_result.py

# 5. Pipe utilization via msprof: per op, MTE2/MTE3 (memory movement) vs VEC (compute)
#    fractions of kernel time. mem high + total ~= MTE time => compute overlapped under
#    memory movement (memory-bound). One msprof run per shape (op names separate the 3).
if command -v msprof >/dev/null 2>&1; then
    echo ""
    echo "=== pipe utilization (msprof, vector core): time(us), % of kernel time, HBM GB/s per pipe ==="
    printf "%6s %6s %22s %7s %6s %9s %7s %6s %7s %6s\n" \
        batch N op mte2_us mte2% load_GBs mte3_us mte3% vec_us vec%
    for b in 8192; do
        for n in 128 256 512 1024; do
            rm -rf prof_tmp
            FHT_PROF_BATCH=$b FHT_PROF_N=$n msprof --output=./prof_tmp --aic-metrics=PipeUtilization \
                --application="./execute_fast_hadamard_op" >/dev/null 2>&1
            python3 scripts/parse_pipe.py ./prof_tmp $b $n
        done
    done
    rm -rf prof_tmp
else
    echo "[WARN] msprof not found; skipping pipe-utilization pass"
fi
