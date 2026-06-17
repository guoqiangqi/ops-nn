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

# 2. Compile the vector-core HBM->UB->HBM copy baseline (pto test-harness kernel).
#    Same flags the pto JIT uses; non-fatal (the runner falls back to SDMA-only if absent).
bisheng -fPIC -shared -xcce -DMEMORY_BASE -O2 -std=c++17 -Wno-ignored-attributes \
    --cce-aicore-arch=dav-c220-vec -isystem $_ASCEND_INSTALL_PATH/include \
    traffic_copy.cpp -o traffic_copy.so || echo "[WARN] bisheng traffic_copy failed; vec-copy baseline disabled"

# 3. Compile the aclnn runner (lib64 before devlib so the real libnnopbase links).
g++ -std=c++17 -O2 runner.cpp \
    -I$_ASCEND_INSTALL_PATH/include \
    -I$CUST_OPAPI/include \
    -L$_ASCEND_INSTALL_PATH/lib64 \
    -L$NPU_HOST_LIB \
    -L$CUST_OPAPI/lib \
    -lnnopbase -lcust_opapi -lascendcl -lacl_op_compiler -lstdc++ -ldl \
    -o execute_fast_hadamard_op || { echo "[ERROR] compile failed"; exit 1; }

# 3. Run: writes output/out_*.bin and prints the bandwidth table.
./execute_fast_hadamard_op | tee output_msg.txt || { echo "[ERROR] run failed"; exit 1; }

# 4. Correctness: compare outputs against the goldens.
python3 scripts/verify_result.py
