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
# Torch-side harness for the fast Hadamard transform family (standard, int4 quant,
# int4 dynamic quant), delivered as the ascend_ops_nn PyTorch extension. Build+install
# the extension first (this also produces the ascend_ops_nn python package):
#   bash build.sh --pkg --experimental --soc=ascend910b \
#       --ops=fast_hadamard,fast_hadamard_quant,fast_hadamard_dynamic_quant
#   pip install build_out/torch_extension/ascend_ops_nn*.whl   # or add it to PYTHONPATH
# Then, targeting a free NPU:
#   ASCEND_RT_VISIBLE_DEVICES=<id> bash run.sh

CURRENT_DIR=$(cd $(dirname ${BASH_SOURCE:-$0}); pwd)

if [ -n "$ASCEND_INSTALL_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_INSTALL_PATH
elif [ -n "$ASCEND_HOME_PATH" ]; then
    _ASCEND_INSTALL_PATH=$ASCEND_HOME_PATH
else
    _ASCEND_INSTALL_PATH="/usr/local/Ascend/cann"
fi
source $_ASCEND_INSTALL_PATH/set_env.sh

cd $CURRENT_DIR
OP_ROOT=$(cd "$CURRENT_DIR/.." && pwd)/..

# 1. Correctness: each op via torch.ops.ascend_ops_nn.* vs a CPU reference.
echo "=== correctness (torch.ops.ascend_ops_nn.*) ==="
python3 "$OP_ROOT/fast_hadamard/tests/test_fast_hadamard.py" || { echo "[ERROR] fast_hadamard test failed"; exit 1; }
python3 "$OP_ROOT/fast_hadamard_quant/tests/test_fast_hadamard_quant.py" || { echo "[ERROR] quant test failed"; exit 1; }
python3 "$OP_ROOT/fast_hadamard_dynamic_quant/tests/test_fast_hadamard_dynamic_quant.py" || { echo "[ERROR] dynamic_quant test failed"; exit 1; }

# 2. Bandwidth: FHT (torch.ops) vs pto traffic_copy memory ceiling.
echo ""
echo "=== bandwidth: copy baseline vs fast_hadamard / dynamic_quant ==="
python3 pto_copy_vs_fht.py --device 0
