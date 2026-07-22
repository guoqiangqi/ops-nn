#!/bin/bash
set -e
export PATH="/workspace/miniconda3/envs/npu/bin:/usr/local/cmake/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HOME=/root
source /workspace/Ascend/ascend-toolkit/set_env.sh

CANN=/workspace/Ascend/cann-9.1.0
VTBE=$CANN/opp/vendors/custom_nn/op_impl/ai_core/tbe
BTBE=$CANN/opp/built-in/op_impl/ai_core/tbe
SP=$CANN/python/site-packages
export TTK_ROOT=/workspace/ops-test-kit
export PYTHONPATH=$VTBE:$BTBE:$SP:$TTK_ROOT:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH

TTKDIR=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/ttk
CSV=$TTKDIR/inplace_apply_ftrl_small.csv
GOLDEN=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/assets/golden.py
OUT=$TTKDIR/result_v2.csv

cd $TTK_ROOT

python3 -m ttk aclnn \
  -i "$CSV" \
  -o "$OUT" \
  --plugin "$GOLDEN" \
  --pc=4 --proc-no-reuse \
  --warmup false \
  --compare close 2>&1
echo "FULL_EXIT=$?"
