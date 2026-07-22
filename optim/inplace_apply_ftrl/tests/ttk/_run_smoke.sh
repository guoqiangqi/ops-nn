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
CSV=$TTKDIR/inplace_apply_ftrl.csv
GOLDEN=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/assets/golden.py
OUT=$TTKDIR/result_smoke_v2.csv

# Run from TTK_ROOT so compiler's ./kernel_meta matches switches.kernel_meta
cd $TTK_ROOT

python3 -m ttk aclnn \
  -i "$CSV" \
  -o "$OUT" \
  --ti=0,7,22,23,27,31,85,93 \
  --plugin "$GOLDEN" \
  --pc=1 --proc-no-reuse \
  --warmup false \
  --compare close 2>&1
echo "SMOKE_EXIT=$?"
