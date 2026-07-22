#!/bin/bash
set -e
export PATH="/workspace/miniconda3/envs/npu/bin:/usr/local/cmake/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
export HOME=/root
source /workspace/Ascend/ascend-toolkit/set_env.sh
CANN=/workspace/Ascend/cann-9.1.0
export TTK_ROOT=/workspace/ops-test-kit
export PYTHONPATH=$CANN/opp/vendors/custom_nn/op_impl/ai_core/tbe:$CANN/opp/built-in/op_impl/ai_core/tbe:$CANN/python/site-packages:$TTK_ROOT:$PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
TTKDIR=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/ttk
GOLDEN=/workspace/cann_code_0709/ops-nn/optim/inplace_apply_ftrl/tests/assets/golden.py
NAMES=$(cat $TTKDIR/_fail_names.txt)
cd $TTK_ROOT
python3 -m ttk aclnn \
  -i "$TTKDIR/inplace_apply_ftrl.csv" \
  -o "$TTKDIR/result_recheck_v2.csv" \
  -t "$NAMES" \
  --plugin "$GOLDEN" \
  --pc=1 --proc-no-reuse --warmup false --compare close 2>&1
echo "RECHECK_EXIT=$?"
