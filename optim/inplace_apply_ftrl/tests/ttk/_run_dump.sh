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
cd $TTK_ROOT
python3 -m ttk aclnn \
  -i "$TTKDIR/inplace_apply_ftrl.csv" \
  -o "$TTKDIR/result_dump.csv" \
  -t inplace_apply_ftrl_L1_009,inplace_apply_ftrl_L1_047 \
  --plugin "$GOLDEN" \
  --pc=1 --proc-no-reuse --warmup false --compare close \
  --dump full --dump-format npy 2>&1 | tail -3
echo "DUMP_EXIT=$?"
ls -t $TTK_ROOT/kernel_meta/*.npy 2>/dev/null | head -20
