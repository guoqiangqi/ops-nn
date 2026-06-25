#!/bin/bash
set -e
source /workspace/miniconda3/etc/profile.d/conda.sh && conda activate npu
source /home/developer/Ascend/ascend-toolkit/set_env.sh
export PATH="/workspace/miniconda3/envs/npu/bin:$PATH:/usr/bin:/usr/local/bin"
VL=/home/developer/Ascend/ascend-toolkit/latest/opp/vendors/custom_nn
BI=/home/developer/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe
SP=/home/developer/Ascend/ascend-toolkit/latest/python/site-packages
export PYTHONPATH=$VL/op_impl/ai_core/tbe/custom_nn_impl:$BI:$SP:$PYTHONPATH
export LD_LIBRARY_PATH=$VL/op_api/lib:$LD_LIBRARY_PATH
OP=/workspace/cann_code_0624/ops-nn/loss/soft_margin_loss_grad
cd /workspace/ops-test-kit
python3 -m ttk aclnn -i $OP/tests/ttk/aclnn_smlg_500.csv \
  --plugin $OP/tests/assets/golden.py \
  -o $OP/tests/ttk/result_500_v2.csv --pc=4 --proc-no-reuse 2>&1
echo "TTK_RC=$?"
