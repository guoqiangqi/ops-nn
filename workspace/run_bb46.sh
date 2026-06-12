#!/bin/bash
# 运行 BB_46 单条黑盒用例
cd /workspace/ops-test-kit && \
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh && \
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 && \
rm -rf kernel_meta && \
python3 -m ttk kernel \
    -i /workspace/gen_simt_code/outputs/sparse_apply_ftrl_v2/test_case/03_sparse_apply_ftrl_v2_blackbox_tse.csv \
    --plugin=/workspace/gen_simt_code/outputs/sparse_apply_ftrl_v2/golden/ \
    --proc-no-reuse \
    --seed 42 \
    -b=release -d=true -c=false -s=false \
    -t=sparse_apply_ftrl_v2_bb_50
    2>&1 | tee /tmp/sparse_apply_ftrl_v2_blackbox_bb46.log
