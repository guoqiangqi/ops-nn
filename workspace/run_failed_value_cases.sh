#!/bin/bash
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /workspace/ops-test-kit
export ASCEND_ALGO_DETERMINISTIC=1
export ASCEND_DETERMINISTIC_EXECUTION=1
python3 -m ttk kernel \
  -i /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/test_case/03_custom_scatter_max_with_argmax_whitebox_tse.csv \
  -o /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/test_case/03_wb_failed_value.csv \
  --plugin /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/golden/golden.py --proc-no-reuse \
  --pc=1 -d=true -c=false -b=false --seed=1\
  -t=custom_scatter_max_with_argmax_wb_48
