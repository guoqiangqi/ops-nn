#!/bin/bash
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /workspace/ops-test-kit

python3 -m ttk kernel \
  -i /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/test_case/03_custom_scatter_max_with_argmax_whitebox_tse.csv \
  -o /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/test_case/03_wb_perf_result.csv \
  --plugin /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/golden/golden.py \
  --proc-no-reuse --pc=1 -b=false -d=true-c=false \
  -t=custom_scatter_max_with_argmax_wb_perf_det
