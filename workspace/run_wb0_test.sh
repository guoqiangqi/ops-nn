#!/bin/bash
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /workspace/ops-test-kit

python3 -m ttk kernel \
  -i /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/test_case/03_custom_scatter_max_with_argmax_whitebox_tse.csv \
  -o /tmp/wb0_result.csv \
  --plugin /workspace/gen_simt_code/outputs/custom_scatter_max_with_argmax/golden/golden.py \
  --pc=1 -d=false -c=false -b=release \
  -t=custom_scatter_max_with_argmax_wb_0
