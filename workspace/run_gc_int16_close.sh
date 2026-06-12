#!/bin/bash
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /workspace/ops-test-kit

python3 -m ttk kernel \
  -i /workspace/gen_simt_code/outputs/general_cumsum/test_case/03_general_cumsum_whitebox_tse.csv \
  -o /workspace/gen_simt_code/outputs/general_cumsum/test_case/03_gc_int16_close.csv \
  --plugin /workspace/gen_simt_code/outputs/general_cumsum/golden/golden.py \
  --proc-no-reuse --pc=1 -d=false -c=false -b=release \
  -t=gc_int16_max
