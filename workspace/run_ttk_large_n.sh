#!/bin/bash
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /workspace/ops-test-kit

python3 -m ttk kernel \
  -i /workspace/gen_simt_code/outputs/cumulative_logsumexp/test_case/03_cumulative_logsumexp_whitebox_tse_final.csv \
  -o /workspace/gen_simt_code/outputs/cumulative_logsumexp/test_case/03_cumulative_logsumexp_whitebox_tse_result_large_n_all.csv \
  --plugin /workspace/gen_simt_code/outputs/cumulative_logsumexp/golden/golden.py \
  --proc-no-reuse --pc=1 -d=false -c=false -b=release \
  -t=wb_test_008
cd -