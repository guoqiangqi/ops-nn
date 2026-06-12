#!/bin/bash
source /home/developer/Ascend/cann-9.1.0-beta.1/set_env.sh
cd /workspace/ops-test-kit

CSV=/workspace/gen_simt_code/outputs/cumulative_logsumexp/test_case/03_cumulative_logsumexp_whitebox_tse_final.csv
PLUGIN=/workspace/gen_simt_code/outputs/cumulative_logsumexp/golden/golden.py

echo "=== wb_test_034 (131072, f32, forward) ==="
python3 -m ttk kernel -i "$CSV" -o /tmp/1d_wb_test_034.csv \
  --plugin "$PLUGIN" --proc-no-reuse --pc=1 -d=false -c=false -b=release \
  -t=wb_test_034 2>&1 | grep -E "STATUS|BIN_GOLD|Precision"

# echo "=== debug_rev_fwd (131072, f32, forward) ==="
# python3 -m ttk kernel -i "$CSV" -o /tmp/1d_debug_fwd.csv \
#   --plugin "$PLUGIN" --proc-no-reuse --pc=1 -d=false -c=false -b=release \
#   -t=debug_rev_fwd 2>&1 | grep -E "STATUS|BIN_GOLD|Precision"

# echo "=== debug_rev_rev (131072, f32, reverse) ==="
# python3 -m ttk kernel -i "$CSV" -o /tmp/1d_debug_rev.csv \
#   --plugin "$PLUGIN" --proc-no-reuse --pc=1 -d=false -c=false -b=release \
#   -t=debug_rev_rev 2>&1 | grep -E "STATUS|BIN_GOLD|Precision"

# echo "=== Done ==="
