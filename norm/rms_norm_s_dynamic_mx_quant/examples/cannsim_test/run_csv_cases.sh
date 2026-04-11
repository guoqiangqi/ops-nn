#!/bin/bash
# Run cannsim + golden for every case under cases_csv/, then aggregate.
set +e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CASES_DIR="$SCRIPT_DIR/cases_csv"
BINARY="$SCRIPT_DIR/cannsim_runner"
GOLDEN="/mnt/workspace/w00947675/ascendc-agent/output/rms_norm_s_dynamic_mx_quant/golden_rms_norm_dynamic_mx_quant.py"

CANN=/mnt/workspace/w00947675/Ascend/cann-9.0.0
VENDOR=custom_nn

export ASCEND_HOME_PATH=$CANN
export ASCEND_TOOLKIT_HOME=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
export ASCEND_CUSTOM_OPP_PATH=$CANN/vendors/$VENDOR
export PATH=$CANN/bin:$CANN/aarch64-linux/ccec_compiler/bin:/usr/local/bin:/usr/bin:/bin:$PATH

CAMODEL=$CANN/aarch64-linux/simulator/Ascend950PR_9599/camodel
export LD_LIBRARY_PATH=${CAMODEL}:$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64:$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$CANN/lib64/plugin/opskernel:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

SUMMARY="$SCRIPT_DIR/csv_precision_summary.txt"
: > "$SUMMARY"

PASS=0; FAIL=0; ZERO=0; ERROR=0
START_TS=$(date +%s)

printf "%-38s %-10s %-10s %-10s %-8s\n" "CASE" "Y_COS" "MX_COS" "Y_MAXERR" "RESULT" | tee -a "$SUMMARY"
echo "----------------------------------------------------------------------------" | tee -a "$SUMMARY"

for case_dir in "$CASES_DIR"/*/; do
    name=$(basename "$case_dir")
    cd "$case_dir" || continue

    # Clean stale outputs + logs
    rm -f output_y.bin output_mxscale.bin cannsim_log.txt golden_log.txt precision_result.json
    mkdir -p log/ub_log log_ca run_log

    # Run cannsim_runner
    "$BINARY" "$case_dir" > cannsim_log.txt 2>&1
    rc=$?

    if [ ! -f output_y.bin ] || [ ! -f output_mxscale.bin ]; then
        printf "%-38s %-10s %-10s %-10s %-8s\n" "$name" "-" "-" "-" "ERROR" | tee -a "$SUMMARY"
        ERROR=$((ERROR+1))
        cd "$SCRIPT_DIR"
        continue
    fi

    nz=$(python3 -c "import numpy as np; print(np.count_nonzero(np.fromfile('output_y.bin', dtype=np.uint8)))")
    if [ "$nz" = "0" ]; then
        printf "%-38s %-10s %-10s %-10s %-8s\n" "$name" "-" "-" "-" "ZERO" | tee -a "$SUMMARY"
        ZERO=$((ZERO+1))
        cd "$SCRIPT_DIR"
        continue
    fi

    # Golden comparison
    python3 "$GOLDEN" --bin-dir "$case_dir" > golden_log.txt 2>&1
    grc=$?

    if [ -f precision_result.json ]; then
        read overall ycos mxcos ymax < <(python3 -c "
import json
r = json.load(open('precision_result.json'))
ycs = r.get('y', {}).get('cos_sim', 0)
mcs = r.get('mxscale', {}).get('cos_sim', 0) if r.get('mxscale') else 0
ymx = r.get('y', {}).get('max_abs_err', 0)
print(r.get('overall', '?'), f'{ycs:.6f}', f'{mcs:.6f}', f'{ymx:.6f}')")
        printf "%-38s %-10s %-10s %-10s %-8s\n" "$name" "$ycos" "$mxcos" "$ymax" "$overall" | tee -a "$SUMMARY"
        if [ "$overall" = "PASS" ]; then PASS=$((PASS+1)); else FAIL=$((FAIL+1)); fi
    else
        printf "%-38s %-10s %-10s %-10s %-8s\n" "$name" "-" "-" "-" "ERROR(golden)" | tee -a "$SUMMARY"
        ERROR=$((ERROR+1))
    fi
    cd "$SCRIPT_DIR"
done

TOTAL=$((PASS+FAIL+ZERO+ERROR))
echo "" | tee -a "$SUMMARY"
echo "==================== SUMMARY ====================" | tee -a "$SUMMARY"
echo "  PASS:  $PASS" | tee -a "$SUMMARY"
echo "  FAIL:  $FAIL" | tee -a "$SUMMARY"
echo "  ZERO:  $ZERO" | tee -a "$SUMMARY"
echo "  ERROR: $ERROR" | tee -a "$SUMMARY"
echo "  TOTAL: $TOTAL" | tee -a "$SUMMARY"
echo "=================================================" | tee -a "$SUMMARY"
