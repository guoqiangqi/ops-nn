#!/bin/bash
# run_boundary_tests.sh — 68 boundary-value test cases (N01-N68)
# Usage: bash run_boundary_tests.sh [--start N] [--end M] [--case ID]
#   --start/--end: run cases by sequence number (1-68)
#   --case ID:     run a single case by ID (e.g. N33)
# Requires: test binary already compiled with TEST_DATA_MODE support
set -uo pipefail

# ============================================================
# Configuration
# ============================================================
CANN=/mnt/workspace/soft/cann-9.0.0
VENDOR=custom_nn
CAMODEL=$CANN/tools/simulator/Ascend950PR_9599/camodel
EXAMPLES=/mnt/workspace/mycode/ops-nn/norm/add_rms_norm_dynamic_mx_quant/examples
GOLDEN=/mnt/workspace/code/ascendc-agent/output/add_rms_norm_dynamic_mx_quant/golden_add_rms_norm_dynamic_mx_quant.py
RESULTS_BASE=/mnt/workspace/code/ascendc-agent/output/add_rms_norm_dynamic_mx_quant/results
LOG=$RESULTS_BASE/boundary_batch.log

START_IDX=1
END_IDX=99999
SINGLE_CASE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --start) START_IDX="$2"; shift 2 ;;
        --end)   END_IDX="$2"; shift 2 ;;
        --case)  SINGLE_CASE="$2"; shift 2 ;;
        *)       shift ;;
    esac
done

# ============================================================
# Environment (same as run_all_cannsim.sh)
# ============================================================
source $CANN/bin/setenv.bash 2>/dev/null || true

export ASCEND_HOME_PATH=$CANN
export ASCEND_TOOLKIT_HOME=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
export ASCEND_CUSTOM_OPP_PATH=$CANN/opp/vendors/$VENDOR
export PATH=$CANN/bin:$CANN/tools/ccec_compiler/bin:$PATH
export LD_LIBRARY_PATH=${CAMODEL}:$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64:$CANN/lib64/plugin/opskernel:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

mkdir -p "$EXAMPLES"/{log/ub_log,log_ca,run_log}
mkdir -p "$RESULTS_BASE"

# ============================================================
# Pre-flight checks
# ============================================================
if [ ! -f "$EXAMPLES/test_aclnn_add_rms_norm_dynamic_mx_quant" ]; then
    echo "FATAL: test binary not found, compile first" | tee "$LOG"
    exit 1
fi
if [ ! -f "$GOLDEN" ]; then
    echo "FATAL: golden script not found: $GOLDEN" | tee "$LOG"
    exit 1
fi

# ============================================================
# Test case table: id:rows:cols:dst_type:input_dtype:quant_alg:round_mode:use_beta:data_mode:gamma_val:beta_val:description
# gamma_val=0 means "use mode default", beta_val=0 means "use mode default"
# ============================================================
CASES=(
# --- M1 large (mode=1): x in [-100,100], gamma=2 ---
"N01:128:4096:36:bf16:0:rint:0:1:0:0:large+E4M3"
"N02:128:4096:35:bf16:0:rint:0:1:0:0:large+E5M2"
"N03:128:4096:40:bf16:0:floor:0:1:0:0:large+E2M1"
"N04:128:4096:41:bf16:0:rint:0:1:0:0:large+E1M2"
"N05:128:4096:36:bf16:1:rint:0:1:0:0:large+E4M3+qalg1"

# --- M2 huge (mode=2): x in [-30000,30000], gamma=10 ---
"N06:128:4096:36:bf16:0:rint:0:2:0:0:huge+E4M3"
"N07:128:4096:35:bf16:0:rint:0:2:0:0:huge+E5M2"
"N08:128:4096:40:bf16:0:floor:0:2:0:0:huge+E2M1"
"N09:128:4096:41:bf16:0:rint:0:2:0:0:huge+E1M2"
"N10:128:4096:36:fp16:0:rint:0:2:0:0:huge+fp16"
"N11:128:4096:36:fp32:0:rint:0:2:0:0:huge+fp32"

# --- M3 zeros (mode=3): all zero input ---
"N12:128:4096:36:bf16:0:rint:0:3:0:0:zeros+E4M3"
"N13:128:4096:40:bf16:0:floor:0:3:0:0:zeros+E2M1"
"N14:128:4096:36:bf16:0:rint:1:3:0:0:zeros+E4M3+beta"
"N15:128:4096:41:bf16:0:rint:0:3:0:0:zeros+E1M2"

# --- M4 cancellation (mode=4): x2 approx -x1 ---
"N16:128:4096:36:bf16:0:rint:0:4:0:0:cancel+E4M3"
"N17:128:4096:40:bf16:0:floor:0:4:0:0:cancel+E2M1"
"N18:128:4096:36:bf16:1:rint:0:4:0:0:cancel+E4M3+qalg1"
"N19:128:4096:36:fp16:0:rint:0:4:0:0:cancel+fp16"

# --- M5 tiny (mode=5): x in [-1e-4,1e-4], gamma=0.01 ---
"N20:128:4096:36:bf16:0:rint:0:5:0:0:tiny+E4M3"
"N21:128:4096:35:bf16:0:rint:0:5:0:0:tiny+E5M2"
"N22:128:4096:40:bf16:0:floor:0:5:0:0:tiny+E2M1"
"N23:128:4096:41:bf16:0:rint:0:5:0:0:tiny+E1M2"

# --- M6 identical (mode=6): all x1=5.0 ---
"N24:128:4096:36:bf16:0:rint:0:6:0:0:identical+E4M3"
"N25:128:4096:40:bf16:0:floor:0:6:0:0:identical+E2M1"
"N26:128:4096:36:bf16:1:rint:0:6:0:0:identical+E4M3+qalg1"

# --- M7 single_spike (mode=7): row[0]=10000, rest=0 ---
"N27:128:4096:36:bf16:0:rint:0:7:0:0:spike+E4M3"
"N28:128:4096:35:bf16:0:rint:0:7:0:0:spike+E5M2"
"N29:128:4096:40:bf16:0:floor:0:7:0:0:spike+E2M1"
"N30:128:4096:41:bf16:0:rint:0:7:0:0:spike+E1M2"

# --- M8 large_gamma (mode=8): multiple gamma levels ---
"N31:128:4096:36:bf16:0:rint:0:8:50:0:lgamma50+E4M3"
"N32:128:4096:36:bf16:0:rint:0:8:200:0:lgamma200+E4M3"
"N33:128:4096:36:bf16:0:rint:0:8:500:0:lgamma500+E4M3"
"N34:128:4096:36:bf16:0:rint:0:8:1000:0:lgamma1000+E4M3"
"N35:128:4096:35:bf16:0:rint:0:8:500:0:lgamma500+E5M2"
"N36:128:4096:35:bf16:0:rint:0:8:50000:0:lgamma50k+E5M2"
"N37:128:4096:40:bf16:0:floor:0:8:5:0:lgamma5+E2M1"
"N38:128:4096:40:bf16:0:floor:0:8:50:0:lgamma50+E2M1"
"N39:128:4096:41:bf16:0:rint:0:8:2:0:lgamma2+E1M2"
"N40:128:4096:41:bf16:0:rint:0:8:10:0:lgamma10+E1M2"
"N41:128:4096:36:bf16:0:rint:1:8:500:0:lgamma500+E4M3+beta"
"N42:128:4096:36:bf16:1:rint:0:8:500:0:lgamma500+E4M3+qalg1"

# --- M9 zero_gamma (mode=9): gamma=0 ---
"N43:128:4096:36:bf16:0:rint:0:9:0:0:zgamma+E4M3"
"N44:128:4096:40:bf16:0:floor:0:9:0:0:zgamma+E2M1"
"N45:128:4096:36:bf16:0:rint:1:9:0:0:zgamma+E4M3+beta"
"N46:128:4096:41:bf16:0:rint:0:9:0:0:zgamma+E1M2"

# --- M10 neg_gamma (mode=10): gamma=-1.0 ---
"N47:128:4096:36:bf16:0:rint:0:10:0:0:negamma+E4M3"
"N48:128:4096:35:bf16:0:rint:0:10:0:0:negamma+E5M2"
"N49:128:4096:40:bf16:0:floor:0:10:0:0:negamma+E2M1"
"N50:128:4096:41:bf16:0:rint:0:10:0:0:negamma+E1M2"

# --- M11 large_beta (mode=11): gamma=1, beta=100 ---
"N51:128:4096:36:bf16:0:rint:1:11:0:100:lbeta+E4M3"
"N52:128:4096:40:bf16:1:round:1:11:0:100:lbeta+E2M1+qalg1"
"N53:128:4096:35:bf16:0:rint:1:11:0:100:lbeta+E5M2"

# --- M12 outlier_block (mode=12): per-32-block outlier ---
"N54:128:4096:36:bf16:0:rint:0:12:0:0:outlier+E4M3"
"N55:128:4096:35:bf16:0:rint:0:12:0:0:outlier+E5M2"
"N56:128:4096:40:bf16:0:floor:0:12:0:0:outlier+E2M1"
"N57:128:4096:36:bf16:1:rint:0:12:0:0:outlier+E4M3+qalg1"
"N58:128:4096:41:bf16:0:rint:0:12:0:0:outlier+E1M2"

# --- M13 near_type_max (mode=13): gamma -> 95% type_max ---
"N59:128:4096:36:bf16:0:rint:0:13:0:0:nearmax+E4M3"
"N60:128:4096:35:bf16:0:rint:0:13:0:0:nearmax+E5M2"
"N61:128:4096:40:bf16:0:floor:0:13:0:0:nearmax+E2M1"
"N62:128:4096:41:bf16:0:rint:0:13:0:0:nearmax+E1M2"
"N63:128:4096:36:bf16:1:rint:0:13:0:0:nearmax+E4M3+qalg1"

# --- Shape boundary variants ---
"N64:128:64:36:bf16:0:rint:0:8:500:0:lgamma500+E4M3+cols64"
"N65:16:16384:36:bf16:0:rint:0:8:500:0:lgamma500+E4M3+cols16k"
"N66:1:4096:36:bf16:0:rint:0:2:0:0:huge+E4M3+1row"
"N67:128:33:40:bf16:0:floor:0:5:0:0:tiny+E2M1+cols33"
"N68:128:32:36:bf16:0:rint:0:12:0:0:outlier+E4M3+cols32"
)

# ============================================================
# Execution loop
# ============================================================
echo "============================================================" | tee "$LOG"
echo "  Boundary-value test suite (N01-N68)" | tee -a "$LOG"
echo "  Start: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG"
echo "  Total cases: ${#CASES[@]}" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

TOTAL=0; PASS=0; FAIL=0; ERROR=0
CASE_NUM=0

for entry in "${CASES[@]}"; do
    IFS=':' read -r id rows cols dst_type input_dtype quant_alg round_mode use_beta data_mode gamma_val beta_val description <<< "$entry"
    CASE_NUM=$((CASE_NUM + 1))

    # Single-case filter
    if [ -n "$SINGLE_CASE" ] && [ "$id" != "$SINGLE_CASE" ]; then
        continue
    fi

    # Range filter
    if [ $CASE_NUM -lt $START_IDX ] || [ $CASE_NUM -gt $END_IDX ]; then
        continue
    fi

    TOTAL=$((TOTAL + 1))
    OUTDIR="$RESULTS_BASE/$id"
    CASE_LOG="/tmp/cannsim_${id}.txt"

    echo "" | tee -a "$LOG"
    echo "--- [$CASE_NUM] $id: ${rows}x${cols} ${input_dtype}->dst${dst_type} beta=${use_beta} mode=${data_mode} gamma=${gamma_val} beta_val=${beta_val} ---" | tee -a "$LOG"
    echo "    $description" | tee -a "$LOG"
    START_TIME=$(date +%s)

    # Build environment
    ENV_VARS="TEST_ROWS=$rows TEST_COLS=$cols TEST_DST_TYPE=$dst_type TEST_INPUT_DTYPE=$input_dtype TEST_BETA=$use_beta TEST_ROUND_MODE=$round_mode TEST_QUANT_ALG=$quant_alg TEST_DATA_MODE=$data_mode"
    if [ "$gamma_val" != "0" ]; then
        ENV_VARS="$ENV_VARS TEST_GAMMA_VAL=$gamma_val"
    fi
    if [ "$beta_val" != "0" ]; then
        ENV_VARS="$ENV_VARS TEST_BETA_VAL=$beta_val"
    fi

    # Execute (must run from examples/ directory)
    cd "$EXAMPLES"
    eval "$ENV_VARS ./test_aclnn_add_rms_norm_dynamic_mx_quant" > "$CASE_LOG" 2>&1 || true

    END_TIME=$(date +%s)
    ELAPSED=$((END_TIME - START_TIME))

    # Checkpoint 1: workspaceSize
    if ! grep -q "workspaceSize" "$CASE_LOG"; then
        echo "    EXEC_FAIL: no workspaceSize output (${ELAPSED}s)" | tee -a "$LOG"
        ERROR=$((ERROR + 1))
        mkdir -p "$OUTDIR"
        cp "$CASE_LOG" "$OUTDIR/cannsim_output.txt"
        echo "{\"id\":\"$id\",\"status\":\"EXEC_FAIL\",\"reason\":\"no workspaceSize\",\"elapsed\":$ELAPSED}" > "$OUTDIR/precision_result.json"
        continue
    fi

    # Checkpoint 2: execution completed
    if ! grep -q "Operator execution completed" "$CASE_LOG"; then
        echo "    EXEC_FAIL: operator not completed (${ELAPSED}s)" | tee -a "$LOG"
        ERROR=$((ERROR + 1))
        mkdir -p "$OUTDIR"
        cp "$CASE_LOG" "$OUTDIR/cannsim_output.txt"
        echo "{\"id\":\"$id\",\"status\":\"EXEC_FAIL\",\"reason\":\"no completion\",\"elapsed\":$ELAPSED}" > "$OUTDIR/precision_result.json"
        continue
    fi

    # Checkpoint 3: output files exist and non-empty
    OUTPUT_OK=true
    for f in output_y.bin output_mxscale.bin output_x.bin; do
        if [ ! -f "$EXAMPLES/$f" ] || [ ! -s "$EXAMPLES/$f" ]; then
            OUTPUT_OK=false
            break
        fi
    done

    if [ "$OUTPUT_OK" != "true" ]; then
        echo "    EXEC_FAIL: missing/empty output (${ELAPSED}s)" | tee -a "$LOG"
        ERROR=$((ERROR + 1))
        mkdir -p "$OUTDIR"
        cp "$CASE_LOG" "$OUTDIR/cannsim_output.txt"
        echo "{\"id\":\"$id\",\"status\":\"EXEC_FAIL\",\"reason\":\"missing output\",\"elapsed\":$ELAPSED}" > "$OUTDIR/precision_result.json"
        continue
    fi

    echo "    Sim done (${ELAPSED}s), running golden comparison..." | tee -a "$LOG"

    # Copy outputs to case directory
    rm -rf "$OUTDIR"
    mkdir -p "$OUTDIR"
    for f in output_y.bin output_mxscale.bin output_x.bin \
             input_x1.bin input_x2.bin input_gamma.bin \
             input_x1_fp32.bin input_x2_fp32.bin input_gamma_fp32.bin \
             input_beta.bin input_beta_fp32.bin \
             test_meta.txt; do
        cp "$EXAMPLES/$f" "$OUTDIR/" 2>/dev/null || true
    done
    cp "$CASE_LOG" "$OUTDIR/cannsim_output.txt"

    # Golden comparison
    cd "$OUTDIR"
    GOLDEN_LOG="$OUTDIR/golden_output.txt"
    python3 "$GOLDEN" --bin-dir . --dst-type "$dst_type" --input-dtype "$input_dtype" > "$GOLDEN_LOG" 2>&1
    GOLDEN_RC=$?

    # Parse result
    if [ -f "$OUTDIR/precision_result.json" ]; then
        OVERALL=$(python3 -c "import json; r=json.load(open('precision_result.json')); print(r.get('overall','UNKNOWN'))" 2>/dev/null)
        Y_COS=$(python3 -c "import json; r=json.load(open('precision_result.json')); print(f\"{r.get('y',{}).get('cos_sim',0):.6f}\")" 2>/dev/null)

        if [ "$OVERALL" = "PASS" ]; then
            PASS=$((PASS + 1))
            echo "    PASS (y_cos=$Y_COS, ${ELAPSED}s)" | tee -a "$LOG"
        else
            FAIL=$((FAIL + 1))
            echo "    FAIL (y_cos=$Y_COS, ${ELAPSED}s)" | tee -a "$LOG"
        fi
    else
        ERROR=$((ERROR + 1))
        echo "    GOLDEN_ERROR: golden script failed (rc=$GOLDEN_RC, ${ELAPSED}s)" | tee -a "$LOG"
        echo "{\"id\":\"$id\",\"status\":\"GOLDEN_ERROR\",\"reason\":\"golden script failed\",\"elapsed\":$ELAPSED}" > "$OUTDIR/precision_result.json"
    fi

    # Progress update
    DONE=$((PASS + FAIL + ERROR))
    echo "{\"suite\":\"boundary\",\"done\":$DONE,\"pass\":$PASS,\"fail\":$FAIL,\"error\":$ERROR,\"current\":\"$id\",\"timestamp\":\"$(date -Iseconds)\"}" > "$RESULTS_BASE/boundary_progress.json"
done

# ============================================================
# Summary report
# ============================================================
echo "" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
echo "  Boundary test suite complete" | tee -a "$LOG"
echo "  End: $(date '+%Y-%m-%d %H:%M:%S')" | tee -a "$LOG"
echo "  Results: $TOTAL total, $PASS passed, $FAIL failed, $ERROR errors" | tee -a "$LOG"
if [ $TOTAL -gt 0 ]; then
    PCT=$((PASS * 100 / TOTAL))
    echo "  Pass rate: ${PCT}%" | tee -a "$LOG"
fi
echo "============================================================" | tee -a "$LOG"

# Generate boundary aggregate report
python3 << 'PYEOF'
import json, glob, os

base = os.environ.get("RESULTS_BASE", "/mnt/workspace/code/ascendc-agent/output/add_rms_norm_dynamic_mx_quant/results")
boundary_ids = [f"N{i:02d}" for i in range(1, 69)]
results = []
for bid in boundary_ids:
    f = os.path.join(base, bid, "precision_result.json")
    if os.path.exists(f):
        try:
            with open(f) as fp:
                r = json.load(fp)
                r["case_dir"] = bid
                results.append(r)
        except:
            pass

passed = sum(1 for r in results if r.get("overall") == "PASS")
failed = sum(1 for r in results if r.get("overall") == "FAIL")
errors = sum(1 for r in results if r.get("status", "").endswith("ERROR") or r.get("status", "").endswith("FAIL"))
total = len(results)

report = {
    "operator": "AddRmsNormDynamicMxQuant",
    "suite": "boundary_values",
    "platform": "ascend950",
    "method": "cannsim",
    "total": total,
    "passed": passed,
    "failed": failed,
    "errors": errors,
    "pass_rate": f"{100*passed/total:.1f}%" if total > 0 else "N/A",
    "results": results
}

report_path = f"{base}/boundary_aggregate_report.json"
with open(report_path, "w") as fp:
    json.dump(report, fp, indent=2)

print(f"\n=== BOUNDARY RESULTS: {passed}/{total} PASSED, {failed} FAILED, {errors} ERRORS ===")
for r in results:
    status = r.get("overall", r.get("status", "UNKNOWN"))
    y_cos = r.get("y", {}).get("cos_sim", "N/A")
    case_id = r.get("case_dir", r.get("id", "?"))
    if isinstance(y_cos, float):
        print(f"  {case_id:8s} y_cos={y_cos:.6f}  {status}")
    else:
        print(f"  {case_id:8s} {status}")
print(f"\nReport: {report_path}")
PYEOF

echo "" | tee -a "$LOG"
echo "Log: $LOG" | tee -a "$LOG"
echo "Results: $RESULTS_BASE/" | tee -a "$LOG"
