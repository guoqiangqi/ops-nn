#!/bin/bash
# run_all.sh — 完整流程：生成用例 → 编译 → 逐个跑 cannsim → golden 对比
#
# Usage: bash run_all.sh
# 或只跑单个: bash run_all.sh <case_name>

set +e  # don't exit on error — we handle failures per case

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CASES_DIR="$SCRIPT_DIR/cases"
EXAMPLES_DIR="$(dirname "$SCRIPT_DIR")"
GOLDEN="$SCRIPT_DIR/../../../../../../ascendc-agent/output/rms_norm_s_dynamic_mx_quant/golden_rms_norm_dynamic_mx_quant.py"
# fallback: try relative to op dir
if [ ! -f "$GOLDEN" ]; then
    GOLDEN="/mnt/workspace/w00947675/ascendc-agent/output/rms_norm_s_dynamic_mx_quant/golden_rms_norm_dynamic_mx_quant.py"
fi

CANN=/mnt/workspace/w00947675/Ascend/cann-9.0.0
VENDOR=custom_nn

# ============================================================
# Step 0: Environment
# ============================================================
export ASCEND_HOME_PATH=$CANN
export ASCEND_TOOLKIT_HOME=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
export ASCEND_CUSTOM_OPP_PATH=$CANN/vendors/$VENDOR
export PATH=$CANN/bin:$CANN/aarch64-linux/ccec_compiler/bin:$PATH

CAMODEL=$CANN/aarch64-linux/simulator/Ascend950PR_9599/camodel
export LD_LIBRARY_PATH=${CAMODEL}:$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64:$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$CANN/lib64/plugin/opskernel:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

# ============================================================
# Step 1: Generate test cases
# ============================================================
echo "=========================================="
echo "Step 1: Generating test cases"
echo "=========================================="
python3 "$SCRIPT_DIR/generate_cases.py"

# ============================================================
# Step 2: Compile cannsim_runner
# ============================================================
BINARY="$SCRIPT_DIR/cannsim_runner"
echo ""
echo "=========================================="
echo "Step 2: Compiling cannsim_runner"
echo "=========================================="
g++ -std=c++17 -O2 "$SCRIPT_DIR/cannsim_runner.cpp" \
    -I$CANN/aarch64-linux/include \
    -I$CANN/vendors/$VENDOR/op_api/include \
    -L$CANN/aarch64-linux/lib64 \
    -L$CANN/vendors/$VENDOR/op_api/lib \
    -lascendcl -lnnopbase -lcust_opapi -lascendc_runtime \
    -Wl,-rpath,$CANN/aarch64-linux/lib64:$CANN/vendors/$VENDOR/op_api/lib \
    -o "$BINARY"
echo "Compiled: $BINARY"

# ============================================================
# Step 3: Run cannsim + golden for each case
# ============================================================
echo ""
echo "=========================================="
echo "Step 3: Running cannsim + golden comparison"
echo "=========================================="

PASS=0; FAIL=0; ZERO=0; ERROR=0
TARGET_CASE="${1:-}"  # optional: only run this case

for case_dir in "$CASES_DIR"/*/; do
    name=$(basename "$case_dir")

    # If target specified, skip others
    if [ -n "$TARGET_CASE" ] && [ "$name" != "$TARGET_CASE" ]; then
        continue
    fi

    echo ""
    echo "--- [$name] ---"

    # 3a. Record start time
    START_TS=$(date +%s)

    # 3b. Run cannsim (creates cannsim work dirs in case_dir)
    cd "$case_dir"
    mkdir -p log/ub_log log_ca run_log 2>/dev/null

    "$BINARY" "$case_dir" > cannsim_log.txt 2>&1
    grep -E "(Case:|Execute|nonzero|WARN.*y|FAIL)" cannsim_log.txt || true

    cd "$SCRIPT_DIR"

    # 3c. Verify output files exist and are fresh
    y_file="$case_dir/output_y.bin"
    mx_file="$case_dir/output_mxscale.bin"

    if [ ! -f "$y_file" ] || [ ! -f "$mx_file" ]; then
        echo "  [ERROR] Output files missing after cannsim"
        ERROR=$((ERROR+1))
        continue
    fi

    y_ts=$(stat -c %Y "$y_file")
    if [ "$y_ts" -lt "$START_TS" ]; then
        echo "  [ERROR] output_y.bin is STALE (not written by this run)"
        ERROR=$((ERROR+1))
        continue
    fi

    # 3d. Check if output is all-zero
    nz=$(python3 -c "import numpy as np; print(np.count_nonzero(np.fromfile('$y_file', dtype=np.uint8)))")
    if [ "$nz" = "0" ]; then
        echo "  [ZERO] y is all zeros — kernel produced no output"
        ZERO=$((ZERO+1))
        continue
    fi

    # 3e. Run golden comparison
    echo "  Running golden comparison..."
    python3 "$GOLDEN" --bin-dir "$case_dir" > "$case_dir/golden_log.txt" 2>&1
    golden_rc=$?

    if [ $golden_rc -eq 2 ]; then
        echo "  [FAIL] Golden detected mismatch (device zero but golden non-zero, or vice versa)"
        tail -2 "$case_dir/golden_log.txt" 2>/dev/null
        FAIL=$((FAIL+1))
        continue
    fi

    if [ -f "$case_dir/precision_result.json" ]; then
        result=$(python3 -c "import json; r=json.load(open('${case_dir}precision_result.json')); print(r['overall'])")
        cos=$(python3 -c "import json; r=json.load(open('${case_dir}precision_result.json')); print(f\"{r['y']['cos_sim']:.6f}\")" 2>/dev/null || echo "?")
        echo "  [${result}] cos_sim=${cos}"
        if [ "$result" = "PASS" ]; then
            PASS=$((PASS+1))
        else
            FAIL=$((FAIL+1))
        fi
    else
        echo "  [ERROR] Golden did not produce precision_result.json"
        # Check golden log
        tail -3 "$case_dir/golden_log.txt" 2>/dev/null
        ERROR=$((ERROR+1))
    fi
done

# ============================================================
# Summary
# ============================================================
echo ""
echo "=========================================="
echo "SUMMARY"
echo "=========================================="
TOTAL=$((PASS+FAIL+ZERO+ERROR))
echo "  PASS:  $PASS"
echo "  FAIL:  $FAIL"
echo "  ZERO:  $ZERO (kernel output all zeros)"
echo "  ERROR: $ERROR (cannsim/golden execution error)"
echo "  TOTAL: $TOTAL"
echo "=========================================="
