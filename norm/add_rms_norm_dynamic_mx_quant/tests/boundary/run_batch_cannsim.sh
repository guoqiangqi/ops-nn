#!/bin/bash
# Batch cannsim test for AddRmsNormDynamicMxQuant
# Covers: dtype combinations, shapes, data modes, scale_alg, beta, round_mode
set -o pipefail

CANN=/mnt/workspace/soft/cann-9.0.0/cann-9.0.0
VENDOR=custom_nn
BINARY_DIR="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/examples"
GOLDEN_SCRIPT="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/tests/boundary/golden_add_rms_norm_dynamic_mx_quant.py"
RESULTS_DIR="/mnt/workspace/code/ops-nn/norm/add_rms_norm_dynamic_mx_quant/tests/boundary/results"

export ASCEND_HOME_PATH=$CANN
export ASCEND_TOOLKIT_HOME=$CANN
export ASCEND_OPP_PATH=$CANN/opp
export ASCEND_AICPU_PATH=$CANN
export ASCEND_CUSTOM_OPP_PATH=$CANN/opp/vendors/$VENDOR
export PATH=$CANN/bin:$CANN/tools/ccec_compiler/bin:/usr/local/bin:/usr/bin:/bin:$PATH

CAMODEL=$CANN/tools/simulator/Ascend950PR_9599/camodel
export LD_LIBRARY_PATH=${CAMODEL}:$CANN/lib64:$CANN/aarch64-linux/lib64:$CANN/opp/vendors/$VENDOR/op_api/lib:$CANN/opp/vendors/$VENDOR/op_proto/lib/linux/aarch64:$CANN/opp/vendors/$VENDOR/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:$CANN/lib64/plugin/opskernel:$CANN/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver

mkdir -p "$RESULTS_DIR"
mkdir -p "$BINARY_DIR"/{log/ub_log,log_ca,run_log}

PASS=0
FAIL=0
SKIP=0
TOTAL=0
SUMMARY=""

run_case() {
    local name="$1"
    local rows="$2"
    local cols="$3"
    local dst_type="$4"
    local input_dtype="$5"
    local data_mode="$6"
    local scale_alg="$7"
    local beta="$8"
    local round_mode="$9"

    TOTAL=$((TOTAL + 1))
    local case_dir="$RESULTS_DIR/$name"
    mkdir -p "$case_dir"

    echo "================================================================"
    echo "[$TOTAL] $name"
    echo "  rows=$rows cols=$cols dst=$dst_type input=$input_dtype mode=$data_mode alg=$scale_alg beta=$beta round=$round_mode"
    echo "================================================================"

    # Run simulation
    cd "$BINARY_DIR"
    export TEST_ROWS=$rows TEST_COLS=$cols TEST_DST_TYPE=$dst_type
    export TEST_INPUT_DTYPE=$input_dtype TEST_DATA_MODE=$data_mode
    export TEST_SCALE_ALG=$scale_alg TEST_BETA=$beta TEST_ROUND_MODE=$round_mode

    ./test_binary > "$case_dir/sim.log" 2>&1
    local sim_exit=$?

    # Check simulation success (134=SIGABRT from camodel cleanup is OK)
    if ! grep -q "Operator execution completed successfully" "$case_dir/sim.log"; then
        echo "  FAIL: Simulation did not complete"
        grep -i "ERROR" "$case_dir/sim.log" | head -5
        FAIL=$((FAIL + 1))
        SUMMARY="${SUMMARY}\nFAIL  $name  (sim failed)"
        # Copy output files anyway
        cp -f input_*.bin output_*.bin test_meta.txt "$case_dir/" 2>/dev/null
        return
    fi

    # Copy output files
    cp -f input_*.bin output_*.bin test_meta.txt "$case_dir/"

    # Run golden comparison
    local dst_name=""
    case $dst_type in
        35) dst_name="FP8_E5M2" ;;
        36) dst_name="FP8_E4M3FN" ;;
        40) dst_name="FP4_E2M1" ;;
        41) dst_name="FP4_E1M2" ;;
    esac

    python3 "$GOLDEN_SCRIPT" --bin-dir "$case_dir" --dst-type "$dst_type" --input-dtype "$input_dtype" > "$case_dir/golden.log" 2>&1
    local golden_exit=$?

    if [ $golden_exit -ne 0 ]; then
        echo "  FAIL: Golden script error (exit=$golden_exit)"
        tail -5 "$case_dir/golden.log"
        FAIL=$((FAIL + 1))
        SUMMARY="${SUMMARY}\nFAIL  $name  (golden error)"
        return
    fi

    # Check PASS/FAIL from golden output
    if grep -q "OVERALL: PASS" "$case_dir/golden.log"; then
        local cos_y=$(grep "y:.*cos_sim=" "$case_dir/golden.log" | head -1 | sed 's/.*cos_sim=\([0-9.]*\).*/\1/')
        local cos_x=$(grep "x_out:.*cos_sim=" "$case_dir/golden.log" | head -1 | sed 's/.*cos_sim=\([0-9.]*\).*/\1/')
        echo "  PASS  x_out_cos=$cos_x  y_cos=$cos_y"
        PASS=$((PASS + 1))
        SUMMARY="${SUMMARY}\nPASS  $name  x_cos=$cos_x y_cos=$cos_y"
    else
        echo "  FAIL: Precision check failed"
        grep -A2 "PRECISION SUMMARY" "$case_dir/golden.log"
        FAIL=$((FAIL + 1))
        SUMMARY="${SUMMARY}\nFAIL  $name  (precision)"
    fi
}

echo "Starting batch cannsim tests..."
echo "Binary: $BINARY_DIR/test_binary"
echo "Results: $RESULTS_DIR"
echo ""

# ============================================================
# Group 1: dtype combinations (default shape [2,128], mode=0)
# ============================================================
#               name                         rows cols dst  input  mode alg beta round
run_case "dtype_bf16_fp8e4m3"                 2   128   36   bf16    0   0   0   rint
run_case "dtype_bf16_fp8e5m2"                 2   128   35   bf16    0   0   0   rint
run_case "dtype_bf16_fp4e2m1"                 2   128   40   bf16    0   0   0   rint
run_case "dtype_bf16_fp4e1m2"                 2   128   41   bf16    0   0   0   rint
run_case "dtype_fp16_fp8e4m3"                 2   128   36   fp16    0   0   0   rint
run_case "dtype_fp16_fp8e5m2"                 2   128   35   fp16    0   0   0   rint
run_case "dtype_fp16_fp4e2m1"                 2   128   40   fp16    0   0   0   rint
run_case "dtype_fp32_fp8e4m3"                 2   128   36   fp32    0   0   0   rint
run_case "dtype_fp32_fp4e2m1"                 2   128   40   fp32    0   0   0   rint

# ============================================================
# Group 2: shape variations (bf16 -> fp8_e4m3fn)
# ============================================================
run_case "shape_1x64"                         1    64   36   bf16    0   0   0   rint
run_case "shape_1x128"                        1   128   36   bf16    0   0   0   rint
run_case "shape_4x256"                        4   256   36   bf16    0   0   0   rint
run_case "shape_8x512"                        8   512   36   bf16    0   0   0   rint
run_case "shape_16x1024"                     16  1024   36   bf16    0   0   0   rint
run_case "shape_2x33"                         2    33   36   bf16    0   0   0   rint
run_case "shape_3x65"                         3    65   36   bf16    0   0   0   rint
run_case "shape_1x4096"                       1  4096   36   bf16    0   0   0   rint

# ============================================================
# Group 3: data modes (bf16 -> fp8_e4m3fn, [2,128])
# ============================================================
run_case "data_large"                         2   128   36   bf16    1   0   0   rint
run_case "data_huge"                          2   128   36   bf16    2   0   0   rint
run_case "data_zeros"                         2   128   36   bf16    3   0   0   rint
run_case "data_cancel"                        2   128   36   bf16    4   0   0   rint
run_case "data_tiny"                          2   128   36   bf16    5   0   0   rint
run_case "data_identical"                     2   128   36   bf16    6   0   0   rint
run_case "data_spike"                         2   128   36   bf16    7   0   0   rint
run_case "data_large_gamma"                   2   128   36   bf16    8   0   0   rint
run_case "data_zero_gamma"                    2   128   36   bf16    9   0   0   rint
run_case "data_neg_gamma"                     2   128   36   bf16   10   0   0   rint
run_case "data_outlier_block"                 2   128   36   bf16   12   0   0   rint
run_case "data_near_max"                      2   128   36   bf16   13   0   0   rint

# ============================================================
# Group 4: scale_alg=1 (ceil exponent, FP8 only)
# ============================================================
run_case "alg1_bf16_fp8e4m3"                  2   128   36   bf16    0   1   0   rint
run_case "alg1_bf16_fp8e5m2"                  2   128   35   bf16    0   1   0   rint
run_case "alg1_fp16_fp8e4m3"                  2   128   36   fp16    0   1   0   rint

# ============================================================
# Group 5: with beta
# ============================================================
run_case "beta_bf16_fp8e4m3"                  2   128   36   bf16    0   0   1   rint
run_case "beta_bf16_fp4e2m1"                  2   128   40   bf16    0   0   1   rint
run_case "beta_fp16_fp8e4m3"                  2   128   36   fp16    0   0   1   rint
run_case "beta_large_data"                    2   128   36   bf16   11   0   1   rint

# ============================================================
# Group 6: round modes (FP4 only — rint/floor/round differ)
# ============================================================
run_case "round_floor_fp4e2m1"                2   128   40   bf16    0   0   0   floor
run_case "round_round_fp4e2m1"                2   128   40   bf16    0   0   0   round
run_case "round_floor_fp4e1m2"                2   128   41   bf16    0   0   0   floor

# ============================================================
# Group 7: cross combinations (large shape + different dtypes)
# ============================================================
run_case "cross_fp16_fp4e2m1_4x256"           4   256   40   fp16    0   0   0   rint
run_case "cross_bf16_fp8e4m3_8x512_large"     8   512   36   bf16    1   0   0   rint
run_case "cross_bf16_fp4e2m1_beta_4x256"      4   256   40   bf16    0   0   1   rint

echo ""
echo "============================================================"
echo "BATCH TEST SUMMARY"
echo "============================================================"
echo "Total: $TOTAL  Pass: $PASS  Fail: $FAIL  Skip: $SKIP"
echo ""
echo -e "$SUMMARY"
echo ""
echo "Detailed logs: $RESULTS_DIR/<case_name>/"
