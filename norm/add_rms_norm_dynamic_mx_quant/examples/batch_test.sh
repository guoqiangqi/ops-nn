#!/bin/bash
# Batch cannsim precision test for AddRmsNormDynamicMxQuant
# Covers: input_dtype × dst_type × data_mode × beta × quant_alg × shape
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GOLDEN=/mnt/workspace/code/ascendc-agent/output/add_rms_norm_dynamic_mx_quant/golden_add_rms_norm_dynamic_mx_quant.py

PASS=0
FAIL=0
TOTAL=0
FAIL_LIST=""

run_case() {
    local tag="$1"
    shift
    TOTAL=$((TOTAL + 1))
    printf "[%02d] %-60s " "$TOTAL" "$tag"

    # Run cannsim
    local sim_out
    sim_out=$(cd "$SCRIPT_DIR" && "$@" bash cannsim_exec.sh 2>&1)
    local sim_rc=$?

    # Check cannsim success (134=SIGABRT from camodel cleanup is OK)
    if ! echo "$sim_out" | grep -q "Operator execution completed"; then
        echo "FAIL (cannsim)"
        FAIL=$((FAIL + 1))
        FAIL_LIST="${FAIL_LIST}\n  [${TOTAL}] ${tag} — cannsim execution failed"
        return
    fi

    # Run golden comparison
    local gold_out
    gold_out=$(cd "$SCRIPT_DIR" && python3 "$GOLDEN" --bin-dir . 2>&1)

    if echo "$gold_out" | grep -q "OVERALL: PASS"; then
        # Extract key metrics
        local y_match
        y_match=$(echo "$gold_out" | grep "Exact bit match" | head -2 | tail -1 | grep -oP '\d+\.\d+%')
        echo "PASS  (y_match=${y_match})"
        PASS=$((PASS + 1))
    else
        echo "FAIL"
        FAIL=$((FAIL + 1))
        local details
        details=$(echo "$gold_out" | grep -E "cos_sim|exact_or|OVERALL")
        FAIL_LIST="${FAIL_LIST}\n  [${TOTAL}] ${tag}\n${details}\n"
    fi
}

echo "================================================================"
echo "  AddRmsNormDynamicMxQuant Comprehensive Precision Test"
echo "================================================================"
echo ""

# ---------------------------------------------------------------
# Group 1: All dtype combos, default data (mode 0), with beta
# ---------------------------------------------------------------
echo "--- Group 1: dtype coverage (mode=0, beta=1) ---"
for inp in bf16 fp16; do
    for dst in 36 35 40 41; do
        run_case "${inp}→dst${dst} mode0 beta" \
            env TEST_INPUT_DTYPE=$inp TEST_DST_TYPE=$dst TEST_BETA=1 TEST_DATA_MODE=0
    done
done

# ---------------------------------------------------------------
# Group 2: Stress data modes (bf16 → FP8_E4M3FN, with beta)
# ---------------------------------------------------------------
echo ""
echo "--- Group 2: data modes (bf16→E4M3, beta=1) ---"
for mode in 1 2 3 4 5 6 7 8 9 10 11 12 13; do
    run_case "bf16→E4M3 mode${mode} beta" \
        env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=36 TEST_BETA=1 TEST_DATA_MODE=$mode
done

# ---------------------------------------------------------------
# Group 3: No-beta variants
# ---------------------------------------------------------------
echo ""
echo "--- Group 3: no-beta (bf16, various dst+mode) ---"
run_case "bf16→E4M3 mode0 no-beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=36 TEST_BETA=0 TEST_DATA_MODE=0
run_case "bf16→E5M2 mode2 no-beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=35 TEST_BETA=0 TEST_DATA_MODE=2
run_case "bf16→FP4_E2M1 mode1 no-beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=40 TEST_BETA=0 TEST_DATA_MODE=1
run_case "fp16→E4M3 mode4 no-beta" \
    env TEST_INPUT_DTYPE=fp16 TEST_DST_TYPE=36 TEST_BETA=0 TEST_DATA_MODE=4

# ---------------------------------------------------------------
# Group 4: quant_alg=1 (ceil exponent, FP8 only)
# ---------------------------------------------------------------
echo ""
echo "--- Group 4: quant_alg=1 (ceil exponent) ---"
run_case "bf16→E4M3 mode0 qalg1 beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=36 TEST_BETA=1 TEST_QUANT_ALG=1 TEST_DATA_MODE=0
run_case "bf16→E5M2 mode0 qalg1 beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=35 TEST_BETA=1 TEST_QUANT_ALG=1 TEST_DATA_MODE=0
run_case "fp16→E4M3 mode1 qalg1 no-beta" \
    env TEST_INPUT_DTYPE=fp16 TEST_DST_TYPE=36 TEST_BETA=0 TEST_QUANT_ALG=1 TEST_DATA_MODE=1

# ---------------------------------------------------------------
# Group 5: Edge-case data modes with FP4
# ---------------------------------------------------------------
echo ""
echo "--- Group 5: FP4 edge cases ---"
run_case "bf16→FP4_E2M1 mode3(zeros) beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=40 TEST_BETA=1 TEST_DATA_MODE=3
run_case "bf16→FP4_E1M2 mode7(spike) beta" \
    env TEST_INPUT_DTYPE=bf16 TEST_DST_TYPE=41 TEST_BETA=1 TEST_DATA_MODE=7
run_case "fp16→FP4_E2M1 mode12(outlier) beta" \
    env TEST_INPUT_DTYPE=fp16 TEST_DST_TYPE=40 TEST_BETA=1 TEST_DATA_MODE=12
run_case "fp16→FP4_E1M2 mode13(near_max) beta" \
    env TEST_INPUT_DTYPE=fp16 TEST_DST_TYPE=41 TEST_BETA=1 TEST_DATA_MODE=13

# ---------------------------------------------------------------
# Summary
# ---------------------------------------------------------------
echo ""
echo "================================================================"
echo "  RESULTS: ${PASS} PASS / ${FAIL} FAIL / ${TOTAL} TOTAL"
echo "================================================================"
if [ $FAIL -gt 0 ]; then
    echo ""
    echo "FAILED CASES:"
    echo -e "$FAIL_LIST"
    exit 1
else
    echo "  ALL PASS!"
    exit 0
fi
