#!/bin/bash
# Run cannsim record on all failing precision cases.
# INT8: case_3, case_4, case_5, case_7, case_9, case_10, case_11
# FP16: case_2, case_4, case_5
# Uses absolute paths — required by cannsim.

# Don't exit on single case failure

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$SCRIPT_DIR/build"
BINARY="$BUILD_DIR/conv2d_small"
LOG_FILE="$SCRIPT_DIR/cannsim_all.log"
TESTDATA="$SCRIPT_DIR/testdata"

source /home/hanrui/workspaces/cann-9.0.0/bin/setenv.bash

echo "================================================" | tee "$LOG_FILE"
echo "cannsim record for failing cases" | tee -a "$LOG_FILE"
echo "Started at $(date)" | tee -a "$LOG_FILE"
echo "================================================" | tee -a "$LOG_FILE"

# Format: type:case_idx:case_idx input_abs_path output_abs_path [extra_flags]
FAILING_CASES=(
    "int8:3:3 $TESTDATA/int8_case_3/input $TESTDATA/int8_case_3/output"
    "int8:4:4 $TESTDATA/int8_case_4/input $TESTDATA/int8_case_4/output"
    "int8:5:5 $TESTDATA/int8_case_5/input $TESTDATA/int8_case_5/output"
    "int8:7:7 $TESTDATA/int8_case_7/input $TESTDATA/int8_case_7/output"
    "int8:9:9 $TESTDATA/int8_case_9/input $TESTDATA/int8_case_9/output"
    "int8:10:10 $TESTDATA/int8_case_10/input $TESTDATA/int8_case_10/output"
    # int8_case_11 already done
    "fp16:2:2 $TESTDATA/fp16_case_2/input $TESTDATA/fp16_case_2/output --fp16"
    "fp16:4:4 $TESTDATA/fp16_case_4/input $TESTDATA/fp16_case_4/output --fp16"
    "fp16:5:5 $TESTDATA/fp16_case_5/input $TESTDATA/fp16_case_5/output --fp16"
)

TOTAL=${#FAILING_CASES[@]}
COUNT=0
FAILED_CANNSIM=()

for entry in "${FAILING_CASES[@]}"; do
    IFS=':' read -r dtype case_idx app_args <<< "$entry"
    COUNT=$((COUNT + 1))

    CASE_NAME="${dtype}_case_${case_idx}"
    OUTPUT_DIR="$SCRIPT_DIR/testdata/${CASE_NAME}/cannsim_output"

    echo "" | tee -a "$LOG_FILE"
    echo "========================================" | tee -a "$LOG_FILE"
    echo "[$COUNT/$TOTAL] $CASE_NAME" | tee -a "$LOG_FILE"
    echo "  args: $app_args" | tee -a "$LOG_FILE"
    echo "  output: $OUTPUT_DIR" | tee -a "$LOG_FILE"
    echo "  started at $(date)" | tee -a "$LOG_FILE"
    echo "========================================" | tee -a "$LOG_FILE"

    rm -rf "$OUTPUT_DIR"
    mkdir -p "$OUTPUT_DIR"

    if cannsim record "$BINARY" \
        -u "$app_args" \
        -o "$OUTPUT_DIR" \
        -s Ascend950 \
        --gen-report >> "$LOG_FILE" 2>&1; then
        echo "  [PASS] $CASE_NAME completed at $(date)" | tee -a "$LOG_FILE"
    else
        echo "  [FAIL] $CASE_NAME failed at $(date)" | tee -a "$LOG_FILE"
        FAILED_CANNSIM+=("$CASE_NAME")
    fi
done

echo "" | tee -a "$LOG_FILE"
echo "================================================" | tee -a "$LOG_FILE"
echo "All done at $(date)" | tee -a "$LOG_FILE"
echo "Total: $TOTAL, Failed: ${#FAILED_CANNSIM[@]}" | tee -a "$LOG_FILE"
if [ ${#FAILED_CANNSIM[@]} -gt 0 ]; then
    echo "CanNSim failures: ${FAILED_CANNSIM[*]}" | tee -a "$LOG_FILE"
fi
echo "================================================" | tee -a "$LOG_FILE"
