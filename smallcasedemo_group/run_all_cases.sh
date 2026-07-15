#!/bin/bash
# Run all test cases (INT8 + FP16) for the merged conv2d_small.
# - Skips INT8 cases whose L1 fullload footprint exceeds 512KB.
# Usage: ./run_all_cases.sh [build_dir]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${1:-$SCRIPT_DIR/build}"
GOLDEN_INT8_SCRIPT="$SCRIPT_DIR/generate_golden.py"
GOLDEN_FP16_SCRIPT="$SCRIPT_DIR/generate_golden_fp16.py"
GOLDEN_GROUP_SCRIPT="$SCRIPT_DIR/generate_golden_group.py"
BINARY="$BUILD_DIR/conv2d_small"

if [ ! -f "$BINARY" ]; then
    echo "Binary not found at $BINARY. Building..."
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    source /usr/local/Ascend/cann-9.1.0/set_env.sh
    cmake .. -DASC_DIR=/usr/local/Ascend/cann-9.1.0/x86_64-linux/lib64/cmake && make -j$(nproc)
    cd "$SCRIPT_DIR"
fi

# INT8 cases. Cases 1 and 6 omitted: L1 fullload > 512KB.
# Cases 10 (M-tail) and 11 (N-tail) come from the int8-golden tail tests.
INT8_CASE_IDX=(0 2 3 4 5 7 8 9 10 11)
INT8_CASE_PARAMS=(
    "1 128 88 160 128 1 1 2 2 1 1 0 0 0 0"   # 0
    "1 256 22 40 512 3 3 1 1 1 1 1 1 1 1"    # 2
    "1 256 22 40 512 1 1 1 1 1 1 0 0 0 0"    # 3
    "1 512 22 40 256 1 1 1 1 1 1 0 0 0 0"    # 4
    "1 256 44 80 256 1 1 2 2 1 1 0 0 0 0"    # 5
    "4 256 32 48 256 1 1 2 2 1 1 0 0 0 0"    # 7
    "4 256 16 24 256 3 3 1 1 1 1 1 1 1 1"    # 8
    "4 512 16 24 256 1 1 1 1 1 1 0 0 0 0"    # 9
    "1  64 40 40 32 1 1 1 1 1 1 0 0 0 0"     # 10 M-tail
    "1  64  3 1278 2 3 3 3 5 1 1 0 0 0 0"    # 11 N-tail
)

# Group conv cases (13-31). Cases 13-19: groups=2; 20-23: depthwise; 24-31: depthwise +/-bias.
# All use generate_golden_group.py.
GROUP_CASE_IDX=(13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47)

# FP16 cases (all fit fullload). Cases 2, 4, 5 excluded: L1 > 512KB.
FP16_CASE_IDX=(0 1 3)
FP16_CASE_PARAMS=(
    "1 128 44 80 256 1 1 1 1 1 1 0 0 0 0"    # 0 M-tiling test
    "1 128 48 40 64 1 1 1 1 1 1 0 0 0 0"     # 1
    "1 256 22 40 512 1 1 1 1 1 1 0 0 0 0"    # 3
)

PASS=0
FAIL=0
FAIL_NAMES=()

echo "================================================"
echo "Part 1: INT8 -> FP16 (${#INT8_CASE_IDX[@]} cases)"
echo "================================================"

for idx in "${!INT8_CASE_IDX[@]}"; do
    i="${INT8_CASE_IDX[$idx]}"
    echo "========================================"
    echo "INT8 Case $i: ${INT8_CASE_PARAMS[$idx]}"
    echo "========================================"

    read -r batch cin hin win cout kh kw sH sW dH dW pT pB pL pR <<< "${INT8_CASE_PARAMS[$idx]}"

    CASE_DIR="$SCRIPT_DIR/testdata/int8_case_$i"
    INPUT_DIR="$CASE_DIR/input"
    OUTPUT_DIR="$CASE_DIR/output"
    mkdir -p "$INPUT_DIR" "$OUTPUT_DIR"

    python3 "$GOLDEN_INT8_SCRIPT" \
        --out-dir "$INPUT_DIR" --seed "$i" \
        --n "$batch" --cin "$cin" --cout "$cout" \
        --h "$hin" --w "$win" --kh "$kh" --kw "$kw" \
        --stride-h "$sH" --stride-w "$sW" \
        --pad-top "$pT" --pad-bottom "$pB" \
        --pad-left "$pL" --pad-right "$pR" \
        --dilation-h "$dH" --dilation-w "$dW" > "$CASE_DIR/golden.log"

    "$BINARY" "$i" "$INPUT_DIR" "$OUTPUT_DIR" | tee "$CASE_DIR/run.log"

    if python3 -c "
import numpy as np
import sys
golden = np.fromfile('$INPUT_DIR/golden_out_fp16.bin', dtype=np.float16)
actual = np.fromfile('$OUTPUT_DIR/output.bin', dtype=np.float16)
if golden.shape != actual.shape:
    print(f'Shape mismatch: golden={golden.shape}, actual={actual.shape}')
    sys.exit(1)
diff = np.abs(golden.astype(np.float32) - actual.astype(np.float32))
max_diff = float(np.max(diff))
mean_diff = float(np.mean(diff))
mismatch = int(np.sum(golden != actual))
total = int(golden.size)
if mismatch == 0:
    print(f'PASS: exact match ({total} elements)')
    sys.exit(0)
rtol = 1e-3; atol = 1e-3
close = np.allclose(golden, actual, rtol=rtol, atol=atol)
print(f'Mismatch: {mismatch}/{total} elements differ')
print(f'Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}')
if close:
    print(f'PASS: within tolerance (rtol={rtol}, atol={atol})')
    sys.exit(0)
idx = np.where(golden != actual)[0][:10]
for j in idx:
    print(f'  [{j}] golden={golden[j]:.4f} actual={actual[j]:.4f} diff={diff[j]:.6f}')
print('FAIL')
sys.exit(1)
"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
        FAIL_NAMES+=("int8_case_$i")
    fi
    echo ""
done

echo "================================================"
echo "Part 2: Group Conv INT8 (\${#GROUP_CASE_IDX[@]} cases: 13-41)"
echo "================================================"

for case_i in "${GROUP_CASE_IDX[@]}"; do
    echo "========================================"
    echo "Group Conv Case $case_i"
    echo "========================================"

    CASE_DIR="$SCRIPT_DIR/testdata/int8_case_$case_i"
    INPUT_DIR="$CASE_DIR/input"
    OUTPUT_DIR="$CASE_DIR/output"
    mkdir -p "$INPUT_DIR" "$OUTPUT_DIR"

    python3 "$GOLDEN_GROUP_SCRIPT" \
        --out-dir "$INPUT_DIR" --seed "$case_i" --case-idx "$case_i" \
        > "$CASE_DIR/golden.log"

    "$BINARY" "$case_i" "$INPUT_DIR" "$OUTPUT_DIR" | tee "$CASE_DIR/run.log"

    if python3 -c "
import numpy as np
import sys
golden = np.fromfile('$INPUT_DIR/golden_out_fp16.bin', dtype=np.float16)
actual = np.fromfile('$OUTPUT_DIR/output.bin', dtype=np.float16)
if golden.shape != actual.shape:
    print(f'Shape mismatch: golden={golden.shape}, actual={actual.shape}')
    sys.exit(1)
diff = np.abs(golden.astype(np.float32) - actual.astype(np.float32))
max_diff = float(np.max(diff))
mean_diff = float(np.mean(diff))
mismatch = int(np.sum(golden != actual))
total = int(golden.size)
if mismatch == 0:
    print(f'PASS: exact match ({total} elements)')
    sys.exit(0)
rtol = 1e-3; atol = 1e-3
close = np.allclose(golden, actual, rtol=rtol, atol=atol)
print(f'Mismatch: {mismatch}/{total} elements differ')
print(f'Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}')
if close:
    print(f'PASS: within tolerance (rtol={rtol}, atol={atol})')
    sys.exit(0)
idx = np.where(golden != actual)[0][:10]
for j in idx:
    print(f'  [{j}] golden={golden[j]:.4f} actual={actual[j]:.4f} diff={diff[j]:.6f}')
print('FAIL')
sys.exit(1)
"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
        FAIL_NAMES+=("int8_case_$case_i")
    fi
    echo ""
done

echo "================================================"
echo "Part 3: FP16 -> FP16 (${#FP16_CASE_IDX[@]} cases, no scale)"
echo "================================================"

for idx in "${!FP16_CASE_IDX[@]}"; do
    case_i="${FP16_CASE_IDX[$idx]}"
    echo "========================================"
    echo "FP16 Case $case_i: ${FP16_CASE_PARAMS[$idx]}"
    echo "========================================"

    CASE_DIR="$SCRIPT_DIR/testdata/fp16_case_${case_i}"
    INPUT_DIR="$CASE_DIR/input"
    OUTPUT_DIR="$CASE_DIR/output"
    mkdir -p "$INPUT_DIR" "$OUTPUT_DIR"

    python3 "$GOLDEN_FP16_SCRIPT" \
        --out-dir "$INPUT_DIR" --seed "$case_i" --case-idx "$case_i" \
        > "$CASE_DIR/golden.log"

    "$BINARY" "$case_i" "$INPUT_DIR" "$OUTPUT_DIR" --fp16 | tee "$CASE_DIR/run.log"

    if python3 -c "
import numpy as np
import sys
golden = np.fromfile('$INPUT_DIR/golden_out_fp16.bin', dtype=np.float16)
actual = np.fromfile('$OUTPUT_DIR/output.bin', dtype=np.float16)
if golden.shape != actual.shape:
    print(f'Shape mismatch: golden={golden.shape}, actual={actual.shape}')
    sys.exit(1)
diff = np.abs(golden.astype(np.float32) - actual.astype(np.float32))
max_diff = float(np.max(diff))
mean_diff = float(np.mean(diff))
mismatch = int(np.sum(golden != actual))
total = int(golden.size)
rtol = 5e-3; atol = 5e-3
close = np.allclose(golden, actual, rtol=rtol, atol=atol)
print(f'Mismatch: {mismatch}/{total} elements differ')
print(f'Max diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}')
if close:
    print(f'PASS: within tolerance (rtol={rtol}, atol={atol})')
    sys.exit(0)
mask = ~np.isclose(golden.astype(np.float32), actual.astype(np.float32), rtol=rtol, atol=atol)
idx = np.where(mask)[0][:10]
for j in idx:
    print(f'  [{j}] golden={golden[j]:.6e} actual={actual[j]:.6e} diff={diff[j]:.6e}')
print('FAIL')
sys.exit(1)
"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
        FAIL_NAMES+=("fp16_case_$case_i")
    fi
    echo ""
done


echo "================================================"
echo "Part 4: FP16 Group Conv (19 cases: 6-24)"
echo "================================================"

FP16_GROUP_CASE_IDX=(6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38)

for case_i in "${FP16_GROUP_CASE_IDX[@]}"; do
    echo "========================================"
    echo "FP16 Group Conv Case $case_i"
    echo "========================================"

    CASE_DIR="$SCRIPT_DIR/testdata/fp16_group_case_$case_i"
    INPUT_DIR="$CASE_DIR/input"
    OUTPUT_DIR="$CASE_DIR/output"
    mkdir -p "$INPUT_DIR" "$OUTPUT_DIR"

    python3 "$GOLDEN_GROUP_SCRIPT"         --out-dir "$INPUT_DIR" --seed "$case_i" --case-idx "$case_i" --fp16         > "$CASE_DIR/golden.log"

    "$BINARY" "$case_i" "$INPUT_DIR" "$OUTPUT_DIR" --fp16 | tee "$CASE_DIR/run.log"

    if python3 -c "
import numpy as np
import sys
golden = np.fromfile('$INPUT_DIR/golden_out_fp16.bin', dtype=np.float16)
actual = np.fromfile('$OUTPUT_DIR/output.bin', dtype=np.float16)
if golden.shape != actual.shape:
    print(f'Shape mismatch: golden={golden.shape}, actual={actual.shape}')
    sys.exit(1)
diff = np.abs(golden.astype(np.float32) - actual.astype(np.float32))
max_diff = float(np.max(diff))
mean_diff = float(np.mean(diff))
mismatch = int(np.sum(golden != actual))
total = int(golden.size)
rtol = 5e-3; atol = 5e-3
close = np.allclose(golden, actual, rtol=rtol, atol=atol)
print(f'Mismatch: {mismatch}/{total} elements differ')
print(f'Max diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}')
if close:
    print(f'PASS: within tolerance (rtol={rtol}, atol={atol})')
    sys.exit(0)
mask = ~np.isclose(golden.astype(np.float32), actual.astype(np.float32), rtol=rtol, atol=atol)
idx = np.where(mask)[0][:10]
for j in idx:
    print(f'  [{j}] golden={golden[j]:.6e} actual={actual[j]:.6e} diff={diff[j]:.6e}')
print('FAIL')
sys.exit(1)
"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
        FAIL_NAMES+=("fp16_group_case_$case_i")
    fi
    echo ""
done

echo "========================================"
TOTAL=$(( ${#INT8_CASE_IDX[@]} + ${#GROUP_CASE_IDX[@]} + ${#FP16_CASE_IDX[@]} + ${#FP16_GROUP_CASE_IDX[@]} ))
echo "Results: $PASS passed, $FAIL failed out of $TOTAL cases"
echo "  INT8 cases run: ${#INT8_CASE_IDX[@]}"
echo "  Group conv cases run: ${#GROUP_CASE_IDX[@]}"
echo "  FP16 cases run: ${#FP16_CASE_IDX[@]}"
    echo "  FP16 Group conv cases run: ${#FP16_GROUP_CASE_IDX[@]}"
if [ $FAIL -gt 0 ]; then
    echo "  Failures: ${FAIL_NAMES[*]}"
fi
echo "========================================"

exit $FAIL
