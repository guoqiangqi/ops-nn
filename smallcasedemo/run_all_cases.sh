#!/bin/bash
# Run all 10 test cases for conv2d_small and check precision.
# Usage: ./run_all_cases.sh [build_dir]

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${1:-$SCRIPT_DIR/build}"
GOLDEN_SCRIPT="$SCRIPT_DIR/../generate_golden.py"
BINARY="$BUILD_DIR/conv2d_small"

if [ ! -f "$BINARY" ]; then
    echo "Binary not found at $BINARY. Building..."
    mkdir -p "$BUILD_DIR"
    cd "$BUILD_DIR"
    source /home/hanrui/workspaces/cann-9.0.0/set_env.sh
    cmake .. -DASC_DIR=/home/hanrui/workspaces/cann-9.0.0/lib64/cmake && make -j$(nproc)
    cd "$SCRIPT_DIR"
fi

# 10 test cases: batch cin hin win cout kh kw strideH strideW dilH dilW padT padB padL padR
CASES_PARAMS=(
    "1 128 88 160 128 1 1 2 2 1 1 0 0 0 0"
    "1 256 44 80 256 3 3 2 2 1 1 1 1 1 1"
    "1 256 22 40 512 3 3 1 1 1 1 1 1 1 1"
    "1 256 22 40 512 1 1 1 1 1 1 0 0 0 0"
    "1 512 22 40 256 1 1 1 1 1 1 0 0 0 0"
    "1 256 44 80 256 1 1 2 2 1 1 0 0 0 0"
    "4 256 32 48 256 3 3 2 2 1 1 1 1 1 1"
    "4 256 32 48 256 1 1 2 2 1 1 0 0 0 0"
    "4 256 16 24 256 3 3 1 1 1 1 1 1 1 1"
    "4 512 16 24 256 1 1 1 1 1 1 0 0 0 0"
)

PASS=0
FAIL=0

for i in "${!CASES_PARAMS[@]}"; do
    echo "========================================"
    echo "Case $i: ${CASES_PARAMS[$i]}"
    echo "========================================"

    read -r batch cin hin win cout kh kw sH sW dH dW pT pB pL pR <<< "${CASES_PARAMS[$i]}"

    CASE_DIR="$SCRIPT_DIR/testdata/case_$i"
    INPUT_DIR="$CASE_DIR/input"
    OUTPUT_DIR="$CASE_DIR/output"
    mkdir -p "$INPUT_DIR" "$OUTPUT_DIR"

    # Generate golden data
    python3 "$GOLDEN_SCRIPT" \
        --out-dir "$INPUT_DIR" \
        --seed "$i" \
        --n "$batch" --cin "$cin" --cout "$cout" \
        --h "$hin" --w "$win" --kh "$kh" --kw "$kw" \
        --stride-h "$sH" --stride-w "$sW" \
        --pad-top "$pT" --pad-bottom "$pB" \
        --pad-left "$pL" --pad-right "$pR" \
        --dilation-h "$dH" --dilation-w "$dW"

    # Run kernel: ./conv2d_small <case_idx> <input_dir> <output_dir>
    "$BINARY" "$i" "$INPUT_DIR" "$OUTPUT_DIR"

    # Compare output with golden
    if python3 -c "
import numpy as np
import sys

golden = np.fromfile('$INPUT_DIR/golden_out_fp16.bin', dtype=np.float16)
actual = np.fromfile('$OUTPUT_DIR/output.bin', dtype=np.float16)

if golden.shape != actual.shape:
    print(f'Shape mismatch: golden={golden.shape}, actual={actual.shape}')
    sys.exit(1)

diff = np.abs(golden.astype(np.float32) - actual.astype(np.float32))
max_diff = np.max(diff)
mean_diff = np.mean(diff)
mismatch = np.sum(golden != actual)
total = golden.size

if mismatch == 0:
    print(f'PASS: exact match ({total} elements)')
    sys.exit(0)
else:
    rtol = 1e-3
    atol = 1e-3
    close = np.allclose(golden, actual, rtol=rtol, atol=atol)
    print(f'Mismatch: {mismatch}/{total} elements differ')
    print(f'Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}')
    if close:
        print(f'PASS: within tolerance (rtol={rtol}, atol={atol})')
        sys.exit(0)
    else:
        idx = np.where(golden != actual)[0][:10]
        for j in idx:
            print(f'  [{j}] golden={golden[j]:.4f} actual={actual[j]:.4f} diff={diff[j]:.6f}')
        print('FAIL')
        sys.exit(1)
"; then
        PASS=$((PASS + 1))
    else
        FAIL=$((FAIL + 1))
    fi
    echo ""
done

echo "========================================"
echo "Results: $PASS passed, $FAIL failed out of ${#CASES_PARAMS[@]} cases"
echo "========================================"

exit $FAIL
