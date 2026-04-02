#!/bin/bash
# ============================================================================
# SoftplusV2 UT Runner
# Compiles and runs unit tests for op_host Tiling logic
# ============================================================================

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR="${SCRIPT_DIR}/build"
REPORT_FILE="${SCRIPT_DIR}/test-report.md"

echo "[INFO] SoftplusV2 UT Runner"
echo "[INFO] Script dir: ${SCRIPT_DIR}"

# Clean and create build directory
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

# Compile test
echo "[INFO] Compiling test_softplus_v2_tiling.cpp..."
g++ -std=c++17 -O2 -Wall -Wextra \
    -o "${BUILD_DIR}/test_softplus_v2_tiling" \
    "${SCRIPT_DIR}/test_softplus_v2_tiling.cpp" \
    -lm

echo "[INFO] Compilation successful."

# Run test and capture output
echo "[INFO] Running tests..."
echo ""

TEST_OUTPUT=$("${BUILD_DIR}/test_softplus_v2_tiling" 2>&1) || true
echo "$TEST_OUTPUT"
echo ""

# Extract results
PASSED=$(echo "$TEST_OUTPUT" | grep -oP '\d+(?=/\d+ passed)' || echo "0")
TOTAL=$(echo "$TEST_OUTPUT" | grep -oP '\d+/\K\d+(?= passed)' || echo "0")
FAILED=$(echo "$TEST_OUTPUT" | grep -oP '\d+(?= failed)' || echo "0")

# Determine status
if [ "$FAILED" = "0" ] && [ "$PASSED" = "$TOTAL" ] && [ "$TOTAL" != "0" ]; then
    STATUS="PASS"
    EXIT_CODE=0
else
    STATUS="FAIL"
    EXIT_CODE=1
fi

# Generate report
cat > "${REPORT_FILE}" << EOF
# SoftplusV2 UT Test Report

**Date**: $(date '+%Y-%m-%d %H:%M:%S')
**Status**: ${STATUS}

## Summary

| Metric | Value |
|--------|-------|
| Total Tests | ${TOTAL} |
| Passed | ${PASSED} |
| Failed | ${FAILED} |
| Pass Rate | $([ "$TOTAL" != "0" ] && echo "$((PASSED * 100 / TOTAL))%" || echo "N/A") |

## Test Scope (Iteration 1-3 Full Coverage)

| Suite | Description | Priority | Iteration |
|-------|-------------|----------|-----------|
| FP32 TileLength Computation | Verify tileLength aligned to 64, fits UB | P0 | 1 |
| FP16/BF16 TileLength Computation | Verify FP16 path produces larger tile | P0 | 1 |
| Beta=0 Rejection | beta=0 must return error | P0 | 1 |
| Empty Tensor Handling | totalLength=0 and scalar inputs | P0 | 1 |
| Multi-core Split | blockFactor and usedCoreNum correctness | P0 | 1 |
| TilingData Fields | beta, threshold, invBeta values | P0 | 1 |
| FP16/BF16 Path Selection | Correct tileLength for non-FP32 dtypes | P0 | 1 |
| Edge Cases | coreNum=0, ubSize=0, single core, large tensor | P0 | 1 |
| InferShape Logic | Output shape equals input shape | P0 | 1 |
| Empty Tensor All Dtypes | Empty tensor fp16/bf16, custom beta | P0 | 3 |
| Extreme Beta Values | Very small/large positive/negative beta | P0 | 3 |
| Threshold Edge Values | Zero, negative, very large threshold | P0 | 3 |
| All-dtype Complete Params | FP32/FP16/BF16 UB bound verification | P0 | 3 |
| Single vs Multi Tile | Single/multi tile boundary per core | P0 | 3 |

## Test Output

\`\`\`
${TEST_OUTPUT}
\`\`\`

## Files

- Test source: \`tests/ut/test_softplus_v2_tiling.cpp\`
- Test report: \`tests/ut/test-report.md\`
- Build output: \`tests/ut/build/\`
EOF

echo "[INFO] Test report generated: ${REPORT_FILE}"
echo "[INFO] UT Result: ${STATUS} (${PASSED}/${TOTAL} passed, ${FAILED} failed)"

exit ${EXIT_CODE}
