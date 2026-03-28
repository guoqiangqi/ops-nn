#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
BUILD_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --help|-h) echo "Usage: $0 [--mock|--real]"; exit 0 ;;
        *) shift ;;
    esac
done

if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "softshrink ST Test"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden)"
else
    echo "Mode: Real (NPU, default)"
fi
echo "Working dir: ${SCRIPT_DIR}"
echo "========================================"

echo ""
echo "Checking dependencies..."
if [ -z "$USE_MOCK" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "WARNING: ASCEND_HOME_PATH not set"
fi

echo ""
echo "Setting environment..."
if [ -n "$ASCEND_HOME_PATH" ]; then
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}
fi
if [ -d "${ASCEND_HOME_PATH}/opp/vendors/softshrink/op_api/lib" ]; then
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/softshrink/op_api/lib:${LD_LIBRARY_PATH}
fi

echo ""
echo "Building..."
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
if [ -n "$USE_MOCK" ]; then cmake .. -DUSE_MOCK=ON; else cmake ..; fi
make -j$(nproc)

echo ""
echo "========================================"
echo "Running tests..."
echo "========================================"
./test_aclnn_softshrink
TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then echo "Result: PASS"; else echo "Result: FAIL"; fi
echo "========================================"
exit $TEST_RESULT
