#!/bin/bash
# ScatterElementsWithSorted ST test execution script

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
USE_MOCK=""

show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock    Use Mock mode (CPU golden, no NPU required)"
    echo "  --real    Use Real mode (NPU execution, default)"
    echo "  --help    Show help"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --help|-h) show_help; exit 0 ;;
        *) echo "Unknown option: $1"; show_help; exit 1 ;;
    esac
done

echo "========================================"
echo "ScatterElementsWithSorted ST Test"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden)"
else
    echo "Mode: Real (NPU)"
fi
echo ""

# Check dependencies
if ! command -v cmake &> /dev/null; then
    echo "Error: cmake not found"
    exit 1
fi

if [ -z "$USE_MOCK" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "Warning: ASCEND_HOME_PATH not set"
fi

mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi

make -j$(nproc)
echo "Build succeeded"
echo ""

echo "========================================"
echo "Running tests..."
echo "========================================"
./test_aclnn_scatter_elements_with_sorted

TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "Result: PASS"
else
    echo "Result: FAIL"
fi
echo "========================================"

exit $TEST_RESULT
