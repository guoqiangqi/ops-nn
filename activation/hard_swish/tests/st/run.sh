#!/bin/bash
# hard_swish ST test build and execution script

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
USE_MOCK=""  # Default: Real mode (NPU)

# ============================================================================
# Help
# ============================================================================
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock          Use Mock mode (CPU golden verification, no NPU required)"
    echo "  --real          Use Real mode (NPU execution, default)"
    echo "  --help          Show help"
    echo ""
    echo "Examples:"
    echo "  # Real mode (default, requires NPU)"
    echo "  $0"
    echo ""
    echo "  # Mock mode (no NPU environment)"
    echo "  $0 --mock"
}

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --mock)
            USE_MOCK="-DUSE_MOCK=ON"
            shift
            ;;
        --real)
            USE_MOCK=""
            shift
            ;;
        --help|-h)
            show_help
            exit 0
            ;;
        *)
            echo "Unknown argument: $1"
            show_help
            exit 1
            ;;
    esac
done

# ============================================================================
# Display configuration
# ============================================================================
echo "========================================"
echo "hard_swish ST Test"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden verification)"
else
    echo "Mode: Real (NPU execution, default)"
fi
echo "Working directory: ${SCRIPT_DIR}"
echo "========================================"
echo ""

# ============================================================================
# Check dependencies
# ============================================================================
echo "Checking dependencies..."

if ! command -v cmake &> /dev/null; then
    echo "Error: cmake not found"
    exit 1
fi

if ! command -v g++ &> /dev/null; then
    echo "Error: g++ not found"
    exit 1
fi

if [ -z "$USE_MOCK" ]; then
    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "Warning: ASCEND_HOME_PATH not set"
        echo "Suggestion: source set_env.sh (in CANN install directory)"
    fi
fi

echo "Dependencies OK"
echo ""

# ============================================================================
# Set environment variables
# ============================================================================
echo "Setting environment variables..."

if [ -n "$ASCEND_HOME_PATH" ] && [ -d "${ASCEND_HOME_PATH}/opp/vendors/hard_swish_custom/op_api/lib" ]; then
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/hard_swish_custom/op_api/lib:${LD_LIBRARY_PATH}
    echo "LD_LIBRARY_PATH updated with custom op lib"
fi

echo "Environment setup done"
echo ""

# ============================================================================
# Build
# ============================================================================
echo "Creating build directory..."
mkdir -p "${BUILD_DIR}"

echo ""
echo "CMake configure..."
cd "${BUILD_DIR}"

if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi

if [ $? -ne 0 ]; then
    echo "Error: CMake configure failed"
    exit 1
fi

echo ""
echo "Compiling test program..."
make -j$(nproc)

if [ $? -ne 0 ]; then
    echo "Error: Compilation failed"
    exit 1
fi

echo "Compilation succeeded"
echo ""

# ============================================================================
# Execute test
# ============================================================================
echo "========================================"
echo "Running tests"
echo "========================================"

./test_aclnn_hard_swish

TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "Test result: PASS"
else
    echo "Test result: FAIL"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
