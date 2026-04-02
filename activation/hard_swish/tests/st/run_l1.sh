#!/bin/bash
# hard_swish L1 test build and execution script
# Runs 421 L1 test cases (from CSV, skipping >100M element cases)

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
USE_MOCK=""  # Default: Real mode (NPU)
EXTRA_ARGS=""

# ============================================================================
# Help
# ============================================================================
show_help() {
    echo "Usage: $0 [OPTIONS] [-- START_IDX END_IDX]"
    echo ""
    echo "Options:"
    echo "  --mock          Use Mock mode (CPU golden verification, no NPU required)"
    echo "  --real          Use Real mode (NPU execution, default)"
    echo "  --help          Show help"
    echo ""
    echo "Optional positional args (after --):"
    echo "  START_IDX       Start case index (0-based, default 0)"
    echo "  END_IDX         End case index (exclusive, default all)"
    echo ""
    echo "Examples:"
    echo "  $0                      # Run all L1 cases on NPU"
    echo "  $0 --mock               # Run all L1 cases in Mock mode"
    echo "  $0 -- 0 50              # Run first 50 cases on NPU"
    echo "  $0 --mock -- 100 200    # Run cases [100,200) in Mock mode"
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
        --)
            shift
            EXTRA_ARGS="$@"
            break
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
echo "hard_swish L1 Test (421 cases from CSV)"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden verification)"
else
    echo "Mode: Real (NPU execution, default)"
fi
echo "Working directory: ${SCRIPT_DIR}"
if [ -n "$EXTRA_ARGS" ]; then
    echo "Case range: $EXTRA_ARGS"
fi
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
echo "Compiling L1 test program..."
make test_l1_cases -j$(nproc)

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
echo "Running L1 tests"
echo "========================================"

./test_l1_cases $EXTRA_ARGS

TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "L1 Test result: PASS"
else
    echo "L1 Test result: FAIL"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
