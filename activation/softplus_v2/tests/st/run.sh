#!/bin/bash
# SoftplusV2 operator ST test execution script

set -e

# ============================================================================
# Configuration
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
BUILD_DIR=""

# ============================================================================
# Help
# ============================================================================
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock          Use Mock mode (CPU golden verification, no NPU needed)"
    echo "  --real          Use Real mode (NPU execution, default)"
    echo "  --help          Show help"
    echo ""
    echo "Examples:"
    echo "  $0              # Real mode (default, requires NPU)"
    echo "  $0 --mock       # Mock mode (no NPU needed)"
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

# Set build directory based on mode to avoid cache conflicts
if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

# ============================================================================
# Display configuration
# ============================================================================
echo "========================================"
echo "SoftplusV2 operator ST test"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "Mode: Mock (CPU golden verification)"
else
    echo "Mode: Real (NPU execution)"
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

echo "Dependencies check passed"
echo ""

# ============================================================================
# Set environment variables (Real mode)
# ============================================================================
if [ -z "$USE_MOCK" ]; then
    echo "Setting environment variables..."

    # Add custom operator library path
    VENDOR_LIB_DIR="${ASCEND_HOME_PATH}/opp/vendors/softplus_v2_custom/op_api/lib"
    if [ -d "${VENDOR_LIB_DIR}" ]; then
        export LD_LIBRARY_PATH=${VENDOR_LIB_DIR}:${LD_LIBRARY_PATH}
        echo "Added to LD_LIBRARY_PATH: ${VENDOR_LIB_DIR}"
    fi

    echo "Environment variables set"
    echo ""
fi

# ============================================================================
# Create build directory
# ============================================================================
echo "Creating build directory..."
mkdir -p "${BUILD_DIR}"

# ============================================================================
# CMake configure
# ============================================================================
echo ""
echo "CMake configure..."
cd "${BUILD_DIR}"

if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi

if [ $? -ne 0 ]; then
    echo "Error: CMake configuration failed"
    exit 1
fi

# ============================================================================
# Build
# ============================================================================
echo ""
echo "Building test program..."
make -j$(nproc)

if [ $? -ne 0 ]; then
    echo "Error: Build failed"
    exit 1
fi

echo "Build succeeded"
echo ""

# ============================================================================
# Execute test
# ============================================================================
echo "========================================"
echo "Executing tests"
echo "========================================"

./test_aclnn_softplus_v2

TEST_RESULT=$?

# ============================================================================
# Output result
# ============================================================================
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
