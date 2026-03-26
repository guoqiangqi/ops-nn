#!/bin/bash
# ============================================================================
# GLU Kernel UT Build and Run Script (Ascend950 only)
# ============================================================================

set -e

# Check environment
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "Error: ASCEND_HOME_PATH is not set"
    echo "Please run: source \${ASCEND_HOME_PATH}/set_env.sh"
    exit 1
fi

echo "=== GLU Kernel UT Build and Test ==="
echo "ASCEND_HOME_PATH: $ASCEND_HOME_PATH"
echo "Target: Ascend950 only"
echo ""

# Clean previous build
echo "Step 1: Cleaning previous build..."
rm -rf build
mkdir -p build
echo ""

# Build
echo "Step 2: Building..."
cd build
cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_HOME_PATH=$ASCEND_HOME_PATH
make -j$(nproc)
cd ..
echo "Build completed!"
echo ""

# Run tests
echo "Step 3: Running tests..."
cd build
./test_glu_kernel
cd ..
echo ""

echo "=== All tests completed ==="
