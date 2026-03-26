#!/bin/bash
# Build and run GLU Kernel UT

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo "=== GLU Kernel UT - Build and Run ==="

# Check CANN environment
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo -e "${RED}✗ ASCEND_HOME_PATH is not set${NC}"
    echo "Please run: source \$ASCEND_HOME_PATH/set_env.sh"
    exit 1
fi

echo -e "${GREEN}✓ CANN environment detected${NC}"
echo "  ASCEND_HOME_PATH: $ASCEND_HOME_PATH"

# Step 1: Generate test data
echo ""
echo "Step 1: Generating test data..."
python3 scripts/gen_data.py
if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Data generation failed${NC}"
    exit 1
fi

# Step 2: Build
echo ""
echo "Step 2: Building kernel..."
mkdir -p build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Build failed${NC}"
    exit 1
fi
cd ..

echo -e "${GREEN}✓ Build successful${NC}"

# Step 3: Run kernel
echo ""
echo "Step 3: Running kernel on NPU..."
./build/glu_kernel_ut
if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Kernel execution failed${NC}"
    exit 1
fi

echo -e "${GREEN}✓ Kernel execution completed${NC}"

# Step 4: Verify results
echo ""
echo "Step 4: Verifying results..."
python3 scripts/verify_result.py output/output.bin output/golden.bin
if [ $? -ne 0 ]; then
    echo -e "${RED}✗ Verification failed${NC}"
    exit 1
fi

echo ""
echo -e "${GREEN}=== ALL TESTS PASSED ===${NC}"
