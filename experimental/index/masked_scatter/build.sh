#!/bin/bash
# ============================================================================
# MaskedScatter AscendC Operator Build + Acceptance Flow
# CANN 8.5.0 standalone build for Ascend 910B
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"
INSTALL_PREFIX="${INSTALL_PREFIX:-/home/ma-user/Ascend/custom-op}"

# ============================================================================
# 1. Setup CANN environment
# ============================================================================
echo "[1/6] Setting up CANN environment..."

if [ -z "$ASCEND_CANN_HOME" ]; then
    if [ -d "/home/ma-user/Ascend/cann-8.5.0" ]; then
        export ASCEND_CANN_HOME="/home/ma-user/Ascend/cann-8.5.0"
    else
        echo "[ERROR] ASCEND_CANN_HOME not set and default path not found."
        echo "  Please set: export ASCEND_CANN_HOME=/path/to/cann"
        exit 1
    fi
fi

source "${ASCEND_CANN_HOME}/set_env.sh" 2>/dev/null || true
export ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_HOME}"

echo "  CANN_HOME=${ASCEND_CANN_HOME}"

# ============================================================================
# 2. Build directory
# ============================================================================
echo "[2/6] Creating build directory..."
BUILD_DIR="${PROJECT_ROOT}/build"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# ============================================================================
# 3. CMake configure
# ============================================================================
echo "[3/6] Running CMake configure..."
cmake "${PROJECT_ROOT}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_VERBOSE_MAKEFILE=ON \
    -DASCEND_COMPUTE_UNIT=Ascend910B \
    -DASCEND_OP_NAME=MaskedScatter

# ============================================================================
# 4. Build (op_host + op_kernel + op_api)
# ============================================================================
echo "[4/6] Building (op_host + op_kernel + op_api)..."
cmake --build . --parallel "$(nproc)"

echo ""
echo "[BUILD ARTIFACTS]"
find "${BUILD_DIR}" -name "*.so" -o -name "libmask_scatter_host.a" 2>/dev/null | while read f; do
    echo "  - $f"
done

# ============================================================================
# 5. Install (op_host + op_kernel + op_api)
# ============================================================================
echo ""
echo "[5/6] Installing to ${INSTALL_PREFIX}..."
cmake --install . --prefix "${INSTALL_PREFIX}"

echo ""
echo "[INSTALL ARTIFACTS]"
find "${INSTALL_PREFIX}" -name "*.so" -o -name "*.a" -o -name "*.json" -o -name "*.ini" 2>/dev/null | while read f; do
    echo "  - $f"
done

# ============================================================================
# 6. Acceptance verification
# ============================================================================
echo ""
echo "[6/6] Acceptance verification..."

OP_API_LIB="${BUILD_DIR}/op_api/libmasked_scatter_api.so"
if [ -f "${OP_API_LIB}" ]; then
    echo "  [PASS] op_api: ${OP_API_LIB}"
    echo "  [PASS] op_api: $(ls -lh "${OP_API_LIB}" | awk '{print $5}')"
else
    echo "  [FAIL] op_api library not found!"
    exit 1
fi

OP_HOST_LIB="${BUILD_DIR}/op_host/libmask_scatter_host.a"
if [ -f "${OP_HOST_LIB}" ]; then
    echo "  [PASS] op_host: ${OP_HOST_LIB}"
else
    echo "  [FAIL] op_host library not found!"
    exit 1
fi

OP_KERNEL_LIB="${BUILD_DIR}/op_kernel/libkernel_ascend910b.so"
if [ -f "${OP_KERNEL_LIB}" ]; then
    echo "  [PASS] op_kernel: ${OP_KERNEL_LIB}"
else
    echo "  [FAIL] op_kernel library not found!"
    exit 1
fi

echo ""
echo "=========================================="
echo "✅ Build + Install complete!"
echo "=========================================="
echo ""
echo "To run functional example:"
echo "  cd ${PROJECT_ROOT}/examples && g++ -std=c++17 -o masked_scatter_example masked_scatter_example.cpp && ./masked_scatter_example"
echo ""
echo "To run UT tests:"
echo "  cd ${PROJECT_ROOT}/tests && ./run_tests.sh"
echo ""
echo "Installed at: ${INSTALL_PREFIX}"
echo "  lib/host/   → libmask_scatter_host.a"
echo "  lib/op_api/  → libmasked_scatter_api.so"
echo "  include/     → aclnn_masked_scatter.h"
