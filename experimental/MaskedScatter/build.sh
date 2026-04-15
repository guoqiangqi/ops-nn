#!/bin/bash
# ============================================================================
# MaskedScatter AscendC Operator Build Script
# CANN 8.5.0 standalone build for Ascend 910B
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"

# ============================================================================
# 1. Setup CANN environment
# ============================================================================
echo "[build] Setting up CANN environment..."

if [ -z "$ASCEND_CANN_HOME" ]; then
    if [ -d "/home/ma-user/Ascend/cann-8.5.0" ]; then
        export ASCEND_CANN_HOME="/home/ma-user/Ascend/cann-8.5.0"
    else
        echo "[ERROR] ASCEND_CANN_HOME not set and default path not found."
        echo "  Please set: export ASCEND_CANN_HOME=/path/to/cann"
        exit 1
    fi
fi

source "${ASCEND_CANN_HOME}/set_env.sh"
export ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_HOME}"

echo "[build] CANN_HOME=${ASCEND_CANN_HOME}"
echo "[build] CANN version: $(cat ${ASCEND_CANN_HOME}/version.info 2>/dev/null || echo 'unknown')"

# ============================================================================
# 2. Build directory
# ============================================================================
BUILD_DIR="${PROJECT_ROOT}/build"
echo "[build] Creating build directory: ${BUILD_DIR}"
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

# ============================================================================
# 3. CMake configure
# ============================================================================
echo "[build] Running CMake configure..."
cmake "${PROJECT_ROOT}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_VERBOSE_MAKEFILE=ON \
    -DASCEND_COMPUTE_UNIT=Ascend910B \
    -DASCEND_OP_NAME=MaskedScatter

echo "[build] CMake configure done."

# ============================================================================
# 4. Build
# ============================================================================
echo "[build] Building..."
cmake --build . --parallel "$(nproc)"

echo "[build] Build complete."
echo "[build] Artifacts:"
find "${BUILD_DIR}" -name "*.so" -o -name "libmask_scatter_host.a" 2>/dev/null | while read f; do
    echo "  - $f"
done
echo ""
echo "[build] To install:  cd ${BUILD_DIR} && cmake --install . --prefix /path/to/install"
echo "[build] To test:     cd ${BUILD_DIR} && ctest --output-on-failure"
