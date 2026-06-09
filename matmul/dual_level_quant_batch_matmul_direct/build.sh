#!/bin/bash
# Build script for dual_level_quant_batch_matmul_direct
# Usage: bash build.sh [ascend350|ascend950]

set -e

SOC_VERSION=${1:-ascend350}
BUILD_DIR=build_${SOC_VERSION}

echo "=== Building dual_level_quant_batch_matmul_direct for ${SOC_VERSION} ==="

# Source CANN environment if not already sourced
if [ -z "$ASCEND_HOME" ]; then
    ENV_SCRIPT="/home/m30064046/20260422/cann/set_env.sh"
    if [ -f "$ENV_SCRIPT" ]; then
        echo "Sourcing CANN environment from $ENV_SCRIPT"
        source "$ENV_SCRIPT"
    else
        echo "WARNING: ASCEND_HOME not set and $ENV_SCRIPT not found"
        echo "Please source your CANN set_env.sh first"
    fi
fi

# Create build directory
mkdir -p ${BUILD_DIR}
cd ${BUILD_DIR}

# Configure
cmake .. \
    -DSOC_VERSION=${SOC_VERSION} \
    -DCMAKE_BUILD_TYPE=Release

# Build
make -j$(nproc)

echo ""
echo "=== Build complete ==="
echo "Executable: ${BUILD_DIR}/dlqbmm_direct"
echo ""
echo "To run:"
echo "  ./${BUILD_DIR}/dlqbmm_direct"
