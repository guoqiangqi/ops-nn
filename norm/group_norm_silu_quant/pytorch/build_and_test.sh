#!/bin/bash
set -e

source /usr1/z00813531/env/9.0.0/cann/set_env.sh
conda activate zad

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

cmake ..
make -j$(nproc)

echo ""
echo "=== Build success! ==="
echo "Running test..."
echo ""

cd "${SCRIPT_DIR}"
python3 test_group_norm_silu_quant.py
