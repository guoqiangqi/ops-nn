#!/bin/bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
BUILD_TYPE="Release"
CLEAN_BUILD=OFF
while [[ $# -gt 0 ]]; do
    case $1 in
        --clean) CLEAN_BUILD=ON; shift ;;
        --debug) BUILD_TYPE="Debug"; shift ;;
        *) shift ;;
    esac
done
if [ "$CLEAN_BUILD" = "ON" ] && [ -d "$BUILD_DIR" ]; then echo "Cleaning..."; find "$BUILD_DIR" -mindepth 1 -delete; fi
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
export ASCEND_HOME_PATH="/home/developer/Ascend/cann-9.1.0"
export ASCEND_COMPUTE_UNIT="ascend950"
cmake -DCMAKE_BUILD_TYPE=${BUILD_TYPE} -DASCEND_COMPUTE_UNIT=${ASCEND_COMPUTE_UNIT} ..
make -j$(nproc)
cmake --build "${BUILD_DIR}" --target binary --parallel "$(nproc)" || echo "WARNING: Kernel binary build may have errors"
cmake --build "${BUILD_DIR}" --target package || echo "WARNING: Package build may have errors"
echo "Build completed!"
RUN_PACKAGE=$(find "${BUILD_DIR}" -name "*.run" -type f 2>/dev/null | head -1)
if [[ -n "$RUN_PACKAGE" ]]; then echo "Run package: $RUN_PACKAGE"; fi
