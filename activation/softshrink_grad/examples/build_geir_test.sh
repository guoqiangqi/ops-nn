#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Build script for GEIR dynamic shape test

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
CANN_PATH=${CANN_PATH:-/home/d00853959/Ascend/cann-9.1.0}
OPS_NN_ROOT=$(cd "${SCRIPT_DIR}/../../../" && pwd)

echo "=== Build GEIR Test for SoftShrinkGrad ==="
echo "CANN_PATH: ${CANN_PATH}"
echo "OPS_NN_ROOT: ${OPS_NN_ROOT}"

# Check if custom ops package is installed
CUSTOM_OPP_PATH="${CANN_PATH}/opp/vendors/customize/op_impl"
if [ ! -d "${CUSTOM_OPP_PATH}" ]; then
    echo "WARNING: Custom ops path not found: ${CUSTOM_OPP_PATH}"
    echo "You may need to install custom ops package first"
fi

# Compiler settings
CXX=g++
CXXFLAGS="-std=c++17 -O2 -Wall -fPIC"

# Include paths
INCLUDES="-I${CANN_PATH}/include \
          -I${CANN_PATH}/include/graph \
          -I${CANN_PATH}/include/ge \
          -I${OPS_NN_ROOT}/activation/softshrink_grad \
          -I${OPS_NN_ROOT}/tests/ut/common"

# Library paths
LIB_PATHS="-L${CANN_PATH}/lib64 \
           -L${CANN_PATH}/lib64/stub"

# Libraries
LIBS="-lge_runner -lge_compiler -lgraph -lgraph_base -lregister -lascendcl -lruntime"

# Source file
SRC="${SCRIPT_DIR}/test_geir_softshrink_grad_dynamic.cpp"
OUT="${SCRIPT_DIR}/test_geir_softshrink_grad_dynamic"

echo "Compiling ${SRC}..."
${CXX} ${CXXFLAGS} ${INCLUDES} ${LIB_PATHS} ${SRC} ${LIBS} -o ${OUT}

if [ $? -eq 0 ]; then
    echo "Build SUCCESS: ${OUT}"
    echo ""
    echo "To run the test:"
    echo "  export LD_LIBRARY_PATH=${CANN_PATH}/lib64:\${LD_LIBRARY_PATH}"
    echo "  ${OUT}"
else
    echo "Build FAILED"
    exit 1
fi
