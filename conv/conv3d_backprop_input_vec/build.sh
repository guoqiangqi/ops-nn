#!/bin/bash
# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
# build.sh - 算子工程编译入口脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build_out"

echo "Building Conv3dBackpropInputVec operator..."

# 创建构建目录
mkdir -p "${BUILD_DIR}"

# 进入构建目录
cd "${BUILD_DIR}"

# 运行 CMake 配置
cmake "${SCRIPT_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DASCEND_COMPUTE_UNIT=ascend910b \
    -DENABLE_SOURCE_PACKAGE=True \
    -DENABLE_BINARY_PACKAGE=True \
    -DVENDOR_NAME=customize \
    -DASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest \
    -DENABLE_TEST=True \
    -G "Unix Makefiles"

# 编译
make -j$(nproc)

echo "Build completed successfully."
echo "Output directory: ${BUILD_DIR}"
