#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# GE IR 通路验证执行脚本
# 用法: bash run.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "========================================"
echo "GE IR 通路验证 - GruBlockCell"
echo "========================================"
echo ""

# 检查依赖
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到 cmake"
    exit 1
fi
if ! command -v g++ &> /dev/null; then
    echo "错误: 未找到 g++"
    exit 1
fi

# 设置环境变量
if [ -z "$ASCEND_HOME_PATH" ]; then
    echo "警告: 未设置 ASCEND_HOME_PATH，使用默认路径"
    export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
fi
export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${ASCEND_HOME_PATH}/compiler/lib64:${ASCEND_HOME_PATH}/compiler/lib64/stub:${LD_LIBRARY_PATH:-}

echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"
echo ""

# CMake 配置 + 编译
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "CMake 配置..."
cmake -DCMAKE_CXX_COMPILER=g++ -DCMAKE_SKIP_RPATH=TRUE "${SCRIPT_DIR}"

echo ""
echo "编译..."
make -j$(nproc)

echo "编译成功"
echo ""

# 执行
echo "========================================"
echo "执行 GE IR 通路测试"
echo "========================================"
echo ""

./test_geir_gru_block_cell 0
RESULT=$?

echo ""
echo "========================================"
if [ $RESULT -eq 0 ]; then
    echo "GE IR 通路: PASS"
else
    echo "GE IR 通路: FAIL"
fi
echo "========================================"

exit $RESULT
