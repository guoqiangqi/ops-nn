#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

set -e

# 脚本目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# 默认模式：Mock
MODE="mock"

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --help)
            echo "用法: $0 [选项]"
            echo ""
            echo "选项:"
            echo "  --mode <mock|real>  编译模式（默认: mock）"
            echo "                      mock: Mock 模式，仅 CPU Golden 测试"
            echo "                      real: Real 模式，真实 NPU 测试"
            echo "  --help              显示帮助信息"
            exit 0
            ;;
        *)
            echo "未知参数: $1"
            echo "使用 --help 查看帮助信息"
            exit 1
            ;;
    esac
done

# 验证模式
if [[ "$MODE" != "mock" && "$MODE" != "real" ]]; then
    echo "错误: 无效的模式 '$MODE'，必须是 'mock' 或 'real'"
    exit 1
fi

echo "========================================"
echo "GLU 算子 ST 测试 - $MODE 模式"
echo "========================================"

# 清理并创建构建目录
echo ""
echo "清理构建目录..."
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

# 配置 CMake
echo ""
echo "配置 CMake..."
cd "$BUILD_DIR"

if [[ "$MODE" == "mock" ]]; then
    cmake .. -DUSE_MOCK=ON
else
    # Real 模式：检查 ASCEND_TOOLKIT_HOME
    if [[ -z "$ASCEND_TOOLKIT_HOME" ]]; then
        echo "错误: ASCEND_TOOLKIT_HOME 环境变量未设置"
        echo "请设置 ASCEND_TOOLKIT_HOME 指向 CANN 工具包安装路径"
        exit 1
    fi
    echo "ASCEND_TOOLKIT_HOME: $ASCEND_TOOLKIT_HOME"
    cmake .. -DUSE_MOCK=OFF
fi

# 编译
echo ""
echo "编译..."
make -j$(nproc)

if [[ $? -ne 0 ]]; then
    echo ""
    echo "========================================"
    echo "编译失败"
    echo "========================================"
    exit 1
fi

echo ""
echo "========================================"
echo "编译成功"
echo "========================================"

# 执行测试
echo ""
echo "========================================"
echo "执行测试"
echo "========================================"

cd "$SCRIPT_DIR"
"$BUILD_DIR/bin/test_aclnn_glu" "testcases/glu_test_cases.csv"

TEST_RESULT=$?

echo ""
if [[ $TEST_RESULT -eq 0 ]]; then
    echo "========================================"
    echo "测试通过"
    echo "========================================"
else
    echo "========================================"
    echo "测试失败"
    echo "========================================"
fi

exit $TEST_RESULT
