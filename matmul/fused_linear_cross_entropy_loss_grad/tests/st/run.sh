#!/bin/bash
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# fused_linear_cross_entropy_loss_grad 算子 ST 测试执行脚本
#
# 用法:
#   bash run.sh --mock     # Mock 模式 (CPU golden 验证, 无需 NPU)
#   bash run.sh            # Real 模式 (NPU 执行, 默认)
#   bash run.sh --torch    # PyTorch 测试 (仅 Real, 由独立任务开发)
#   bash run.sh --help     # 帮助

set -e

# ============================================================================
# 配置
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
BUILD_DIR=""
USE_TORCH=""

# ============================================================================
# 帮助信息
# ============================================================================
show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock          使用 Mock 模式（CPU golden 验证，无需 NPU，仅 C++ 测试）"
    echo "  --real          使用 Real 模式（NPU 执行，默认）"
    echo "  --torch         使用 PyTorch 接入测试（仅支持 Real 模式，由独立任务开发）"
    echo "  --help          显示帮助信息"
    echo ""
    echo "Examples:"
    echo "  $0 --mock       # C++ Mock 模式（无 NPU 环境）"
    echo "  $0              # C++ Real 模式（需要 NPU）"
    echo "  $0 --torch      # PyTorch 测试（需要 NPU）"
}

# ============================================================================
# 解析参数
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --mock)  USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real)  USE_MOCK=""; shift ;;
        --torch) USE_TORCH="1"; shift ;;
        --help|-h) show_help; exit 0 ;;
        *) echo "未知参数: $1"; show_help; exit 1 ;;
    esac
done

# ============================================================================
# PyTorch 测试路径
# ============================================================================
if [ -n "$USE_TORCH" ]; then
    if [ -n "$USE_MOCK" ]; then
        echo "错误: PyTorch 测试不支持 Mock 模式"
        exit 1
    fi
    TORCH_DIR="${SCRIPT_DIR}/torch"
    if [ ! -d "$TORCH_DIR" ]; then
        echo "错误: PyTorch 测试目录不存在: $TORCH_DIR"
        echo "说明: PyTorch 测试由独立任务开发"
        exit 1
    fi
    echo "========================================"
    echo "fused_linear_cross_entropy_loss_grad ST 测试 (PyTorch)"
    echo "========================================"
    echo "模式: Real (NPU 执行)"
    echo "工作目录: ${TORCH_DIR}"
    echo "========================================"
    TORCH_BUILD_DIR="${TORCH_DIR}/build"
    mkdir -p "$TORCH_BUILD_DIR"
    cd "$TORCH_BUILD_DIR"
    TORCH_CMAKE_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)" 2>/dev/null)
    if [ -n "$TORCH_CMAKE_PATH" ]; then
        cmake .. -DCMAKE_PREFIX_PATH="$TORCH_CMAKE_PATH"
    else
        cmake ..
    fi
    make -j$(nproc)
    cd "$TORCH_DIR"
    python3 test.py --lib "${TORCH_BUILD_DIR}/libtorch_adapter.so"
    exit $?
fi

# ============================================================================
# C++ 原生测试路径
# ============================================================================
if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "fused_linear_cross_entropy_loss_grad ST 测试 (C++)"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "模式: Mock (CPU golden 验证)"
else
    echo "模式: Real (NPU 执行，默认)"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

# ============================================================================
# 检查依赖
# ============================================================================
echo "检查依赖..."
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到 cmake"; exit 1
fi
if ! command -v g++ &> /dev/null; then
    echo "错误: 未找到 g++"; exit 1
fi
if [ -z "$USE_MOCK" ]; then
    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "警告: 未设置 ASCEND_HOME_PATH 环境变量"
        echo "建议设置: source set_env.sh (in CANN install directory)"
    fi
fi
echo "依赖检查完成"
echo ""

# ============================================================================
# 编译并安装算子（可选）
# ============================================================================
COMPILE_OPERATOR=${COMPILE_OPERATOR:-"false"}
if [ "$COMPILE_OPERATOR" == "true" ]; then
    echo "========================================"
    echo "编译并安装算子"
    echo "========================================"
    OPERATOR_DIR="${SCRIPT_DIR}/../.."
    cd "${OPERATOR_DIR}"
    if [ -d "build" ]; then rm -rf build; fi
    mkdir -p build && cd build
    echo "编译算子..."
    bash ../build.sh --pkg --soc=ascend950 -j$(nproc) || { echo "错误: 算子编译失败"; exit 1; }
    echo "安装算子..."
    ./custom_opp_*.run || { echo "错误: 算子安装失败"; exit 1; }
    echo "算子编译并安装成功"
    cd "${SCRIPT_DIR}"
    echo ""
fi

# ============================================================================
# 创建构建目录
# ============================================================================
echo "创建构建目录..."
mkdir -p "${BUILD_DIR}"

# ============================================================================
# CMake 配置
# ============================================================================
echo ""
echo "CMake 配置..."
cd "${BUILD_DIR}"
if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi
if [ $? -ne 0 ]; then echo "错误: CMake 配置失败"; exit 1; fi

# ============================================================================
# 编译
# ============================================================================
echo ""
echo "编译测试程序..."
make -j$(nproc)
if [ $? -ne 0 ]; then echo "错误: 编译失败"; exit 1; fi
echo "编译成功"
echo ""

# ============================================================================
# 执行测试
# ============================================================================
echo "========================================"
echo "执行测试"
echo "========================================"
./test_aclnn_fused_linear_cross_entropy_loss_grad
TEST_RESULT=$?

# ============================================================================
# 输出结果
# ============================================================================
echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "测试结果: PASS"
else
    echo "测试结果: FAIL"
fi
echo "========================================"
echo ""
exit $TEST_RESULT
