#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "========================================"
echo "SoftMarginLossGrad 算子 UT 测试"
echo "========================================"
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

echo "检查依赖..."
if ! command -v cmake &> /dev/null; then
    echo "错误: 未找到 cmake"
    exit 1
fi

if ! command -v g++ &> /dev/null; then
    echo "错误: 未找到 g++"
    exit 1
fi

echo "依赖检查完成"
echo ""

echo "创建构建目录..."
mkdir -p "${BUILD_DIR}"

echo ""
echo "CMake 配置..."
cd "${BUILD_DIR}"

cmake ..

if [ $? -ne 0 ]; then
    echo "错误: CMake 配置失败"
    exit 1
fi

echo ""
echo "编译测试程序..."
make -j$(nproc)

if [ $? -ne 0 ]; then
    echo "错误: 编译失败"
    exit 1
fi

echo "编译成功"
echo ""

echo "========================================"
echo "执行测试"
echo "========================================"

./test_soft_margin_loss_grad_tiling

TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "测试结果: PASS ✓"
else
    echo "测试结果: FAIL ✗"
fi
echo "========================================"
echo ""

exit $TEST_RESULT
