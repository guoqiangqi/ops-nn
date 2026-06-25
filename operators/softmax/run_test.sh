#!/bin/bash

# Softmax 算子测试运行脚本
# 使用方法: ./run_test.sh [options]
#   --all: 运行所有测试
#   --ut: 只运行单元测试
#   --filter <pattern>: 按模式过滤测试

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
TEST_EXE="${BUILD_DIR}/bin/test_softmax"

# 参数解析
RUN_ALL=ON
RUN_UT=OFF
FILTER=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --all)
            RUN_ALL=ON
            shift
            ;;
        --ut)
            RUN_UT=ON
            RUN_ALL=OFF
            shift
            ;;
        --filter)
            FILTER="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--all|--ut] [--filter <pattern>]"
            exit 1
            ;;
    esac
done

# 检查构建目录
if [ ! -d "$BUILD_DIR" ]; then
    echo "Error: Build directory not found. Please run build.sh first."
    exit 1
fi

# 检查测试可执行文件
if [ ! -f "$TEST_EXE" ]; then
    echo "Error: Test executable not found at ${TEST_EXE}"
    exit 1
fi

# 设置环境变量
export LD_LIBRARY_PATH="${BUILD_DIR}/lib:${LD_LIBRARY_PATH}"

echo "=========================================="
echo "Softmax Operator Test Suite"
echo "=========================================="

# 运行单元测试
if [ "$RUN_ALL" = "ON" ] || [ "$RUN_UT" = "ON" ]; then
    echo ""
    echo "Running Unit Tests..."
    echo "------------------------------------------"
    
    if [ -n "$FILTER" ]; then
        $TEST_EXE --gtest_filter="$FILTER"
    else
        $TEST_EXE
    fi
    
    echo ""
    echo "Unit Tests Completed!"
fi

echo ""
echo "=========================================="
echo "All Tests Completed!"
echo "=========================================="
