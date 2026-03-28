#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "SoftMarginLossGrad 算子完整测试套件"
echo "========================================"
echo ""

UT_RESULT=0
ST_RESULT=0

echo "========================================"
echo "1. 运行单元测试 (UT)"
echo "========================================"
echo ""

cd "${SCRIPT_DIR}/ut"
if [ -f "run.sh" ]; then
    ./run.sh
    UT_RESULT=$?
else
    echo "警告: UT 测试脚本不存在"
    UT_RESULT=1
fi

echo ""

echo "========================================"
echo "2. 运行系统测试 (ST - Mock 模式)"
echo "========================================"
echo ""

cd "${SCRIPT_DIR}/st"
if [ -f "run.sh" ]; then
    ./run.sh --mock
    ST_RESULT=$?
else
    echo "警告: ST 测试脚本不存在"
    ST_RESULT=1
fi

echo ""

echo "========================================"
echo "测试结果汇总"
echo "========================================"
echo ""

if [ $UT_RESULT -eq 0 ]; then
    echo "✓ UT 测试: PASS"
else
    echo "✗ UT 测试: FAIL"
fi

if [ $ST_RESULT -eq 0 ]; then
    echo "✓ ST 测试: PASS"
else
    echo "✗ ST 测试: FAIL"
fi

echo ""
echo "========================================"

if [ $UT_RESULT -eq 0 ] && [ $ST_RESULT -eq 0 ]; then
    echo "总体结果: 全部通过 ✓"
    echo "========================================"
    exit 0
else
    echo "总体结果: 存在失败 ✗"
    echo "========================================"
    exit 1
fi
