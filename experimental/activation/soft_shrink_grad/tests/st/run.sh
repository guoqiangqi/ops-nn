#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
BUILD_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --help|-h) echo "Usage: $0 [--mock|--real]"; exit 0 ;;
        *) shift ;;
    esac
done

if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "soft_shrink_grad 算子 ST 测试"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "模式: Mock (CPU golden 验证)"
else
    echo "模式: Real (NPU 执行，默认)"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"

echo ""
echo "检查依赖..."
if [ -z "$USE_MOCK" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "警告: 未设置 ASCEND_HOME_PATH"
fi
echo "依赖检查完成"

echo ""
echo "设置环境变量..."
if [ -n "$ASCEND_HOME_PATH" ]; then
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}
fi
if [ -d "${ASCEND_HOME_PATH}/opp/vendors/soft_shrink_grad/op_api/lib" ]; then
    export LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/soft_shrink_grad/op_api/lib:${LD_LIBRARY_PATH}
    echo "LD_LIBRARY_PATH: ${ASCEND_HOME_PATH}/opp/vendors/soft_shrink_grad/op_api/lib"
fi
echo "环境变量设置完成"

echo ""
echo "创建构建目录..."
mkdir -p "${BUILD_DIR}"

echo ""
echo "CMake 配置..."
cd "${BUILD_DIR}"
if [ -n "$USE_MOCK" ]; then cmake .. -DUSE_MOCK=ON; else cmake ..; fi

echo ""
echo "编译测试程序..."
make -j$(nproc)
echo "编译成功"

echo ""
echo "========================================"
echo "执行测试"
echo "========================================"
echo "执行内置测试用例..."
./test_aclnn_soft_shrink_grad
TEST_RESULT=$?

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then echo "测试结果: PASS"; else echo "测试结果: FAIL"; fi
echo "========================================"
exit $TEST_RESULT
