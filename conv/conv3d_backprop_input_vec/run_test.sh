#!/bin/bash
# run_test.sh - CPU 域调试运行脚本

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TEST_DIR="${SCRIPT_DIR}/test"
BUILD_DIR="${SCRIPT_DIR}/build_out"

echo "Building and running CPU domain test..."

# 创建构建目录
mkdir -p "${BUILD_DIR}"

cd "${BUILD_DIR}"

# 编译 CPU 域测试
g++ -std=c++17 \
    -D__CCE_KT_TEST__ \
    -I/usr/local/Ascend/ascend-toolkit/latest/compiler/tikcfp/include \
    -I/usr/local/Ascend/ascend-toolkit/latest/opp/op_proto/include \
    -I"${SCRIPT_DIR}/op_host" \
    -I"${SCRIPT_DIR}/op_kernel" \
    -L/usr/local/Ascend/ascend-toolkit/latest/lib64 \
    -o test_conv3d_backprop_input_vec \
    "${TEST_DIR}/test_conv3d_backprop_input_vec.cpp" \
    -lascend_host -lregister -lgraph -lpthread

echo "Running test..."
./test_conv3d_backprop_input_vec
