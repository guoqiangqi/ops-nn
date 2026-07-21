#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# NormalizeBBox 算子 C++ ST 测试执行脚本（迭代三 L0 门槛 + L1 功能/精度 + L2 异常）
#
# 黑盒执行清单（L0 用例，映射 tests/st/testcases/aclnnNormalizeBBox_l0_test_cases.csv）:
#   L0_001  fp32 normal   (4,1,4)   hw(4,3)   box[0.01,1]  hw[1,100]    matches_oracle
#   L0_002  fp16 normal   (8,31,4)  hw(8,3)   box[-100,100] hw[1,2]     matches_oracle
#   L0_003  fp32 normal   (35,15,4) hw(35,3)  box[2,10]    hw[0,0]      除零 inf/nan
#   L0_004  fp16 reversed (1,4,3)   hw(1,3)   box[0,0.001] hw[2,10]     matches_oracle
#   L0_005  fp32 reversed (14,4,2)  hw(14,3)  box[1,2]     hw[1,2]      matches_oracle
#   L0_006  fp16 normal   (1,1,4)   hw(1,3)   box[inf,inf] hw[1,100]    Inf 传播
#   L0_007  fp32 empty    (2,0,4)   hw(2,3)   box[0.01,1]  hw[1,100]    returns_empty (num=0)
#
# L1 功能/精度用例（59 条，映射 aclnnNormalizeBBox_l1_test_cases.csv 代表集）:
#   4 键交叉：boxes.dtype(fp16/fp32) × reversed_box.value(false/true) × reversed_box.exist
#            × shape 规模场景（tiny/尾块 n7,n31/对齐/单batch大num/多核大batch/reversed 各布局）
#   spec boundary B01–B13（正常/空/非对齐/极小/大规模/单batch/reversed 各布局）
#   spec extreme  E01–E13（NaN 传播/除零 inf-nan/全零/Inf/大坐标/小坐标，双 dtype/双 layout 交叉）
#   补充组 N01–N13 / R01–R11 / V01–V05（dtype×规模/切分/尾块/取值范围交叉扩充）
#
# L2 异常用例（9 条 raises_error，映射 aclnnNormalizeBBox_l2_test_cases.csv）:
#   X01 boxes 非3维 / X02 shape_hw[1]!=3 / X03 normal 坐标!=4 / X04 reversed 坐标!=4 /
#   X05 batch 不一致 / X06 boxes bf16 / X07 boxes fp64 / X08 shape_hw int64 / X09 shape_hw 非2维
#   → 期望 aclnnNormalizeBBoxGetWorkspaceSize 返回 ACLNN_ERR_PARAM_INVALID(161002)（非崩溃）。
#   Real：真机调接口断言错误码；Mock：CPU 校验器镜像 CheckParams 断言拦截错误码。
#
# 用法:
#   bash run.sh          # Real 模式（NPU 执行 vs CPU golden + L2 错误码断言，需安装算子包）
#   bash run.sh --mock   # Mock 模式（CPU golden 自比对 + L2 校验器，无需 NPU）
# ============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""
BUILD_DIR=""

show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo "  --mock    Mock 模式（CPU golden 自比对，无需 NPU）"
    echo "  --real    Real 模式（NPU 执行 vs CPU golden，默认）"
    echo "  --help    显示帮助"
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --mock) USE_MOCK="-DUSE_MOCK=ON"; shift ;;
        --real) USE_MOCK=""; shift ;;
        --help|-h) show_help; exit 0 ;;
        *) echo "未知参数: $1"; show_help; exit 1 ;;
    esac
done

if [ -n "$USE_MOCK" ]; then
    BUILD_DIR="${SCRIPT_DIR}/build-mock"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
fi

echo "========================================"
echo "NormalizeBBox 算子 ST 测试 (C++)"
echo "========================================"
if [ -n "$USE_MOCK" ]; then
    echo "模式: Mock (CPU golden 自比对)"
else
    echo "模式: Real (NPU 执行, 默认)"
fi
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"
echo ""

# 依赖检查
if ! command -v cmake &> /dev/null; then echo "错误: 未找到 cmake"; exit 1; fi
if ! command -v g++ &> /dev/null; then echo "错误: 未找到 g++"; exit 1; fi

if [ -z "$USE_MOCK" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "警告: 未设置 ASCEND_HOME_PATH，Real 模式需先 source set_env.sh"
fi

# Real 模式：设置自定义算子 op_api lib 到 LD_LIBRARY_PATH
# 实际安装包 vendor 名为 custom_nn（列首）；normalize_bbox_custom 为历史软链，保留为兼容 fallback。
if [ -z "$USE_MOCK" ]; then
    for candidate_dir in \
        "${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib" \
        "${ASCEND_HOME_PATH}/opp/vendors/normalize_bbox_custom/op_api/lib" \
        "${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib" \
        "/usr/local/Ascend/opp/vendors/custom_nn/op_api/lib" \
        "/usr/local/Ascend/opp/vendors/normalize_bbox_custom/op_api/lib"; do
        if [ -d "$candidate_dir" ]; then
            export LD_LIBRARY_PATH=${candidate_dir}:${LD_LIBRARY_PATH}
            echo "LD_LIBRARY_PATH += ${candidate_dir}"
            break
        fi
    done
fi

# 编译
echo ""
echo "创建构建目录: ${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"

echo "CMake 配置..."
if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi

echo ""
echo "编译测试程序..."
make -j"$(nproc)"
echo "编译成功"
echo ""

# 执行
echo "========================================"
echo "执行测试"
echo "========================================"
./test_aclnn_normalize_bbox
TEST_RESULT=$?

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
