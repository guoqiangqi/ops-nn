#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# ApplyFtrl 算子 C++ ST 测试执行脚本（迭代三：全量 L0+L1+L2 + 边界 + 广播 + 确定性，CSV 驱动）
#   bash run.sh           # Real 模式（默认，需要 NPU + 已安装的 ApplyFtrl 自定义算子包）
#   bash run.sh --mock    # Mock 模式（CPU golden/比对器/校验契约自测 + L0+L1 数值 + L2 校验 + 确定性，无需 NPU）
#   bash run.sh --help
#
# 用例来源 : tests/st/testcases/aclnnApplyFtrl_l{0,1,2}_test_cases.csv（运行时解析，黑盒清单唯一真值）
# 产物     : <build_dir>/../case_run_manifest_{mock,real}.csv（黑盒执行清单）
#            <build_dir>/../dev_run_{mock,real}.log（执行结果日志）
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""

show_help() {
    echo "Usage: $0 [OPTIONS]"
    echo ""
    echo "Options:"
    echo "  --mock     Mock 模式（CPU golden 验证，无需 NPU；迭代一验收最低线）"
    echo "  --real     Real 模式（NPU 执行 aclnnApplyFtrl，默认）"
    echo "  --help     显示帮助"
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
    MODE="Mock (CPU golden)"
    MANIFEST="${SCRIPT_DIR}/case_run_manifest_mock.csv"
    RUN_LOG="${SCRIPT_DIR}/dev_run_mock.log"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
    MODE="Real (NPU)"
    MANIFEST="${SCRIPT_DIR}/case_run_manifest_real.csv"
    RUN_LOG="${SCRIPT_DIR}/dev_run_real.log"
fi

echo "========================================"
echo "ApplyFtrl 算子 ST 测试 (C++)"
echo "模式: ${MODE}"
echo "工作目录: ${SCRIPT_DIR}"
echo "========================================"

# --- 依赖检查 ---
command -v cmake >/dev/null 2>&1 || { echo "错误: 未找到 cmake"; exit 1; }
command -v g++   >/dev/null 2>&1 || { echo "错误: 未找到 g++";   exit 1; }
if [ -z "$USE_MOCK" ] && [ -z "$ASCEND_HOME_PATH" ]; then
    echo "警告: 未设置 ASCEND_HOME_PATH，Real 模式可能失败（请 source set_env.sh）"
fi

# --- Real 模式：定位并导出自定义算子 op_api 动态库路径 ---
if [ -z "$USE_MOCK" ]; then
    for d in \
        "${ASCEND_HOME_PATH}/opp/vendors/custom_nn/op_api/lib" \
        "${ASCEND_HOME_PATH}/opp/vendors/apply_ftrl_custom/op_api/lib" \
        "${ASCEND_HOME_PATH}/opp/vendors/customize/op_api/lib" \
        "/usr/local/Ascend/opp/vendors/custom_nn/op_api/lib"; do
        if [ -d "$d" ]; then export LD_LIBRARY_PATH="${d}:${LD_LIBRARY_PATH}"; echo "LD_LIBRARY_PATH += ${d}"; break; fi
    done
fi

# --- 配置 + 编译 ---
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON
else
    cmake ..
fi
make -j"$(nproc)"
echo "编译成功"

# --- 执行 ---
echo ""
echo "========================================"
echo "执行测试（manifest -> ${MANIFEST}）"
echo "========================================"
set +e
./test_aclnn_apply_ftrl --manifest "${MANIFEST}" 2>&1 | tee "${RUN_LOG}"
TEST_RESULT=${PIPESTATUS[0]}
set -e

echo ""
echo "========================================"
if [ $TEST_RESULT -eq 0 ]; then
    echo "测试结果: PASS"
else
    echo "测试结果: FAIL"
fi
echo "黑盒执行清单: ${MANIFEST}"
echo "执行结果日志: ${RUN_LOG}"
echo "========================================"
exit $TEST_RESULT
