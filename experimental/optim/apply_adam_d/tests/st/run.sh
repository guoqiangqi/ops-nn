#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# ApplyAdamD 算子 C++ ST 测试执行脚本
#
#   bash run.sh --mock     # Mock 模式：CPU golden 自测（route=st_cpp，无需 NPU；本开发任务）
#   bash run.sh            # Real 模式：GE 图模式（GEIR）NPU 执行（route=st_real，需 NPU + 已安装 custom_opp）
#
# 算子无 aclnn → Real 走图模式（参考 examples/test_geir_apply_adam_d.cpp），下发经 custom_opp
# 注册的 op_host(infershape+tiling) + op_kernel(apply_adam_d) 自定义算子包（libcust*.so）。
# ============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
USE_MOCK=""

show_help() {
    echo "Usage: $0 [--mock|--real] [--help]"
    echo "  --mock   CPU golden 自测（route=st_cpp，无需 NPU）"
    echo "  --real   GE 图模式 NPU 执行（route=st_real，默认；需 NPU + custom_opp）"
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
    MODE="Mock (CPU golden, route=st_cpp)"
else
    BUILD_DIR="${SCRIPT_DIR}/build-real"
    MODE="Real (GE 图模式 NPU, route=st_real)"
fi

echo "========================================"
echo "ApplyAdamD ST 测试 (C++) - 模式: ${MODE}"
echo "========================================"

# Real 模式：自定义算子包（custom_opp）库路径
if [ -z "$USE_MOCK" ]; then
    for d in \
        "${ASCEND_HOME_PATH}/opp/vendors/apply_adam_d_custom/op_proto/lib" \
        "${ASCEND_HOME_PATH}/opp/vendors/apply_adam_d_custom/op_api/lib" \
        "/usr/local/Ascend/opp/vendors/apply_adam_d_custom/op_proto/lib"; do
        if [ -d "$d" ]; then
            export LD_LIBRARY_PATH="${d}:${LD_LIBRARY_PATH}"
            echo "custom_opp lib: $d"
        fi
    done
    if [ -z "$ASCEND_HOME_PATH" ]; then
        echo "警告: 未设置 ASCEND_HOME_PATH（Real 模式需要）；请 source <ascend>/set_env.sh"
    fi
fi

mkdir -p "${BUILD_DIR}"
mkdir -p "${SCRIPT_DIR}/results"
cd "${BUILD_DIR}"

echo "CMake 配置..."
if [ -n "$USE_MOCK" ]; then
    cmake .. -DUSE_MOCK=ON >/dev/null
else
    cmake .. >/dev/null
fi

echo "编译..."
make -j"$(nproc)"

echo ""
echo "========================================"
echo "执行测试"
echo "========================================"
LOG_FILE="${SCRIPT_DIR}/results/st_dev_run.log"
set +e
"${BUILD_DIR}/test_apply_adam_d" "${SCRIPT_DIR}" 2>&1 | tee "${LOG_FILE}"
TEST_RESULT=${PIPESTATUS[0]}
set -e

echo ""
echo "========================================"
if [ "$TEST_RESULT" -eq 0 ]; then
    echo "测试结果: PASS"
else
    echo "测试结果: FAIL"
fi
echo "日志: ${LOG_FILE}"
echo "结果: ${SCRIPT_DIR}/results/st_dev_result.json"
echo "清单: ${SCRIPT_DIR}/case_manifest.json"
echo "========================================"

exit $TEST_RESULT
