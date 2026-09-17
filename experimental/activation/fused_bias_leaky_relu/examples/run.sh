#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# FusedBiasLeakyRelu GEIR 动态 shape 示例编译 / 运行脚本。
#
# 用法:
#   bash run.sh              # 编译 test_geir_fused_bias_leaky_relu_dynamic（仅编译）
#   bash run.sh --run-geir   # 额外尝试端到端运行（需已部署 FusedBiasLeakyRelu 自定义算子包）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
RUN_GEIR=0
for arg in "$@"; do
    case "${arg}" in
        --run-geir) RUN_GEIR=1 ;;
        *) echo "Unknown argument: ${arg}"; exit 1 ;;
    esac
done

# ---- 环境 ----
if [ -z "${ASCEND_HOME_PATH}" ]; then
    for f in /usr/local/Ascend/cann-9.0.0/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        [ -f "$f" ] && source "$f" && break
    done
fi
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
ARCH_INFO="$(uname -m)"

GRAPH_INCLUDE_PATH="${ASCEND_HOME_PATH}/include/graph"
GE_INCLUDE_PATH="${ASCEND_HOME_PATH}/include/ge"
INCLUDE_PATH="${ASCEND_HOME_PATH}/include"
EXTERNAL_INCLUDE_PATH="${ASCEND_HOME_PATH}/include/external"
LINUX_INCLUDE_PATH="${ASCEND_HOME_PATH}/${ARCH_INFO}-linux/include"
INC_INCLUDE_PATH="${ASCEND_HOME_PATH}/opp/built-in/op_proto/inc"
GRAPH_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64"

mkdir -p "${BUILD_DIR}"

# ---- 编译图模式动态 shape 示例 ----
echo "==== 编译图模式动态 shape 示例 test_geir_fused_bias_leaky_relu_dynamic.cpp ===="
g++ "${SCRIPT_DIR}/test_geir_fused_bias_leaky_relu_dynamic.cpp" \
    -std=c++17 \
    -I "${GRAPH_INCLUDE_PATH}" -I "${GE_INCLUDE_PATH}" -I "${INCLUDE_PATH}" \
    -I "${EXTERNAL_INCLUDE_PATH}" -I "${LINUX_INCLUDE_PATH}" -I "${INC_INCLUDE_PATH}" \
    -L "${GRAPH_LIBRARY_PATH}" \
    -lgraph -lge_runner -lgraph_base -lge_compiler \
    -o "${BUILD_DIR}/test_geir_fused_bias_leaky_relu_dynamic"
echo "[OK] 编译通过 -> ${BUILD_DIR}/test_geir_fused_bias_leaky_relu_dynamic"

if [ "${RUN_GEIR}" = "1" ]; then
    echo "---- 尝试端到端运行 test_geir (需已部署 FusedBiasLeakyRelu 自定义算子包) ----"
    cd "${BUILD_DIR}"
    set +e
    ./test_geir_fused_bias_leaky_relu_dynamic
    echo "test_geir run exit=$?"
    set -e
else
    echo "[SKIP] 端到端运行（COMPILE-ONLY）。"
    echo "       端到端运行需部署 FusedBiasLeakyRelu 自定义算子包并 source 其 set_env，再执行 bash run.sh --run-geir。"
fi
