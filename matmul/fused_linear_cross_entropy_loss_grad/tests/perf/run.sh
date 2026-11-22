#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the LICENSE in the root of the software repository for the full text of the License.
# ============================================================================
# fused_linear_cross_entropy_loss_grad 性能对比测试执行脚本（库上 vs 我方 A5 对比）
#
# 用法（容器内，算子包已按当前被测版本安装）:
#   bash run.sh <tag>          # tag = ours / lib（写入 perf_flceg_<tag>.csv + dumps_<tag>/）
#
# 前置：
#   1. source /usr/local/Ascend/ascend-toolkit/set_env.sh（ASCEND_HOME_PATH 生效）
#   2. 安装本算子 run 包（被测版本的 vendors 部署）
#
# 计时口径：每 case warmup 3 + 10 轮（GetWorkspaceSize+Call+Sync 端到端 host 计时）取中位数；
# 追加 1 轮输出 dump（ig/wg fp16 原始位流）供两版本 max_abs 交叉比对；输入逐 tensor FNV 哈希
# 打印（两容器日志必须一致——同 seed 同分布对账）。
# ----------------------------------------------------------------------------------------------------------
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:-run}"
DUMP_DIR="${SCRIPT_DIR}/dumps_${TAG}"
if [ -z "$ASCEND_HOME_PATH" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
    for env_sh in /usr/local/Ascend/ascend-toolkit/set_env.sh; do
        if [ -f "$env_sh" ]; then
            echo "source ${env_sh}"
            source "$env_sh"
            break
        fi
    done
fi
if [ -z "$ASCEND_HOME_PATH" ] || [ ! -d "$ASCEND_HOME_PATH" ]; then
    echo "错误: ASCEND_HOME_PATH 未设置"; exit 1
fi

# vendor env（libcust_opapi.so 运行时路径）
VENDOR_ENV=$(ls /usr/local/Ascend/ascend-toolkit/latest/vendors/*/bin/set_env.bash 2>/dev/null | head -1)
if [ -n "$VENDOR_ENV" ]; then
    echo "source vendor env: ${VENDOR_ENV}"
    source "$VENDOR_ENV"
fi

mkdir -p "${DUMP_DIR}"

# 比对工具（两版本输出 max_abs 交叉比对用）
g++ -O2 -o "${SCRIPT_DIR}/compare_flceg" "${SCRIPT_DIR}/compare_flceg.cpp"

BUILD_DIR="${SCRIPT_DIR}/build-real"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake .. > /dev/null
make -j8 2>&1 | tail -2

CSV="perf_flceg_${TAG}.csv"
LOG="perf_flceg_${TAG}.log"
echo "==== perf run (tag=${TAG}) ===="
./perf_aclnn_flceg "${CSV}" "${DUMP_DIR}" 2>&1 | tee "${LOG}"
echo "csv -> ${BUILD_DIR}/${CSV}"
echo "dumps -> ${DUMP_DIR}"
