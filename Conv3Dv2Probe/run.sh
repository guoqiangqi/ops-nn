#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Probe 一键编译运行脚本(AscendC <<<>>> 直调, 无 libopapi 依赖)
# 用法:
#   source /path/to/cann/set_env.sh && bash run.sh [-c <case>] [-r <rounds>] [--repeat <n>] [--cores <n>]
#                                                  [--dtype <int8|fp16|bf16|fp32>] [--gauss] [--sample <N>]
#   PREBUILT=1 bash run.sh ...          # 目标机无编译器时跳过编译, 使用随包二进制
# 前置: ASCEND_HOME_PATH 已 source(编译机), 或 PREBUILT=1(执行机)
# ST 复现口径(详见 README "ST 复现工作流"): case9/10/11 用 -r 100 对齐 ST RunTurn=100,
#   快速档 --sample 8(每轮每核 8 个 64KB 窗口), 全量档不加 --sample(默认).

set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
BUILD_DIR=${SCRIPT_DIR}/build
APP=${BUILD_DIR}/conv3dprobe

if [ -z "${ASCEND_HOME_PATH:-}" ]; then
    echo "[run.sh][ERROR] ASCEND_HOME_PATH is empty, CANN environment not loaded."
    echo "  Run: source /path/to/cann/set_env.sh first."
    exit 1
fi

if [ "${PREBUILT:-0}" -eq 1 ]; then
    echo "[run.sh] PREBUILT=1, skip build (prebuilt binary from compile environment)"
    if [ ! -x "${APP}" ]; then
        echo "[run.sh][ERROR] ${APP} not found or not executable, prebuilt package incomplete."
        exit 1
    fi
else
    mkdir -p "${BUILD_DIR}"
    (cd "${BUILD_DIR}" && cmake "${SCRIPT_DIR}" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_PREFIX_PATH="${ASCEND_HOME_PATH}/compiler/tikcpp/ascendc_kernel_cmake")
    cmake --build "${BUILD_DIR}" -j
fi

# 上板运行(参数透传), 打屏落盘
RUN_LOG="${SCRIPT_DIR}/probe_$(date +%Y%m%d_%H%M%S).log"
echo "[run.sh] console log: ${RUN_LOG}"
set +e
stdbuf -oL "${APP}" "$@" 2>&1 | tee "${RUN_LOG}"
APP_RC=${PIPESTATUS[0]}
exit "${APP_RC}"
