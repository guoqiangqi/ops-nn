#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# 双 CANN 环境顺序执行 aic_stl_scan.sh 的包装脚本(dual_cann_run.sh)
#
# 流程: 在两个独立子 shell 中分别 source 各自 CANN 环境后执行同一份 aic_stl_scan.sh,
#       两次执行的运行目录不同(logpath 产物天然隔离), lptest 调压工具目录(TOOL_DIR)共用一份.
#       子 shell 环境互不污染, 无需手动清除环境变量.
#
# 用法: bash dual_cann_run.sh [aic_stl_scan.sh 的参数...]
#       如: bash dual_cann_run.sh -d 1 --run 3
#       参数原样透传给两遍执行.
#
# 说明: 第一遍失败不中止第二遍(便于对比两环境数据), 结束时打印两遍退出码.

set -u

# ==================== 可配置常量(按实际环境修改) ====================
CANN1_HOME="/path/to/cann1"        # 第一遍 CANN 安装路径(须含 set_env.sh)
CANN2_HOME="/path/to/cann2"        # 第二遍 CANN 安装路径(须含 set_env.sh)
RUN_DIR1="/path/to/run_dir1"       # 第一遍运行目录(logpath 产物落此)
RUN_DIR2="/path/to/run_dir2"       # 第二遍运行目录(logpath 产物落此)
# ====================================================================

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SCAN_SH="${SCRIPT_DIR}/aic_stl_scan.sh"

# ------------------------- 前置检查 -------------------------
for d in "${CANN1_HOME}" "${CANN2_HOME}"; do
    if [ ! -f "${d}/set_env.sh" ]; then
        echo "[dual][ERROR] ${d}/set_env.sh not found, check CANN path."
        exit 1
    fi
done
if [ ! -f "${SCAN_SH}" ]; then
    echo "[dual][ERROR] ${SCAN_SH} not found."
    exit 1
fi
mkdir -p "${RUN_DIR1}" "${RUN_DIR2}"

# ------------------------- 两遍执行(子 shell 环境隔离) -------------------------
echo "[dual] start at $(date '+%F %T')"
echo "[dual] round 1: CANN=${CANN1_HOME}, run_dir=${RUN_DIR1}, args: $*"
bash -c 'source "$1"/set_env.sh && cd "$2" && exec bash "$3" "${@:4}"' _ "${CANN1_HOME}" "${RUN_DIR1}" "${SCAN_SH}" "$@"
RC1=$?
echo "[dual] round 1 finished, exit code ${RC1}"

echo ""
echo "[dual] round 2: CANN=${CANN2_HOME}, run_dir=${RUN_DIR2}, args: $*"
bash -c 'source "$1"/set_env.sh && cd "$2" && exec bash "$3" "${@:4}"' _ "${CANN2_HOME}" "${RUN_DIR2}" "${SCAN_SH}" "$@"
RC2=$?
echo "[dual] round 2 finished, exit code ${RC2}"

echo ""
echo "[dual] all finished at $(date '+%F %T'), round1 exit=${RC1}, round2 exit=${RC2}"
echo "[dual] results: ${RUN_DIR1}/logpath/  and  ${RUN_DIR2}/logpath/"
[ "${RC1}" -eq 0 ] && [ "${RC2}" -eq 0 ]
