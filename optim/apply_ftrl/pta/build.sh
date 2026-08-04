#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# apply_ftrl PTA 构建脚本 — CLI 直调 harness + torch_npu pybind 适配层.
#   用法:
#     source ${ASCEND_HOME_PATH}/set_env.sh
#     bash build.sh                 # 构建 CLI + pybind .so
#     bash build.sh --no-pybind     # 仅构建 CLI（不依赖 torch）
#     bash build.sh --smoke         # 构建后跑 pybind python 冒烟
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYBIND=ON
SMOKE=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-pybind) PYBIND=OFF; shift ;;
        --smoke)     SMOKE=1; shift ;;
        --help|-h)   grep -E '^#( |=|$)' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source set_env.sh"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

echo "=== 构建 apply_ftrl PTA (--npu-arch=dav-3510, pybind=${PYBIND}) ==="
mkdir -p build
( cd build && cmake -DBUILD_PTA_PYBIND=${PYBIND} .. && make -j4 ) || die "编译失败"

echo "=== 构建产物 ==="
ls -1 build/apply_ftrl_direct build/apply_ftrl_pta.so 2>/dev/null || true

if [ "${SMOKE}" -eq 1 ]; then
    [ "${PYBIND}" = "ON" ] || die "--smoke 需要 pybind 构建 (去掉 --no-pybind)"
    echo "=== pybind python 冒烟 ==="
    export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
    PYTHONPATH="${SCRIPT_DIR}/build:${PYTHONPATH:-}" python3 "${SCRIPT_DIR}/scripts/smoke_test.py" || die "pybind 冒烟失败"
fi

echo "=== 完成 ==="
