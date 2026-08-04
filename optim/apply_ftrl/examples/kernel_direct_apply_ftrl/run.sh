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
# ApplyFtrl 调用示例执行脚本 — kernel 直调（真机 Ascend950PR / arch35）
# ----------------------------------------------------------------------------
#   路线B：ApplyFtrl A5 基线无 op_api/aclnn（git 确认），调用/验证走 graph/kernel 直调，
#   复用 tests/harness / probe/probe_full_chain 直调范式。
#
#   流程: 编译（--npu-arch=dav-3510）→ [for dtype in fp32 fp16 bf16] gen_data → NPU 下发
#         生产 RegBase kernel → verify（三路原地回写 var/accum/linear vs CPU golden）。
#   容差 (max_relative): bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4
#
#   用法:
#     source ${ASCEND_HOME_PATH}/set_env.sh
#     export ASCEND_RT_VISIBLE_DEVICES=0
#     bash run.sh                # 完整流程（编译 + 3 dtype 下发 + 校验）
#     bash run.sh --skip-build   # 跳过编译，复用已有产物
#     bash run.sh --dtype fp32   # 仅单个 dtype
#
#   退出码: 0 全部通过 / 1 任一 dtype 失败
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_NAME="apply_ftrl_direct"
ALL_DTYPES=(fp32 fp16 bf16)

SKIP_BUILD=0
ONE_DTYPE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1; shift ;;
        --dtype)      ONE_DTYPE="$2"; shift 2 ;;
        --help|-h)    grep -E '^#( |=|$)' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

DTYPES=("${ALL_DTYPES[@]}")
[ -n "$ONE_DTYPE" ] && DTYPES=("$ONE_DTYPE")

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/3] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先配置 CANN 环境"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
echo "    ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_NAME}" ] || die "--skip-build 指定但 build/${OP_NAME} 不存在，请先完整编译"
    echo "=== [2/3] 跳过编译（复用已有产物）==="
else
    echo "=== [2/3] 编译（--npu-arch=dav-3510, Ascend950PR / arch35）==="
    mkdir -p build
    ( cd build && cmake .. && make -j4 ) || die "编译失败"
fi

cd build

echo ""
echo "=== [3/3] 示例执行（真机 NPU device ${ASCEND_RT_VISIBLE_DEVICES}）==="
echo "    容差(max_relative): bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4"
echo "    dtypes: ${DTYPES[*]}"
echo ""

TOTAL=0; PASSED=0; FAILED_LIST=()
for dt in "${DTYPES[@]}"; do
    TOTAL=$((TOTAL+1))
    echo "---------- dtype=${dt} ----------"
    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    if ! python3 ../scripts/gen_data.py "${dt}"; then
        echo "[FAIL] ${dt}: gen_data 失败"; FAILED_LIST+=("${dt}"); continue
    fi
    if ! "./${OP_NAME}" "${dt}"; then
        echo "[FAIL] ${dt}: NPU 运行失败"; FAILED_LIST+=("${dt}"); continue
    fi
    if python3 ../scripts/verify_result.py "${dt}"; then
        echo "[PASS] ${dt}"; PASSED=$((PASSED+1))
    else
        echo "[FAIL] ${dt}: 精度校验未通过"; FAILED_LIST+=("${dt}")
    fi
    echo ""
done

echo "========================================================"
echo "示例汇总: PASS ${PASSED} / ${TOTAL}"
if [ ${#FAILED_LIST[@]} -eq 0 ]; then
    echo "=== 完成：${PASSED}/${TOTAL} 全部通过（100%）==="
    echo "========================================================"
    exit 0
else
    echo "=== 失败: ${FAILED_LIST[*]} ==="
    echo "========================================================"
    exit 1
fi
