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
# ApplyFtrl ST — TilingKey 全 12 组合补全（迭代三：补 run.sh 矩阵未覆盖的 padTail=0 & HAS_L1=0）
#   run.sh 的 24 用例覆盖 12 组合中的 9 个（padTail=0&l1 / padTail=1&l1 / padTail=1&l0）；
#   余下 padTail=0 & HAS_L1=0（编译期快路 + 对齐主路径）此前仅 op_kernel UT（T007/T011）CPU 孪生覆盖，
#   本脚本将其补到真实 NPU，使 12 组合 100% 在 NPU 实测。
#   HAS_L1=0 静态丢弃门控（var=-linear_t/quadratic），故 l1=0.0（golden 门控在 l1=0 时与无门控等价）。
#
#   用法: bash run_tilingkey_complete.sh        # 需 build/apply_ftrl_st 已存在
#         ASCEND_RT_VISIBLE_DEVICES=1 bash run_tilingkey_complete.sh
# ============================================================================
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
OP_BIN="apply_ftrl_st"
die() { echo "ERROR: $*" >&2; exit 1; }

# name dtype N padTail hasL1 l1   (对齐 N=1024 -> pad0; hasL1=0 -> 编译期快路, l1=0.0)
CASES=(
    "TK_fp32_pad0_l0  fp32  1024  0 0 0.0"
    "TK_fp16_pad0_l0  fp16  1024  0 0 0.0"
    "TK_bf16_pad0_l0  bf16  1024  0 0 0.0"
)

echo "=== [1/2] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || source /usr/local/Ascend/ascend-toolkit/set_env.sh
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"
echo "    ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset, default 0>}"
[ -f "build/${OP_BIN}" ] || die "build/${OP_BIN} 不存在，请先 bash run.sh（或 run.sh --skip-build）"

cd build
echo "=== [2/2] 逐用例: padTail=0 & HAS_L1=0 组合 NPU 运行 + 三输出比对 ==="
PASS_CNT=0; FAIL_CNT=0; FAILED_NAMES=()
for line in "${CASES[@]}"; do
    read -r NAME DT N PAD HASL1 L1 <<< "${line}"
    echo ""
    echo "########## [${NAME}] dtype=${DT} N=${N} padTail=${PAD} hasL1=${HASL1} l1=${L1} ##########"
    python3 ../scripts/gen_data.py "${DT}" "${N}" "${L1}" || die "gen_data.py 失败 (${NAME})"
    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${DT}" "${N}" "${PAD}" "${HASL1}" || die "Kernel 运行失败 (${NAME})"
    if python3 ../scripts/verify_result.py "${DT}"; then
        echo ">>> [${NAME}] PASS"; PASS_CNT=$((PASS_CNT + 1))
    else
        echo ">>> [${NAME}] FAIL"; FAIL_CNT=$((FAIL_CNT + 1)); FAILED_NAMES+=("${NAME}")
    fi
done

echo ""
echo "========================================"
echo "ApplyFtrl ST TilingKey 补全（padTail=0 & HAS_L1=0）NPU 结果"
echo "  总计: $((PASS_CNT + FAIL_CNT))   通过: ${PASS_CNT}   失败: ${FAIL_CNT}"
if [ "${FAIL_CNT}" -eq 0 ]; then
    echo "  RESULT: PASS (100%)"; echo "========================================"; exit 0
else
    echo "  RESULT: FAIL  失败用例: ${FAILED_NAMES[*]}"; echo "========================================"; exit 1
fi
