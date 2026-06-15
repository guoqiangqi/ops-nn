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
# ApplyFtrl ST — 极端输入 NPU 真实运行（迭代三全覆盖：NaN/Inf 位置语义）
#   复用 run.sh 已编译的 build/apply_ftrl_st（同一主线 kernel 12 模板实例），仅替换数据与比对器。
#   3 pattern（nan_grad / accum_zero_pow / lr_zero） × 3 dtype（fp16/fp32/bf16） = 9 用例，
#   三输出 var/accum/linear 全部位置级比对（verify_extreme.py）。
#
#   用法: bash run_extreme.sh               # 需 build/apply_ftrl_st 已存在（先跑 run.sh 或 run.sh --skip-build）
#         ASCEND_RT_VISIBLE_DEVICES=1 bash run_extreme.sh   # 指定空闲 NPU 卡
# ============================================================================
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
OP_BIN="apply_ftrl_st"

die() { echo "ERROR: $*" >&2; exit 1; }

# name dtype N pattern padTail hasL1
#   nan_grad: N=300 非对齐尾块（NaN 经尾块/Cast 路径传播）；accum/lr 奇点用 N=256 对齐整张量。
CASES=(
    "EX01_fp32_nan_grad        fp32  300  nan_grad        1 1"
    "EX02_fp32_accum_zero_pow  fp32  256  accum_zero_pow  0 1"
    "EX03_fp32_lr_zero         fp32  256  lr_zero         0 1"
    "EX04_fp16_nan_grad        fp16  300  nan_grad        1 1"
    "EX05_fp16_accum_zero_pow  fp16  256  accum_zero_pow  0 1"
    "EX06_fp16_lr_zero         fp16  256  lr_zero         0 1"
    "EX07_bf16_nan_grad        bf16  300  nan_grad        1 1"
    "EX08_bf16_accum_zero_pow  bf16  256  accum_zero_pow  0 1"
    "EX09_bf16_lr_zero         bf16  256  lr_zero         0 1"
)

echo "=== [1/2] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || source /usr/local/Ascend/ascend-toolkit/set_env.sh
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"
echo "    ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset, default 0>}"

[ -f "build/${OP_BIN}" ] || die "build/${OP_BIN} 不存在，请先 bash run.sh（或 run.sh --skip-build）"

cd build
echo "=== [2/2] 逐用例: 真实 NPU 运行极端输入 + 三输出位置级 NaN/Inf 比对 ==="
PASS_CNT=0
FAIL_CNT=0
FAILED_NAMES=()
for line in "${CASES[@]}"; do
    read -r NAME DT N PAT PAD HASL1 <<< "${line}"
    echo ""
    echo "########## [${NAME}] dtype=${DT} N=${N} pattern=${PAT} padTail=${PAD} hasL1=${HASL1} ##########"
    python3 ../scripts/gen_extreme.py "${DT}" "${N}" "${PAT}" || die "gen_extreme.py 失败 (${NAME})"

    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${DT}" "${N}" "${PAD}" "${HASL1}" || die "Kernel 运行失败 (${NAME})"
    for f in var_out accum_out linear_out; do
        [ -f "output/${f}.bin" ] || die "运行后 output/${f}.bin 不存在 (${NAME})"
    done

    if python3 ../scripts/verify_extreme.py "${DT}" "${PAT}"; then
        echo ">>> [${NAME}] PASS"
        PASS_CNT=$((PASS_CNT + 1))
    else
        echo ">>> [${NAME}] FAIL"
        FAIL_CNT=$((FAIL_CNT + 1))
        FAILED_NAMES+=("${NAME}")
    fi
done

echo ""
echo "========================================"
echo "ApplyFtrl ST 极端输入 NPU 结果"
echo "  总计: $((PASS_CNT + FAIL_CNT))   通过: ${PASS_CNT}   失败: ${FAIL_CNT}"
if [ "${FAIL_CNT}" -eq 0 ]; then
    echo "  RESULT: PASS (100%)"
    echo "========================================"
    exit 0
else
    echo "  RESULT: FAIL  失败用例: ${FAILED_NAMES[*]}"
    echo "========================================"
    exit 1
fi
