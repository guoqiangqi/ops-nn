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
# ApplyFtrl ST — 确定性（bit-wise reproducible）NPU 验证（迭代三全覆盖）
#   对标 spec.yaml determinism: required=true / bitwise_reproducible=true。
#   同一输入连续两次真实 NPU 执行，三输出 var/accum/linear 字节（sha256）完全一致。
#   覆盖每 dtype 的对齐多核 + 非对齐尾块满核两类（多核切分顺序无关性最易暴露不确定性）。
#
#   用法: bash run_determinism.sh        # 需 build/apply_ftrl_st 已存在
#         ASCEND_RT_VISIBLE_DEVICES=1 bash run_determinism.sh
# ============================================================================
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"
OP_BIN="apply_ftrl_st"

die() { echo "ERROR: $*" >&2; exit 1; }

# name dtype N padTail hasL1 l1   (REP=2 次重复执行字节比对)
CASES=(
    "DT01_fp32_aligned_1024   fp32  1024   0 1 0.01"
    "DT02_fp32_tail_12716     fp32  12716  1 1 0.005"
    "DT03_fp16_aligned_1024   fp16  1024   0 1 0.01"
    "DT04_fp16_tail_12716     fp16  12716  1 1 0.005"
    "DT05_bf16_aligned_1024   bf16  1024   0 1 0.01"
    "DT06_bf16_tail_12716     bf16  12716  1 1 0.005"
)

echo "=== [1/2] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || source /usr/local/Ascend/ascend-toolkit/set_env.sh
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"
echo "    ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-<unset, default 0>}"

[ -f "build/${OP_BIN}" ] || die "build/${OP_BIN} 不存在，请先 bash run.sh（或 run.sh --skip-build）"

cd build
echo "=== [2/2] 逐用例: 同输入两次 NPU 执行 + 三输出 sha256 字节一致比对 ==="
PASS_CNT=0
FAIL_CNT=0
FAILED_NAMES=()
run_once() {  # $1=tag  -> 运行一次, 输出 sha256 串到 stdout
    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${DT}" "${N}" "${PAD}" "${HASL1}" >/dev/null 2>&1 || die "Kernel 运行失败"
    sha256sum output/var_out.bin output/accum_out.bin output/linear_out.bin | awk '{print $1}' | tr '\n' ' '
}
for line in "${CASES[@]}"; do
    read -r NAME DT N PAD HASL1 L1 <<< "${line}"
    echo ""
    echo "########## [${NAME}] dtype=${DT} N=${N} padTail=${PAD} hasL1=${HASL1} l1=${L1} ##########"
    python3 ../scripts/gen_data.py "${DT}" "${N}" "${L1}" >/dev/null 2>&1 || die "gen_data.py 失败 (${NAME})"

    H1="$(run_once run1)"
    H2="$(run_once run2)"
    echo "    run1 sha256(var/accum/linear): ${H1}"
    echo "    run2 sha256(var/accum/linear): ${H2}"
    if [ "${H1}" = "${H2}" ] && [ -n "${H1}" ]; then
        echo ">>> [${NAME}] PASS (bit-identical)"
        PASS_CNT=$((PASS_CNT + 1))
    else
        echo ">>> [${NAME}] FAIL (outputs differ across runs)"
        FAIL_CNT=$((FAIL_CNT + 1))
        FAILED_NAMES+=("${NAME}")
    fi
done

echo ""
echo "========================================"
echo "ApplyFtrl ST 确定性（bit-wise）NPU 结果"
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
