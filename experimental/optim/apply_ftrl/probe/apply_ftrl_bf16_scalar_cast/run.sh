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
# ApplyFtrl 穿刺 BF16 标量借道 Cast — 一键运行（编译 -> 真实 NPU 运行主线 kernel -> 三输出比对）
#
# 以 dtype=bfloat16_t 实例化主线 op_kernel/apply_ftrl.h 的 NsApplyFtrl::ApplyFtrl<bfloat16_t,
# PAD_TAIL,HAS_L1>（与正式构建同一份 kernel 计算源码），覆盖对齐 + 非对齐尾块。穿刺目标
# （DESIGN §3.5）：lr/l1/l2/lr_power 标量经 LocalTensor + Vector Cast 借道 bf16->fp32（规避
# bisheng "not support bf16 scalar cast"），张量入口/末尾 Cast，bf16 容差 2^-7≈7.81e-3。
#
# 用法:
#   bash run.sh              # 完整流程（含编译）
#   bash run.sh --skip-build # 复用已有产物
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_BIN="apply_ftrl_bf16"

# 用例矩阵: name N padTail hasL1 l1
#   (N % 128 != 0 -> 非 256B(bf16,2B) 对齐 -> 尾块路径; 128 = 256B / 2B)
CASES=(
    "C01_aligned_256_l1     256    0 1 0.01"
    "C02_aligned_1024_l1    1024   0 1 0.01"
    "C03_tail_4097_l1       4097   1 1 0.01"
    "C04_tail_12716_l1      12716  1 1 0.005"
    "C05_l1zero_fastpath    1024   0 1 0.0"
    "C06_hasl1_0_compile    4097   1 0 0.0"
    "C07_small_tail_257     257    1 1 0.01"
    "C08_tail_33_minimal    33     1 1 0.01"
    "C09_empty_tensor       0      0 1 0.01"
)

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/3] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || source /usr/local/Ascend/cann-9.0.0/set_env.sh
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source set_env.sh"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_BIN}" ] || die "--skip-build 指定但 build/${OP_BIN} 不存在"
    echo "=== [2/3] 跳过编译 ==="
else
    echo "=== [2/3] 编译（主线 kernel via ASC, dav-2201, dtype=bf16） ==="
    rm -rf build
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j8 || die "make 编译失败"
    cd ..
fi

cd build
echo "=== [3/3] 逐用例: 真实 NPU 运行 + 三输出精度比对（bf16 容差） ==="
PASS_CNT=0
FAIL_CNT=0
FAILED_NAMES=()
for line in "${CASES[@]}"; do
    read -r NAME N PAD HASL1 L1 <<< "${line}"
    echo ""
    echo "########## [${NAME}] N=${N} padTail=${PAD} hasL1=${HASL1} l1=${L1} ##########"
    python3 ../scripts/gen_data.py "${N}" "${L1}" || die "gen_data.py 失败 (${NAME})"

    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${N}" "${PAD}" "${HASL1}" || die "Kernel 运行失败 (${NAME})"
    for f in var_out accum_out linear_out; do
        [ -f "output/${f}.bin" ] || die "运行后 output/${f}.bin 不存在 (${NAME})"
    done

    if python3 ../scripts/verify_result.py; then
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
echo "ApplyFtrl 穿刺 BF16 标量借道 Cast 结果"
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
