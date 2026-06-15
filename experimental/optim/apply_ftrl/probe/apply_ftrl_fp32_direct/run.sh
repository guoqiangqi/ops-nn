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
# ApplyFtrl fp32 直算穿刺 — NPU Kernel 直调一键运行
#   编译 -> 真实 NPU 运行主线 kernel ApplyFtrl<float,PAD_TAIL,HAS_L1=1> -> 三输出精度比对。
#   直接运行主线 op_kernel/apply_ftrl.h（与正式构建同一份 kernel 计算源码）。
#
# 验证目标（fp32 直算）：
#   - fp32 ReinterpretCast 直算（无独立 fp32 源 buffer）+ 双缓冲；
#   - 两级尾块对齐（fp32 DMA 块 = 8 元素/32B；nComp 64 元素/256B 缺口 Duplicate 填充）；
#   - UB 预算 ubFactor=2048 -> 81×2048 + 8KB Select tmp = 170KB <= 184KB；
#   - 三输出 var/accum/linear 满足 fp32 社区标准（MERE<2⁻¹³，MARE<10×2⁻¹³）。
#
# 用法:
#   bash run.sh              # 完整流程（含编译）
#   bash run.sh --skip-build # 复用已有产物
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_BIN="apply_ftrl_probe"

# 用例矩阵: name N padTail l1
#   padTail=0 -> 实例 fp32_p0_l1（对齐路径）；padTail=1 -> 实例 fp32_p1_l1（尾块路径）。
#   N % 8 != 0 -> 全局尾核 DataCopyPad rightPad>0；N % 64 != 0 -> nComp 缺口 Duplicate。
CASES=(
    "C01_aligned_512_l1      512     0 0.01"
    "C02_full_tile_2048_l1   2048    0 0.01"
    "C03_budget_81920_l1     81920   0 0.01"
    "C04_tail_4097_l1        4097    1 0.01"
    "C05_tail_12345_l1       12345   1 0.005"
    "C06_l1zero_fastpath     4097    1 0.0"
    "C07_small_tail_257      257     1 0.01"
    "C08_multi_tile_200003   200003  1 0.01"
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
    echo "=== [2/3] 编译（主线 kernel via ASC, dav-2201, fp32 实例化） ==="
    rm -rf build
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j8 || die "make 编译失败"
    cd ..
fi

cd build
echo "=== [3/3] 逐用例: 真实 NPU 运行 + 三输出精度比对 ==="
PASS_CNT=0
FAIL_CNT=0
FAILED_NAMES=()
for line in "${CASES[@]}"; do
    read -r NAME N PAD L1 <<< "${line}"
    echo ""
    echo "########## [${NAME}] N=${N} padTail=${PAD} l1=${L1} ##########"
    python3 ../scripts/gen_data.py "${N}" "${L1}" || die "gen_data.py 失败 (${NAME})"

    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${N}" "${PAD}" || die "Kernel 运行失败 (${NAME})"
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
echo "ApplyFtrl fp32 直算穿刺结果"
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
