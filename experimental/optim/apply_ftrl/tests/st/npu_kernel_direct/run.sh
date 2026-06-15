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
# ApplyFtrl ST — NPU Kernel 直调一键运行（编译 -> 真实 NPU 运行主线 kernel -> 三输出精度比对）
#
# 迭代二汇合验证：多 dtype（fp16/fp32/bf16）× 主线 TilingKey 组合（PAD_TAIL∈{0,1}, HAS_L1∈{0,1}）
# + 已验证分支（HAS_L1=0 编译期快路、l1==0 运行期快路、空 Tensor、对齐/非对齐尾块/满核/多 tile）。
# 直接运行主线 op_kernel/apply_ftrl.h 的 NsApplyFtrl::ApplyFtrl<T,PAD_TAIL,HAS_L1>（与正式构建
# 同一份 kernel 计算源码），T ∈ {half, float, bfloat16_t}。
#
# 用法:
#   bash run.sh                 # 全 dtype 完整流程（含编译）
#   bash run.sh --skip-build    # 复用已有产物
#   bash run.sh --dtype fp32    # 仅跑某个 dtype（fp16|fp32|bf16）
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_BIN="apply_ftrl_st"

# 用例矩阵: name dtype N padTail hasL1 l1
#   (N % alignElems != 0 -> 非 256B 对齐 -> 尾块路径; align fp16/bf16=128, fp32=64)
#   每 dtype 8 例：对齐主路径 / 对齐多核 / 非对齐尾块 / 满核尾块 / l1==0 运行快路 /
#                  HAS_L1=0 编译快路+尾块 / 小规模尾块 / 空 Tensor。
CASES=(
    # --- fp16（迭代一已验，迭代二回归） ---
    "F01_fp16_aligned_l1        fp16  256    0 1 0.01"
    "F02_fp16_aligned_1024_l1   fp16  1024   0 1 0.01"
    "F03_fp16_tail_4097_l1      fp16  4097   1 1 0.01"
    "F04_fp16_tail_12716_l1     fp16  12716  1 1 0.005"
    "F05_fp16_l1zero_fastpath   fp16  1024   0 1 0.0"
    "F06_fp16_hasl1_0_compile   fp16  4097   1 0 0.0"
    "F07_fp16_small_tail_257    fp16  257    1 1 0.01"
    "F08_fp16_empty_tensor      fp16  0      0 1 0.01"
    # --- fp32（IS_FLOAT 直算 ReinterpretCast；DMA 块=8 元素） ---
    "S01_fp32_aligned_l1        fp32  256    0 1 0.01"
    "S02_fp32_aligned_1024_l1   fp32  1024   0 1 0.01"
    "S03_fp32_tail_4097_l1      fp32  4097   1 1 0.01"
    "S04_fp32_tail_12716_l1     fp32  12716  1 1 0.005"
    "S05_fp32_l1zero_fastpath   fp32  1024   0 1 0.0"
    "S06_fp32_hasl1_0_compile   fp32  4097   1 0 0.0"
    "S07_fp32_small_tail_257    fp32  257    1 1 0.01"
    "S08_fp32_empty_tensor      fp32  0      0 1 0.01"
    # --- bf16（标量借道 Cast；DMA 块=16 元素） ---
    "B01_bf16_aligned_l1        bf16  256    0 1 0.01"
    "B02_bf16_aligned_1024_l1   bf16  1024   0 1 0.01"
    "B03_bf16_tail_4097_l1      bf16  4097   1 1 0.01"
    "B04_bf16_tail_12716_l1     bf16  12716  1 1 0.005"
    "B05_bf16_l1zero_fastpath   bf16  1024   0 1 0.0"
    "B06_bf16_hasl1_0_compile   bf16  4097   1 0 0.0"
    "B07_bf16_small_tail_257    bf16  257    1 1 0.01"
    "B08_bf16_empty_tensor      bf16  0      0 1 0.01"
)

SKIP_BUILD=0
ONLY_DTYPE=""
while [ $# -gt 0 ]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1 ;;
        --dtype) shift; ONLY_DTYPE="${1:-}" ;;
    esac
    shift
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
    echo "=== [2/3] 编译（主线 kernel via ASC, dav-2201；fp16/fp32/bf16 共 12 模板实例） ==="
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
    read -r NAME DT N PAD HASL1 L1 <<< "${line}"
    if [ -n "${ONLY_DTYPE}" ] && [ "${DT}" != "${ONLY_DTYPE}" ]; then
        continue
    fi
    echo ""
    echo "########## [${NAME}] dtype=${DT} N=${N} padTail=${PAD} hasL1=${HASL1} l1=${L1} ##########"
    python3 ../scripts/gen_data.py "${DT}" "${N}" "${L1}" || die "gen_data.py 失败 (${NAME})"

    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${DT}" "${N}" "${PAD}" "${HASL1}" || die "Kernel 运行失败 (${NAME})"
    for f in var_out accum_out linear_out; do
        [ -f "output/${f}.bin" ] || die "运行后 output/${f}.bin 不存在 (${NAME})"
    done

    if python3 ../scripts/verify_result.py "${DT}"; then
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
echo "ApplyFtrl ST NPU Kernel 直调结果（多 dtype）"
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
