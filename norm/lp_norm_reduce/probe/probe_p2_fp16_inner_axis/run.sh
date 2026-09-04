#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ============================================================================
# lp_norm_reduce P2 × fp16 × 内层轴（负轴归一）Kernel 直调穿刺一键流程
# 编译（--aicore-only kernel + CXX host）→ 生成数据 → NPU 运行 → 精度验证
#
# 用法：
#   bash run.sh              # 完整流程（含编译）
#   bash run.sh --skip-build # 跳过编译复用产物
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CANN_ENV="/workspace/cannbot-debug/LpNormReduce/Ascend/cann/set_env.sh"

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/5] 设置 CANN 环境 ==="
[ -f "${CANN_ENV}" ] || die "CANN set_env.sh not found: ${CANN_ENV}"
source "${CANN_ENV}" || die "source set_env.sh failed"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/lp_norm_reduce_probe" ] || die "--skip-build 但 build/lp_norm_reduce_probe 不存在"
    [ -f "build/lp_norm_reduce_probe_kernel.aicore.o" ] || die "--skip-build 但 device binary 不存在"
    echo "=== [2/5] 跳过编译（复用已有产物）==="
else
    echo "=== [2/5] 编译（aicore-only kernel + CXX host，-j16 上限）==="
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi

echo "=== [3/5] 生成测试数据与 golden ==="
cd build
mkdir -p output
PROBE_DATA_DIR=. python3 ../scripts/gen_data.py || die "gen_data.py 失败"

echo "=== [4/5] NPU 运行 Kernel ==="
rm -f output/output_axis_neg.bin output/output_axis_pos.bin output/output_r100.bin
./lp_norm_reduce_probe . ./lp_norm_reduce_probe_kernel.aicore.o || die "kernel 运行失败"
for f in output/output_axis_neg.bin output/output_axis_pos.bin output/output_r100.bin; do
    [ -f "$f" ] || die "kernel 运行后 $f 不存在（静默失败）"
done

echo "=== [5/5] 精度验证（FP16 atol/rtol 1e-3 + 负轴归一等价）==="
PROBE_DATA_DIR=. python3 ../scripts/verify_result.py || die "精度验证失败"

echo "=== 穿刺完成：全部验证通过 ==="
exit 0
