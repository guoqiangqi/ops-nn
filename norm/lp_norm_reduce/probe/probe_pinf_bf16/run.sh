#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ============================================================================
# lp_norm_reduce P_INF × bf16 × axes=空（全轴归约）Kernel 直调穿刺一键流程
# 编译（--aicore-only kernel + CXX host，-j16 上限）→ 生成数据 → NPU 运行×2
# （确定性 bitwise 复现校验）→ 精度验证（BF16 atol=rtol=5e-3，期望 bitwise）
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

echo "=== [1/6] 设置 CANN 环境 ==="
[ -f "${CANN_ENV}" ] || die "CANN set_env.sh not found: ${CANN_ENV}"
source "${CANN_ENV}" || die "source set_env.sh failed"
# 强制使用任务指定 CANN（本机默认 ASCEND_HOME_PATH 指向系统 cann-9.1.0，
# 其 atvoss 头版本不同——ReduceSch 模板签名不含 batchInvariant，编译必失败）
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/lp_norm_reduce_probe" ] || die "--skip-build 但 build/lp_norm_reduce_probe 不存在"
    [ -f "build/lp_norm_reduce_probe_kernel.aicore.o" ] || die "--skip-build 但 device binary 不存在"
    echo "=== [2/6] 跳过编译（复用已有产物）==="
else
    echo "=== [2/6] 编译（aicore-only kernel + CXX host，-j16 上限）==="
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi

echo "=== [3/6] 生成测试数据与 golden ==="
cd build
mkdir -p output golden
PROBE_DATA_DIR=. python3 ../scripts/gen_data.py || die "gen_data.py 失败"

echo "=== [4/6] NPU 运行 Kernel（第 1 次）==="
rm -f output/output_*.bin
./lp_norm_reduce_probe . ./lp_norm_reduce_probe_kernel.aicore.o || die "kernel 运行失败（第 1 次）"
for f in output/output_basic.bin output/output_neg.bin output/output_mixed.bin output/output_zero.bin \
         output/output_scalar.bin output/output_3d.bin output/output_r8193.bin output/output_r10000.bin \
         output/output_r100k.bin; do
    [ -f "$f" ] || die "kernel 运行后 $f 不存在（静默失败）"
done

echo "=== [5/6] NPU 运行 Kernel（第 2 次，确定性 bitwise 复现校验）==="
md5sum output/output_*.bin | sort > /tmp/probe_pinf_bf16_run1.md5
./lp_norm_reduce_probe . ./lp_norm_reduce_probe_kernel.aicore.o || die "kernel 运行失败（第 2 次）"
md5sum output/output_*.bin | sort > /tmp/probe_pinf_bf16_run2.md5
if diff /tmp/probe_pinf_bf16_run1.md5 /tmp/probe_pinf_bf16_run2.md5 > /dev/null; then
    echo "determinism: 两次运行输出 bitwise 一致 ✓"
else
    die "determinism: 两次运行输出不一致（bitwise_reproducible 违反）"
fi

echo "=== [6/6] 精度验证（BF16 atol=rtol=5e-3，期望 bitwise）==="
PROBE_DATA_DIR=. python3 ../scripts/verify_result.py || die "精度验证失败"

echo "=== 穿刺完成：全部验证通过 ==="
exit 0
