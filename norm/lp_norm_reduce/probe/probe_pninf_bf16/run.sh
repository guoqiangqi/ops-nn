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
# lp_norm_reduce P_NINF × bfloat16 Kernel 直调穿刺 一键脚本
# 编译（-j16 上限）→ 生成测试数据 → NPU 运行（含空 Tensor ±inf 检查单元验证）
# → golden 对比（BF16 atol=rtol=5e-3）+ 空输入语义断言
#
# 用法：
#   bash run.sh               # 完整流程（含编译）
#   bash run.sh --skip-build  # 复用已有编译产物
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/5] 设置 CANN 环境 ==="
# 强制使用任务指定 CANN（环境变量可能残留指向系统默认 cann-9.1.0，
# 其 atvoss 头版本不同——ReduceSch 模板签名不含 batchInvariant，编译必失败）
source /workspace/cannbot-debug/LpNormReduce/Ascend/cann/set_env.sh || die "set_env.sh 执行失败"
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -x "build/lp_norm_reduce_pninf_probe" ] || die "--skip-build 指定但 build/lp_norm_reduce_pninf_probe 不存在"
    echo "=== [2/5] 跳过编译（复用已有产物）==="
else
    echo "=== [2/5] 编译（make -j16）==="
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi

echo "=== [3/5] 生成测试数据（bf16 raw bin）==="
mkdir -p build/input build/output
( cd build && python3 ../scripts/gen_data.py ) || die "gen_data.py 执行失败"

echo "=== [4/5] NPU 运行 Kernel（min 路径 + Empty pattern + ±inf 检查单元验证）==="
rm -f build/output/output_*.bin build/output/*.txt
( cd build && ./lp_norm_reduce_pninf_probe . 2>&1 | tee run.log ) || die "Kernel 运行失败（详见 build/run.log）"

echo "=== [5/5] 精度与语义验证（BF16 atol=rtol=5e-3，golden=numpy min|x|）==="
python3 scripts/verify_result.py build || die "精度验证失败"

echo "=== 完成 ==="
