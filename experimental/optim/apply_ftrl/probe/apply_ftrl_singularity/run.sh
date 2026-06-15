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
# ApplyFtrl 奇点穿刺一键运行（编译 -> 3 类极端输入 NPU 运行 -> NaN/Inf 位置比对）
#   TilingKey (FLOAT, PAD_TAIL=0, HAS_L1=1)
#
# 用法:
#   bash run.sh              # 完整流程（含编译）
#   bash run.sh --skip-build # 复用已有产物
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_BIN="apply_ftrl_probe"

# spec.yaml extreme_inputs 3 条（shape [8]）
CASES=(nan_grad accum0_pow lr0)
N=8

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/4] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source set_env.sh"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_BIN}" ] || die "--skip-build 指定但 build/${OP_BIN} 不存在"
    echo "=== [2/4] 跳过编译 ==="
else
    echo "=== [2/4] 编译 ==="
    rm -rf build
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j8 || die "make 编译失败"
    cd ..
fi

cd build
OVERALL=0
for C in "${CASES[@]}"; do
    echo ""
    echo "########## case=${C} (N=${N}) ##########"
    echo "=== [3/4] 生成测试数据 (${C}) ==="
    python3 ../scripts/gen_data.py "${C}" "${N}" || die "gen_data.py 失败 (${C})"

    echo "=== [4/4] NPU 运行 Kernel (${C}) ==="
    rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
    "./${OP_BIN}" "${N}" || die "Kernel 运行失败/崩溃 (${C})"
    for f in var_out accum_out linear_out; do
        [ -f "output/${f}.bin" ] || die "运行后 output/${f}.bin 不存在 (${C})"
    done

    echo "=== NaN/Inf 位置比对 (${C}) ==="
    if python3 ../scripts/verify_result.py "${C}"; then
        echo ">>> case=${C} PASS"
    else
        echo ">>> case=${C} FAIL"
        OVERALL=1
    fi
done

echo ""
if [ "${OVERALL}" -eq 0 ]; then
    echo "=== 全部奇点 case 验证通过（不崩溃 + NaN/Inf 位置/模式对齐） ==="
else
    echo "=== 存在失败 case ==="
fi
exit ${OVERALL}
