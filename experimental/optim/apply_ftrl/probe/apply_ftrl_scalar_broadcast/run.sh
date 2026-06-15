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
# ApplyFtrl Kernel 直调穿刺3 一键运行 — scalar 0-D vs 1-D 广播
#   TilingKey (FLOAT16, PAD_TAIL=0, HAS_L1=1)
#
# 流程：编译 -> 对 {0-D, [1]} 两种标量形态 × 多个 64 对齐 shape NPU 运行 -> 三输出精度比对
#       -> 跨形态字节级比对（证明 0-D 与 [1] 输出完全一致，标量读取/广播形态无关）。
#
# 用法:
#   bash run.sh              # 完整流程（含编译）
#   bash run.sh --skip-build # 复用已有产物
# ============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_BIN="apply_ftrl_probe"

# 64(=256B/fp32) 对齐的元素数 -> PAD_TAIL=0 零尾块开销；覆盖单核小 shape 到多核大 shape。
SHAPES=(64 1024 4096 65536)
FORMS=(0d 1d)

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/5] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source set_env.sh"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_BIN}" ] || die "--skip-build 指定但 build/${OP_BIN} 不存在"
    echo "=== [2/5] 跳过编译 ==="
else
    echo "=== [2/5] 编译 ==="
    rm -rf build
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j8 || die "make 编译失败"
    cd ..
fi

cd build
mkdir -p saved
OVERALL=0

for FORM in "${FORMS[@]}"; do
    for N in "${SHAPES[@]}"; do
        echo ""
        echo "########## scalar_form=${FORM}  totalElements=${N} ##########"
        echo "=== [3/5] 生成测试数据 (form=${FORM}, N=${N}) ==="
        python3 ../scripts/gen_data.py "${N}" "${FORM}" || die "gen_data.py 失败 (form=${FORM}, N=${N})"

        # 标量 .bin 必须恰好 2 字节（1 fp16）——0-D 与 [1] 均如此。
        for s in lr l1 l2 lr_power; do
            sz=$(stat -c%s "input/${s}.bin")
            [ "${sz}" -eq 2 ] || die "input/${s}.bin 大小=${sz} != 2 (form=${FORM})"
        done

        echo "=== [4/5] NPU 运行 Kernel (form=${FORM}, N=${N}) ==="
        rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin
        "./${OP_BIN}" "${N}" || die "Kernel 运行失败 (form=${FORM}, N=${N})"
        for f in var_out accum_out linear_out; do
            [ -f "output/${f}.bin" ] || die "运行后 output/${f}.bin 不存在 (form=${FORM}, N=${N})"
        done

        echo "=== [5/5] 精度验证 (form=${FORM}, N=${N}) ==="
        if python3 ../scripts/verify_result.py; then
            echo ">>> form=${FORM} N=${N} PASS"
        else
            echo ">>> form=${FORM} N=${N} FAIL"
            OVERALL=1
        fi

        # 留存本次输出 + 标量，供跨形态字节比对。
        for f in var_out accum_out linear_out; do
            cp -f "output/${f}.bin" "saved/${FORM}_${N}_${f}.bin"
        done
        for s in lr l1 l2 lr_power; do
            cp -f "input/${s}.bin" "saved/${FORM}_${N}_${s}.bin"
        done
    done
done

echo ""
echo "########## 跨形态字节级比对：0-D vs [1] ##########"
for N in "${SHAPES[@]}"; do
    # 标量 .bin：0-D 与 [1] 应字节完全相同（GM 载荷一致）。
    for s in lr l1 l2 lr_power; do
        if cmp -s "saved/0d_${N}_${s}.bin" "saved/1d_${N}_${s}.bin"; then :; else
            echo "[FAIL] scalar ${s} bin differs between 0d/1d (N=${N})"; OVERALL=1
        fi
    done
    # 三输出：0-D 与 [1] 应 NPU 输出字节完全相同。
    for f in var_out accum_out linear_out; do
        if cmp -s "saved/0d_${N}_${f}.bin" "saved/1d_${N}_${f}.bin"; then
            echo "[OK]   N=${N} ${f}: 0d == 1d (byte-identical)"
        else
            echo "[FAIL] N=${N} ${f}: 0d != 1d"; OVERALL=1
        fi
    done
done

echo ""
if [ "${OVERALL}" -eq 0 ]; then
    echo "=== 全部形态/shape 验证通过 + 跨形态字节一致 ==="
else
    echo "=== 存在失败项 ==="
fi
exit ${OVERALL}
