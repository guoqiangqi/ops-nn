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
# apply_ftrl ST 执行脚本 — graph/kernel 直调（真机 Ascend950PR / arch35）
# ----------------------------------------------------------------------------
#   Route: DESIGN v1.1 — ApplyFtrl A5 基线无 op_api/aclnn（git 确认），验证/调用改为
#   graph 图模式 / kernel 直调，复用 probe/probe_full_chain 直调范式。
#
#   流程: 编译（--npu-arch=dav-3510）→ [for case × dtype] gen_data → NPU 运行 → verify
#         三路原地回写（var/accum/linear）全部通过方判该 (case,dtype) PASS。
#   容差 (spec numerical_tolerance, max_relative): bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4
#
#   用法:
#     bash run.sh                # 完整流程（编译 + NPU 运行 + 全 case × dtype 校验）
#     bash run.sh --skip-build   # 跳过编译，复用已有产物
#     bash run.sh --case STD8    # 仅运行单个 case（3 dtype）
#     bash run.sh --dtype fp32   # 仅运行单个 dtype（全 case）
#
#   退出码: 0 全部通过 / 1 任一 (case,dtype) 失败
# ============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

OP_NAME="apply_ftrl_direct"

# All required cases (L0 core + boundary + extreme). Order mirrors scripts/cases.py.
ALL_CASES=(STD8 RANK0 EMPTY EQ_L1 SIGN0 LR0 ACCUM0 GRAD_NAN GRAD_INF ALL_ZERO MASK_ALL_TRUE MASK_ALL_FALSE)
# Empty tensor has no writeback to compare -> harness returns_empty structural pass (no verify).
EMPTY_CASES=(EMPTY)
ALL_DTYPES=(fp32 fp16 bf16)

SKIP_BUILD=0
ONE_CASE=""
ONE_DTYPE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1; shift ;;
        --case)       ONE_CASE="$2"; shift 2 ;;
        --dtype)      ONE_DTYPE="$2"; shift 2 ;;
        --help|-h)
            grep -E '^#( |=|$)' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "未知参数: $1"; exit 1 ;;
    esac
done

CASES=("${ALL_CASES[@]}")
DTYPES=("${ALL_DTYPES[@]}")
[ -n "$ONE_CASE" ]  && CASES=("$ONE_CASE")
[ -n "$ONE_DTYPE" ] && DTYPES=("$ONE_DTYPE")

die() { echo "ERROR: $*" >&2; exit 1; }

is_empty_case() {
    local c="$1"
    for e in "${EMPTY_CASES[@]}"; do [ "$c" = "$e" ] && return 0; done
    return 1
}

echo "=== [1/3] 设置 CANN 环境 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先配置 CANN 环境"
source "${ASCEND_HOME_PATH}/set_env.sh" || die "set_env.sh 执行失败"

if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/${OP_NAME}" ] || die "--skip-build 指定但 build/${OP_NAME} 不存在，请先完整编译"
    echo "=== [2/3] 跳过编译（复用已有产物）==="
else
    echo "=== [2/3] 编译（--npu-arch=dav-3510, Ascend950PR / arch35）==="
    mkdir -p build
    ( cd build && cmake .. && make -j4 ) || die "编译失败"
fi

cd build

echo ""
echo "=== [3/3] ST 用例执行（真机 NPU）==="
echo "    容差(max_relative): bf16 7.8e-3 / fp16 9.8e-4 / fp32 1.3e-4"
echo "    cases: ${CASES[*]}"
echo "    dtypes: ${DTYPES[*]}"
echo ""

TOTAL=0
PASSED=0
FAILED_LIST=()

for c in "${CASES[@]}"; do
    for dt in "${DTYPES[@]}"; do
        TOTAL=$((TOTAL+1))
        echo "---------- case=${c} dtype=${dt} ----------"
        rm -f output/var_out.bin output/accum_out.bin output/linear_out.bin

        if ! python3 ../scripts/gen_data.py "${c}" "${dt}"; then
            echo "[FAIL] ${c}/${dt}: gen_data 失败"; FAILED_LIST+=("${c}/${dt}"); continue
        fi
        if ! "./${OP_NAME}" "${dt}"; then
            echo "[FAIL] ${c}/${dt}: NPU 运行失败"; FAILED_LIST+=("${c}/${dt}"); continue
        fi

        # output bins must exist (guard against silent failure).
        miss=0
        for f in var_out accum_out linear_out; do
            [ -f "output/${f}.bin" ] || { echo "[FAIL] ${c}/${dt}: output/${f}.bin 缺失"; miss=1; }
        done
        if [ "$miss" -eq 1 ]; then FAILED_LIST+=("${c}/${dt}"); continue; fi

        if is_empty_case "${c}"; then
            # Empty tensor: 0-byte outputs written by harness -> structural returns_empty pass.
            sz=$(stat -c%s output/var_out.bin 2>/dev/null || echo -1)
            if [ "$sz" = "0" ]; then
                echo "[PASS] ${c}/${dt}: returns_empty (0-byte writeback)"
                PASSED=$((PASSED+1))
            else
                echo "[FAIL] ${c}/${dt}: empty case expected 0-byte output, got ${sz}"
                FAILED_LIST+=("${c}/${dt}")
            fi
            continue
        fi

        if python3 ../scripts/verify_result.py "${c}" "${dt}"; then
            echo "[PASS] ${c}/${dt}"
            PASSED=$((PASSED+1))
        else
            echo "[FAIL] ${c}/${dt}: 精度校验未通过"
            FAILED_LIST+=("${c}/${dt}")
        fi
        echo ""
    done
done

echo ""
echo "========================================================"
echo "ST 汇总: PASS ${PASSED} / ${TOTAL}"
if [ ${#FAILED_LIST[@]} -eq 0 ]; then
    echo "=== 完成：${PASSED}/${TOTAL} 全部通过（100%）==="
    echo "========================================================"
    exit 0
else
    echo "=== 失败用例 (${#FAILED_LIST[@]}): ${FAILED_LIST[*]} ==="
    echo "========================================================"
    exit 1
fi
