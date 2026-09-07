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
# probe_geir_dyn Part 2 —— 显式 InferShape/InferDataType 校验（动态 vs 静态一致性矩阵）
#
# 流程: 编译 -> 8 场景 x {const, dynamic} 各独立进程执行（GEInitialize 单次约束）
#       -> 动态/静态输出逐字节一致性（md5） -> 汇总矩阵 reports/explicit_shape_matrix.md
# ----------------------------------------------------------------------------

set -o pipefail

PROBE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OP_DIR="$(cd "$PROBE_DIR/../.." && pwd)"          # ops-nn/norm/lp_norm_reduce
SRC="$PROBE_DIR/src/test_geir_lp_norm_reduce_dyn.cpp"
BUILD_DIR="$PROBE_DIR/build"
REPORT_DIR="$PROBE_DIR/reports"
mkdir -p "$BUILD_DIR" "$REPORT_DIR/explicit_logs"

# ---- 环境（迭代一固化脚本：清旧 CANN 路径 + custom 通道 staging）----
source "$OP_DIR/tmp/ttk_env_vendor.sh"

ARCH="$(uname -m)-linux"
CANN_INC="$ASCEND_HOME_PATH/$ARCH/include"
CANN_LIB="$ASCEND_HOME_PATH/$ARCH/lib64"
BIN="$BUILD_DIR/test_geir_lp_norm_reduce_dyn"

SCENARIOS=(
    "0 axes_empty_keep0_2d"
    "1 axes_empty_keep1_2d"
    "2 axes_neg1_keep0_2d"
    "3 axes_neg1_keep1_2d"
    "4 axes_pos1_keep0_2d"
    "5 axes_pos1_keep1_2d"
    "6 axes0_keep1_3d"
    "7 axes_empty_keep0_3d"
)

# ==================== [1/3] 编译 ====================
echo "=================================================================="
echo "[build] g++ test_geir_lp_norm_reduce_dyn"
echo "=================================================================="
g++ -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI=0 \
    "$SRC" \
    -I"$CANN_INC" \
    -I"$CANN_INC/graph" \
    -I"$CANN_INC/ge" \
    -I"$CANN_INC/external" \
    -I"$ASCEND_OPP_PATH/built-in/op_proto/inc" \
    -I"$ASCEND_OPP_PATH/built-in/op_graph/inc" \
    -L"$CANN_LIB" -L"$CANN_LIB/stub" \
    -lgraph -lge_runner -lgraph_base -lge_compiler \
    -o "$BIN" 2>&1 | tee "$REPORT_DIR/explicit_build.log"
RC=${PIPESTATUS[0]}
if [[ $RC -ne 0 ]]; then
    echo "[build] FAILED rc=$RC (see $REPORT_DIR/explicit_build.log)"
    exit 1
fi
echo "[build] OK -> $BIN"

# ==================== [2/3] 执行 8 场景 x 2 模式 ====================
# 每次执行独立进程（GEInitialize 单次约束）+ timeout 防编译卡死（geir-testing-guide 运行约束）
echo ""
echo "=================================================================="
echo "[run] 8 scenarios x {const, dynamic} = 16 processes (NPU 0)"
echo "=================================================================="
declare -A PASS_MAP
for entry in "${SCENARIOS[@]}"; do
    sid="${entry%% *}"
    sname="${entry#* }"
    for mode in const dynamic; do
        log="$REPORT_DIR/explicit_logs/s${sid}_${mode}.log"
        timeout 600 "$BIN" "$mode" "$sid" "$BUILD_DIR/out_${mode}_s${sid}.bin" \
            >"$log" 2>&1
        rc=$?
        if [[ $rc -eq 0 ]] && grep -q "result=PASS" "$log"; then
            PASS_MAP["s${sid}_${mode}"]="PASS"
        else
            PASS_MAP["s${sid}_${mode}"]="FAIL(rc=$rc)"
        fi
        printf "  s%s %-20s %-8s -> %s\n" "$sid" "$sname" "$mode" "${PASS_MAP[s${sid}_${mode}]}"
    done
done

# ==================== [3/3] 动态 vs 静态一致性矩阵 ====================
echo ""
echo "=================================================================="
echo "[matrix] dynamic-vs-static consistency"
echo "=================================================================="
MATRIX_MD="$REPORT_DIR/explicit_shape_matrix.md"
{
    echo "# probe_geir_dyn Part 2 —— 动态 vs 静态推导一致性矩阵"
    echo ""
    echo "执行方式：8 场景 x {const(静态 desc), dynamic(desc 全 -1 + ge.compile_dynamic_mode=1)}，"
    echo "每场景每模式独立进程（GEInitialize 单次约束），Ascend950PR NPU 0 真机。"
    echo ""
    echo "| # | 场景 | x.shape | axes | keepdim | 期望 y.shape | static | dynamic | dtype(static/dynamic) | shape(static/dynamic) | 精度 | 动静字节一致 |"
    echo "|---|------|---------|------|---------|--------------|--------|---------|----------------------|----------------------|------|--------------|"
} > "$MATRIX_MD"

ALL_PASS=1
for entry in "${SCENARIOS[@]}"; do
    sid="${entry%% *}"
    sname="${entry#* }"
    # 从 const 日志提取 scenario 行（含 x/axes/keepdim/expect_y，单一事实源为程序场景表）
    hdr=$(grep -m1 "^\[PROBE-GEIR\] scenario=" "$REPORT_DIR/explicit_logs/s${sid}_const.log" 2>/dev/null)
    xshape=$(echo "$hdr" | grep -oE "x=\[[^]]*\]" | head -1 | sed 's/^x=//')
    axes=$(echo "$hdr" | grep -oE "axes=\[[^]]*\]" | head -1 | sed 's/^axes=//')
    keepdim=$(echo "$hdr" | grep -oE "keepdim=[a-z]+" | head -1 | sed 's/^keepdim=//')
    expect=$(echo "$hdr" | grep -oE "expect_y=\[[^]]*\]" | head -1 | sed 's/^expect_y=//')

    stat_st="${PASS_MAP[s${sid}_const]}"
    stat_dy="${PASS_MAP[s${sid}_dynamic]}"
    # dtype/shape/精度行（取 result=PASS 前的汇总行；失败时取 FAIL 行）
    for mode in const dynamic; do
        log="$REPORT_DIR/explicit_logs/s${sid}_${mode}.log"
        d=$(grep -m1 "out_dtype=" "$log" | grep -oE "out_dtype=[^ ]*" | sed 's/^out_dtype=//')
        [[ -z "$d" ]] && d=$(grep -m1 "check=InferDataType" "$log" | grep -oE "dtype=[^ ]*" | sed 's/^dtype=//')
        sp=$(grep -m1 "out_shape=" "$log" | grep -oE "out_shape=[^ ]*" | sed 's/^out_shape=//')
        [[ -z "$sp" ]] && sp=$(grep -m1 "check=InferShape" "$log" | grep -oE "shape=[^ ]*" | sed 's/^shape=//')
        pr=$(grep -m1 "precision matched=" "$log" | grep -oE "matched=[0-9]+/[0-9]+")
        if [[ "$mode" == "const" ]]; then
            d_st="$d"; sp_st="$sp"; pr_st="${pr:-N/A}"
        else
            d_dy="$d"; sp_dy="$sp"; pr_dy="${pr:-N/A}"
        fi
    done
    # 动静输出逐字节一致性（同输入同 kernel，确定性归约应逐位一致）
    byte_eq="N/A"
    if [[ -f "$BUILD_DIR/out_const_s${sid}.bin" && -f "$BUILD_DIR/out_dynamic_s${sid}.bin" ]]; then
        if cmp -s "$BUILD_DIR/out_const_s${sid}.bin" "$BUILD_DIR/out_dynamic_s${sid}.bin"; then
            byte_eq="✅ bitwise"
        else
            byte_eq="❌ DIFF"
        fi
    fi
    [[ "$stat_st" != PASS || "$stat_dy" != PASS ]] && ALL_PASS=0
    echo "| s${sid} | ${sname} | ${xshape:-?} | ${axes:-?} | ${keepdim:-?} | ${expect:-?} | ${stat_st} | ${stat_dy} | ${d_st:-?} / ${d_dy:-?} | ${sp_st:-?} / ${sp_dy:-?} | ${pr_st:-?} / ${pr_dy:-?} | ${byte_eq} |" >> "$MATRIX_MD"
done

{
    echo ""
    echo "**矩阵结论**: $([[ $ALL_PASS -eq 1 ]] && echo '✅ 全部场景动态图推导与静态一致（InferShape/InferDataType 看护通过）' || echo '❌ 存在失败场景，见 explicit_logs/')"
    echo ""
    echo "PASS 判定（每场景每模式 6 项）: GEInitialize / AddGraph / RunGraph / 输出数量 / dtype(DT_FLOAT16) / shape(期望)，"
    echo "另加 FP16 atol=rtol=1e-3 精度比对；动静字节一致为加分看护项（确定性归约，同输入应逐位一致）。"
} >> "$MATRIX_MD"

cat "$MATRIX_MD"
echo ""
echo "[matrix] written -> $MATRIX_MD"
exit $((1 - ALL_PASS))
