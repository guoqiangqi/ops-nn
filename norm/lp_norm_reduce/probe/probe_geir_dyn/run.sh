#!/bin/bash
# ----------------------------------------------------------------------------
# probe_geir_dyn run script — GEIR 动态图 InferShape/InferDataType 看护（迭代二穿刺5）
#
# 用法:
#   bash run.sh              # 全量执行（静态 + 动态双腿 + 显式 shape 校验）
#   bash run.sh --ttk-only   # 只跑 TTK geir 双腿
#   bash run.sh --explicit-only  # 只跑显式 shape/dtype 校验程序
# ----------------------------------------------------------------------------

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

set -o pipefail

PROBE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_DIR="$(cd "$PROBE_DIR/../.." && pwd)"          # ops-nn/norm/lp_norm_reduce
TTK_DIR="$(cd "$OP_DIR/../../../ops-test-kit" && pwd)"
CSV="$PROBE_DIR/cases/probe_geir_dyn_lp_norm_reduce.csv"
GOLDEN="$OP_DIR/tests/assets/golden.py"
REPORT_DIR="$PROBE_DIR/reports"
mkdir -p "$REPORT_DIR"

# ---- 环境（迭代一固化脚本：清旧 CANN 路径 + custom 通道 staging）----
source "$OP_DIR/tmp/ttk_env_vendor.sh"

MODE="all"
[[ "${1:-}" == "--ttk-only" ]] && MODE="ttk"
[[ "${1:-}" == "--explicit-only" ]] && MODE="explicit"

FAIL=0

# ==============================================================================
# Part 1: TTK geir 双腿（const=静态图 + dynamic=动态图 desc 全 -1）
#   - 同一用例同一输入，两腿分别构图执行，cst_precision / dyn_precision 分列出参
#   - 动态腿 = 算子自身 InferShape/InferDataType 的端到端看护点（AGENTS.md 踩坑 2）
# ==============================================================================
if [[ "$MODE" == "all" || "$MODE" == "ttk" ]]; then
    echo "=================================================================="
    echo "[Part 1] TTK geir: static(-c) + dynamic(-d) dual-leg, 8 cases"
    echo "=================================================================="
    cd "$TTK_DIR"
    timeout 3000 python3 -m ttk geir -i "$CSV" \
        --plugin "$GOLDEN" \
        -c=true -d=true \
        --pc=1 \
        -o "$REPORT_DIR/ttk_geir_dyn_result.csv" \
        2>&1 | tee "$REPORT_DIR/ttk_geir_dyn_run.log" | grep -E "PASS|FAIL|Test Summary|Total|precision_status|EXEC|ERROR" | tail -40
    RC=${PIPESTATUS[0]}
    if [[ $RC -ne 0 ]]; then
        echo "[Part 1] TTK geir run FAILED rc=$RC"
        FAIL=1
    fi
fi

# ==============================================================================
# Part 2: 显式 InferShape/InferDataType 校验（动态 vs 静态一致性矩阵）
#   TTK 通路只回传输出字节流（numel 隐式校验），显式 rank/dims 校验由本程序承担：
#   每场景独立进程（GEInitialize 单次约束），动态 desc(-1) 与静态 desc 分别构图，
#   直接断言 RunGraph 返回的 output TensorDesc shape/dtype 与期望一致。
# ==============================================================================
if [[ "$MODE" == "all" || "$MODE" == "explicit" ]]; then
    echo ""
    echo "=================================================================="
    echo "[Part 2] explicit dynamic-vs-static shape/dtype verification"
    echo "=================================================================="
    bash "$PROBE_DIR/scripts/run_explicit.sh"
    RC=$?
    if [[ $RC -ne 0 ]]; then
        echo "[Part 2] explicit verification FAILED rc=$RC"
        FAIL=1
    fi
fi

echo ""
echo "=================================================================="
if [[ $FAIL -eq 0 ]]; then
    echo "probe_geir_dyn: ALL PARTS DONE (check reports/ for details)"
else
    echo "probe_geir_dyn: SOME PARTS FAILED (check reports/ for details)"
fi
echo "=================================================================="
exit $FAIL
