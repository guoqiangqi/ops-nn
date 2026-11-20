#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details when using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# ============================================================================
# probe_large_bt_precision — 容器内构建+运行+验证（w30038782 / Ascend950PR_958b / CANN 9.0.1）
# 用法（容器内）：bash run_container.sh [build|run|all]
#   build —— 仅编译
#   run   —— 仅运行（需已编译 + 已生成数据）
#   all   —— 完整流程（默认）
# case 矩阵（spec boundary 大 BT 用例 + 趋势对照档）：
#   case_bt2048 / case_bt4096（趋势对照）→ case_bt8192（spec boundary 主档：K=BT=8192 大 K 规约）
# ============================================================================
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJ_DIR}"

MODE="${1:-all}"
die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [0] CANN 环境 ==="
source /usr/local/Ascend/ascend-toolkit/set_env.sh || die "set_env.sh failed"
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

OP_BIN="probe_flceg_largebt"

if [ "${MODE}" = "build" ] || [ "${MODE}" = "all" ]; then
    echo "=== [1] 编译（dav-3510） ==="
    mkdir -p build
    cd build
    cmake .. || die "cmake failed"
    make -j8 || die "make failed"
    cd "${PROJ_DIR}"
fi

if [ "${MODE}" = "run" ] || [ "${MODE}" = "all" ]; then
    [ -f "build/${OP_BIN}" ] || die "build/${OP_BIN} 不存在，请先 build"
    FAILED=0

    # (caseDir, BT, V, H, seed) —— V=128/H=4 固定（spec boundary 大 BT 用例规格），BT 三档趋势
    run_case() {
        local dir="$1" bt="$2" v="$3" h="$4" seed="$5"
        echo ""
        echo "================ ${dir} (BT=${bt}, V=${v}, H=${h}) ================"
        mkdir -p "build/${dir}/input" "build/${dir}/output"
        echo "--- [1/3] gen data + FP64 golden ---"
        python3 scripts/gen_data.py "build/${dir}" "${bt}" "${v}" "${h}" "${seed}" || return 1
        echo "--- [2/3] run kernels on NPU (double-run for determinism) ---"
        (cd "build/${dir}" && "../${OP_BIN}") || return 1
        echo "--- [3/3] verify (fp16 tol: rtol=atol=2^-9, ratio>=0.99, max_abs<=0.1) ---"
        python3 scripts/verify_result.py "build/${dir}" || return 1
    }

    run_case case_bt2048 2048 128 4 3001 || FAILED=1
    run_case case_bt4096 4096 128 4 3002 || FAILED=1
    run_case case_bt8192 8192 128 4 3003 || FAILED=1

    echo ""
    echo "=== BT 趋势汇总（三档合并判定） ==="
    python3 scripts/verify_result.py build/case_bt2048 build/case_bt4096 build/case_bt8192 || FAILED=1

    if [ "${FAILED}" -ne 0 ]; then
        die "部分 case 失败（FAILED=${FAILED}）"
    fi
    echo "=== run_container.sh done (ALL PASS) ==="
fi
