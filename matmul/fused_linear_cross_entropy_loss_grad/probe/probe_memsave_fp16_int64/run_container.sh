#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# See LICENSE in the root of the software repository for the full text of the License.

# ============================================================================
# probe_memsave_fp16_int64 — 容器内构建+运行+验证（w30038782 / Ascend950PR_958b / CANN 9.0.1）
# 用法（容器内）：bash run_container.sh [build|run|all]
#   build —— 仅编译
#   run   —— 仅运行（需已编译 + 已生成数据）
#   all   —— 完整流程（默认）
# ============================================================================
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJ_DIR}"

MODE="${1:-all}"
die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [0] CANN 环境 ==="
source /usr/local/Ascend/ascend-toolkit/set_env.sh || die "set_env.sh failed"
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

if [ "${MODE}" = "build" ] || [ "${MODE}" = "all" ]; then
    echo "=== [1] 编译（dav-3510） ==="
    mkdir -p build
    cd build
    cmake .. || die "cmake failed"
    make -j8 || die "make failed"
    cd "${PROJ_DIR}"
fi

if [ "${MODE}" = "run" ] || [ "${MODE}" = "all" ]; then
    [ -f build/flceg_memsave_probe ] || die "build/flceg_memsave_probe 不存在，请先 build"
    echo "=== [2] case1 数据（正常 shape：BT=128 V=256 H=128） ==="
    cd build
    python3 ../scripts/gen_data.py ../case1 128 256 128 1001 || die "gen case1 failed"
    echo "=== [3] case1 运行（NPU） ==="
    ./flceg_memsave_probe ../case1 || die "case1 kernel run failed"
    echo "=== [4] case2 数据（BT=13 位图尾块：V=128 H=64） ==="
    python3 ../scripts/gen_data.py ../case2 13 128 64 1002 || die "gen case2 failed"
    echo "=== [5] case2 运行（NPU） ==="
    ./flceg_memsave_probe ../case2 || die "case2 kernel run failed"
    echo "=== [6] 精度验证 ==="
    python3 ../scripts/verify_result.py ../case1 ../case2 || die "精度验证失败"
    cd "${PROJ_DIR}"
fi

echo "=== run_container.sh done ==="
