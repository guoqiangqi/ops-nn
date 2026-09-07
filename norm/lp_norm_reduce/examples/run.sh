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
# lp_norm_reduce GEIR 样例一键编译运行（本算子仅 GEIR 图模式，无 aclnn 样例）
# 环境：同进程 source vendor 通道（tmp/ttk_env_vendor.sh，含 CANN 指定与旧路径 purge）
set -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_DIR="$(cd "$HERE/.." && pwd)"

source "$OP_DIR/tmp/ttk_env_vendor.sh"

ARCH="$(uname -m)-linux"
CANN_INC="$ASCEND_HOME_PATH/$ARCH/include"
CANN_LIB="$ASCEND_HOME_PATH/$ARCH/lib64"
mkdir -p "$HERE/build"

build_one() {
    local src="$1" out="$2"
    g++ -std=c++17 -O2 -D_GLIBCXX_USE_CXX11_ABI=0 "$src" \
        -I"$CANN_INC" -I"$CANN_INC/graph" -I"$CANN_INC/ge" -I"$CANN_INC/external" \
        -I"$ASCEND_OPP_PATH/built-in/op_proto/inc" -I"$ASCEND_OPP_PATH/built-in/op_graph/inc" \
        -L"$CANN_LIB" -L"$CANN_LIB/stub" \
        -lgraph -lge_runner -lgraph_base -lge_compiler \
        -o "$HERE/build/$out" 2> >(grep -v "pragma message" >&2)
}

echo "== [1/2] build =="
build_one "$HERE/test_geir_lp_norm_reduce.cpp" test_geir_lp_norm_reduce || { echo "build FAILED"; exit 1; }
echo "   build/test_geir_lp_norm_reduce OK"

echo "== [2/2] run（static + dynamic 各 5 场景）==="
FAIL=0
for m in static dynamic; do
    for s in 0 1 2 3 4; do
        out=$(timeout 600 "$HERE/build/test_geir_lp_norm_reduce" "$m" "$s" 2>&1 | grep -E "result=" | tail -1)
        echo "$out"
        echo "$out" | grep -q "result=PASS" || FAIL=1
    done
done
[ $FAIL -eq 0 ] && echo "== ALL 10 SCENARIOS PASS ==" || { echo "== SOME FAILED =="; exit 1; }
