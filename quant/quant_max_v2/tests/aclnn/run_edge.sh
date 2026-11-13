#!/bin/bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# aclnnQuantMaxV2 边界用例：编译并运行 tests/aclnn/test_quant_max_v2_edge.cpp。
# 用法：bash run_edge.sh <vendor-install-root> [cann-root]
#   vendor-install-root 形如 /data2/.../gqmv2-vendors-deep（其下有 vendors/custom_nn）
set -u
VENDOR_ROOT=${1:?usage: run_edge.sh <vendor-install-root> [cann-root]}
VENDOR=$VENDOR_ROOT/vendors/custom_nn
CANN=${2:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}
SRC=$(dirname "$(realpath "$0")")/test_quant_max_v2_edge.cpp
OUT=${OUT_DIR:-/tmp}/qmv2_edge
mkdir -p "$OUT"

g++ -std=c++17 -O2 -o "$OUT/test_edge" "$SRC" \
    -I"$VENDOR/op_api/include" \
    -I"$CANN/include" \
    -L"$VENDOR/op_api/lib" -lcust_opapi \
    -L"$CANN/lib64" -lascendcl -lnnopbase -lpthread

LD_LIBRARY_PATH="$VENDOR/op_api/lib:$CANN/lib64:${LD_LIBRARY_PATH:-}" "$OUT/test_edge"
