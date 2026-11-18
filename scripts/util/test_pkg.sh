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

set -u
OP=${1:-}; EX=${2:-}; TO=${3:-600}
[ -z "$OP" ] || [ -z "$EX" ] && { echo "usage: test_pkg.sh <op> <example.cpp> [timeout]" >&2; exit 2; }
C=${CANN_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0}}
ROOT=${SELFONLY_ROOT:-${PWD}/selfonly_work}
V=$(ls -d $ROOT/selfonly/$OP/install/vendors/* 2>/dev/null | head -1)
W=$ROOT/verify/$OP
mkdir -p $W
[ -z "$V" ] && { echo "NO_INSTALL $OP"; exit 2; }
g++ -std=c++17 "$EX" -o $W/test_bin \
  -I$C/include -I$C/include/aclnnop -I$V/op_api/include \
  -L$V/op_api/lib -L$C/lib64 -lcust_opapi -lopapi_nn -lnnopbase -lascendcl -lruntime -lunified_dlog -lpthread \
  > $W/compile.log 2>&1
rc=$?
echo "compile rc=$rc"
[ $rc -ne 0 ] && { tail -5 $W/compile.log; exit 3; }
env ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
    ASCEND_CUSTOM_OPP_PATH="$V" LD_LIBRARY_PATH="$V/op_api/lib:${LD_LIBRARY_PATH:-}" \
    timeout $TO $W/test_bin > $W/run.log 2>&1
echo "run rc=$?"
echo "--- kernels ---"
grep -a "Available bin for op" $W/run.log | sed "s/.*Available bin for op /  /" | sed "s/\. Key is.*//" | sort -u | head -6
echo "--- results ---"
grep -a -E "^result\[[0-9]\]|^result\[[0-9]+\]" $W/run.log | head -5
echo "--- errors ---"
grep -a -iE "failed|ERROR:" $W/run.log | tail -4
