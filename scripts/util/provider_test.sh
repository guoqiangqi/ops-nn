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
OP=${1:-}; EX=${2:-}
[ -z "$OP" ] || [ -z "$EX" ] && { echo "usage: provider_test.sh <op> <example.cpp>" >&2; exit 2; }
C=${CANN_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-9.3.0}}
ROOT=${SELFONLY_ROOT:-${PWD}/selfonly_work}
V=$(find $ROOT/selfonly/$OP/install/vendors -maxdepth 1 -mindepth 1 -type d 2>/dev/null | head -1)
[ -z "$V" ] && { echo "NO_PKG $OP"; exit 2; }
W=$ROOT/verify/$OP; mkdir -p $W
g++ -std=c++17 "$EX" -o $W/test_bin \
  -I$C/include -I$C/include/aclnnop -I$V/op_api/include \
  -L$V/op_api/lib -L$C/lib64 -L$C/x86_64-linux/lib64 \
  -lcust_opapi -lopapi_nn -lopapi_math -lnnopbase -lascendcl -lruntime -lunified_dlog -lpthread > $W/compile.log 2>&1
rc=$?
echo "[$OP] compile rc=$rc"
[ $rc -ne 0 ] && { tail -3 $W/compile.log; exit 3; }

ALLV=$(find $ROOT/selfonly -path "*/install/vendors/*" -maxdepth 4 -type d 2>/dev/null | tr '\n' ':' )
run_case () {
  tag=$1; opp=$2
  env ASCEND_OPP_PATH=$C/opp ASCEND_CUSTOM_OPP_PATH="$opp" \
      ASCEND_GLOBAL_LOG_LEVEL=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 \
      LD_LIBRARY_PATH="$V/op_api/lib:$C/lib64:$C/x86_64-linux/lib64:${LD_LIBRARY_PATH:-}" \
      timeout 300 $W/test_bin > $W/run_$tag.log 2>&1
  echo "[$OP] $tag rc=$?"
  grep -a "Available bin for op" $W/run_$tag.log | sed 's/.*Available bin for op /   /' | sed 's/\. Key is.*//' | sort -u | head -12
}
echo "--- case A: only this package ---"
run_case self "$V"
echo "--- case B: all self-only packages ---"
run_case all "$ALLV"
