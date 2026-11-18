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
# 运行期校验：根算子 A 在自己的自包含包下能否正常调用执行。
#
# 场景一（默认，对应"依赖算子在本地 CANN 存在"）：
#   保持默认 ASCEND_OPP_PATH（本地内置算子可见），只用 ASCEND_CUSTOM_OPP_PATH 指向 A 的自包含包。
#   期望：A 依赖的 B 即使不在包内，也能借本地 CANN 提供的实现正常工作。
#
# 场景二（可选 --no-local）：把 ASCEND_OPP_PATH 指向仅含 A 包的目录，
#   用于验证 A 完全不依赖本地环境（多数情况下会因缺少平台元数据而失败，仅作参考）。
#
# usage: test_root_with_local_deps.sh <category> <op> <install_dir> [examples_root]
set -u

cat=$1
op=$2
install=$3
root=${4:-}
C=${CANN_HOME:-/usr/local/Ascend/cann-9.3.0}
source "$C/set_env.sh" >/dev/null 2>&1 || true

V=$(ls -d "$install"/vendors/*_nn 2>/dev/null | head -1)
if [ -z "$V" ]; then
  echo "RESULT=NO_VENDOR"
  exit 4
fi
if [ -z "$root" ]; then
  root=$(cd "$(dirname "$0")/../.." && pwd)
fi
EX=$(find "$root/$cat/$op/examples" -name "test_aclnn_*.cpp" 2>/dev/null | head -1)
if [ -z "$EX" ]; then
  echo "RESULT=NO_EXAMPLE"
  exit 3
fi

export ASCEND_CUSTOM_OPP_PATH="$V"
export LD_LIBRARY_PATH="$V/op_api/lib:$C/lib64:${LD_LIBRARY_PATH:-}"
BIN=/tmp/rt_${op}
if ! g++ "$EX" -I "$V/op_api/include" -I "$C/include" -I "$C/include/aclnnop" \
      -L "$V/op_api/lib" -L "$C/lib64" \
      -lcust_opapi -lopapi_math -lacl_rt -lnnopbase -o "$BIN" 2>/tmp/rt_${op}.cerr; then
  echo "RESULT=COMPILE_FAIL"
  tail -5 /tmp/rt_${op}.cerr
  exit 5
fi

( cd /tmp && timeout 300 "$BIN" >/tmp/rt_${op}.out 2>&1 )
rc=$?
echo "run_rc=$rc"
tail -8 /tmp/rt_${op}.out
[ $rc -eq 0 ] && echo "RESULT=RUN_PASS" || echo "RESULT=RUN_FAIL"
exit $rc
