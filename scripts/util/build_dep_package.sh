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
# 把单个依赖算子打成"自包含包"并安装到独立目录（vendor 名 depb），供场景 C 使用。
# usage: build_dep_package.sh <repo_root> <op> <out_root> [jobs]
set -u
REPO=$1
OP=$2
OUT=$3
JOBS=${4:-16}
C=${CANN_HOME:-/usr/local/Ascend/cann-9.3.0}
source "$C/set_env.sh" >/dev/null 2>&1 || true

cd "$REPO" || exit 1
rm -rf build_out
timeout 3600 bash build.sh --pkg --jit --soc=ascend950 --vendor_name=depb --ops="$OP" --no_dependency -j"$JOBS" \
  < /dev/null > "/tmp/dep_${OP}.build.log" 2>&1
brc=$?
run=$(ls -t build_out/*.run 2>/dev/null | head -1)
irc=1
if [ -n "$run" ]; then
  "$run" --install-path="$OUT/$OP/install" --force --quiet > "/tmp/dep_${OP}.install.log" 2>&1
  irc=$?
fi
echo "{\"op\":\"$OP\",\"build_rc\":$brc,\"install_rc\":$irc}"
