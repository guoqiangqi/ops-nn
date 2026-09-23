#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd)
: "${ASCEND_HOME_PATH:?source the target CANN set_env.sh first}"
output=${1:-/tmp/fwqm_ge_runner}
"${CXX:-g++}" -std=c++17 -O2 "$root/ge_runner.cpp" -o "$output" \
  -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/include/graph" \
  -L"$ASCEND_HOME_PATH/lib64" -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" \
  -lge_runner -lgraph -lgraph_base -lascendcl -lpthread -ldl
