#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#
set -euo pipefail
: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh before running host tests}"
test_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output_dir=${1:-/tmp/fwqm-host-tests}
mkdir -p -- "$output_dir"
for test_name in inference tiling; do
    g++ -std=c++17 -O0 -g -D_GLIBCXX_USE_CXX11_ABI=0 \
        -I"$ASCEND_HOME_PATH/include" -I"$ASCEND_HOME_PATH/include/external" \
        -I"$ASCEND_HOME_PATH/include/exe_graph" -I"$ASCEND_HOME_PATH/include/op_common" \
        -I"$ASCEND_HOME_PATH/include/ascendc/host_api" \
        "$test_dir/test_${test_name}.cpp" -L"$ASCEND_HOME_PATH/lib64" \
        -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" -lexe_graph -lgraph -lgraph_base \
        -lregister -lmetadef -lopp_registry -lplatform -ltiling_api -lunified_dlog -lc_sec -ldl \
        -o "$output_dir/test_${test_name}" > "$output_dir/${test_name}-build.log" 2>&1
    "$output_dir/test_${test_name}" | tee "$output_dir/${test_name}.log"
done
