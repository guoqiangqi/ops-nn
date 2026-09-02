#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

RUN_TIMEOUT=${RUN_TIMEOUT:-1800}

die() { echo "ERROR: $*" >&2; exit 1; }

echo "=== [1/5] 环境检查 ==="
[ -n "${ASCEND_HOME_PATH:-}" ] || die "ASCEND_HOME_PATH 未设置，请先 source CANN 环境"
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

if [ "${1:-}" = "--skip-build" ]; then
    [ -f "build/probe_multi_seg" ] || die "--skip-build 指定但 build/probe_multi_seg 不存在"
    echo "=== [2/5] 跳过编译（复用已有产物） ==="
else
    echo "=== [2/5] 编译（ascend950 / dav-3510，-j16 上限） ==="
    mkdir -p build
    cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi

echo "=== [3/5] 生成测试数据（固定种子） ==="
cd build
python3 ../scripts/gen_data.py || die "gen_data.py 执行失败"
# camodel 运行期日志目录（缺失时 pem_log 报噪）
mkdir -p log/ub_log log_ca run_log output

echo "=== [4/5] cannsim 仿真运行 x2（determinism：repeat run >= 2，bitwise 比对） ==="
for round in 1 2; do
    rm -rf output
    mkdir -p output
    echo "--- run ${round} ---"
    timeout "${RUN_TIMEOUT}" ./probe_multi_seg 2>&1 | tee "sim_run${round}.log" | grep -E "^\[case|all cases done|ERROR|Error|error" || true
    grep -q "all cases done" "sim_run${round}.log" || die "run ${round} 未完成（详见 build/sim_run${round}.log）"
    rm -rf "output_run${round}"
    mv output "output_run${round}"
    mkdir -p output
done

echo "=== [5/5] 精度验证（FP64 golden 混合容差）+ 确定性验证（bitwise） ==="
python3 ../scripts/verify_result.py output_run1 output_run2 || die "验证失败"

echo "=== 完成：全部用例通过（精度 + 确定性） ==="
