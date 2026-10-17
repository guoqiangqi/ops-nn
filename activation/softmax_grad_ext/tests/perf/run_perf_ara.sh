#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# =============================================================================
# 备跑：本环境无 NPU，上板后执行
#
# softmax_grad_ext ara 场景性能采集入口（ara_full_load / ara_recompute 两条路由）。
# 采集编排与分析逻辑在同目录 perf_ara.py；用例表在 ../st/arch35/ttk_kernel_softmax_grad_ext_perf.csv。
#
# 用法：
#   bash run_perf_ara.sh cases
#   bash run_perf_ara.sh collect --runner '<单用例执行命令模板>' [--rounds=5] [--warmup=3]
#                               [--cases='<glob>'] [--device=0] [--quick]
#   bash run_perf_ara.sh analyze
#   bash run_perf_ara.sh all --runner '<模板>'            # collect + analyze
#
# runner 模板占位符（详见 README.md）：
#   {case} 用例名 | {csv} 用例表路径 | {shape} shape(逗号连) | {axes} | {dtype} | {x2}
#
# 示例（ttk 单用例形态，按上板环境实际 CLI 调整）：
#   bash run_perf_ara.sh all \
#        --runner 'ttk-run --csv {csv} --case {case} --device 0' \
#        --rounds 5 --warmup 3
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------- 环境预检（备跑守卫） ----------------------------
command -v python3 >/dev/null 2>&1 || {
    echo "ERROR: python3 不可用" >&2
    exit 1
}

NEED_NPU=0
for a in "$@"; do
    case "$a" in
        collect|all) NEED_NPU=1; break ;;
    esac
done

if [[ "$NEED_NPU" -eq 1 ]]; then
    command -v msprof >/dev/null 2>&1 || {
        echo "ERROR: 未找到 msprof，请先 source CANN 环境（set_env.sh / setenv.bash）" >&2
        exit 1
    }
    if ! ls /dev/davinci* >/dev/null 2>&1 && ! command -v npu-smi >/dev/null 2>&1; then
        echo "ERROR: 未检测到 NPU 设备（无 /dev/davinci* 且无 npu-smi）。" >&2
        echo "       本框架为备跑件：本环境无 NPU，上板后执行。" >&2
        exit 1
    fi
fi

# ---------------------------- 委托编排脚本 ----------------------------
exec python3 "${SCRIPT_DIR}/perf_ara.py" "$@"
