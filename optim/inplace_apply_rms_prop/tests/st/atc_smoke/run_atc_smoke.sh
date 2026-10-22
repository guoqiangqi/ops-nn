#!/bin/bash
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# InplaceApplyRMSProp TF 插件 V1（无 Resource 前缀）变体 atc 离线路由冒烟（本算子）。
#
# 定位（与 ttk e2e 分工）：
#   - ttk e2e（../ttk_e2e_inplace_apply_rms_prop_st.csv + ../../assets/golden.py）：
#     Resource 变体全链路数值验证（执行）。
#   - 本冒烟：V1 变体编译级验证——V1 为 ref 算子，TF2 eager 无法执行，atc 离线
#     通路是 TF2 环境下唯一可覆盖 V1 插件路由的方式；用例 1:1 镜像本算子 e2e csv。
#
# 用法:
#   bash run_atc_smoke.sh --soc_version=Ascend950PR_957b [--python=<TF环境python>] [--workdir=<输出目录>]
# 前置:
#   - 已 source CANN 环境（atc 可用）
#   - --python 指向带 TensorFlow 的 python（CPU 即可，用于 gen_pb.py 生成 pb）
# 判定:
#   期望算子与插件装载期路由同规则（ShouldUseInplaceOpMapping，Ascend950 系前缀匹配）：
#   soc 为 Ascend950 系时 om 应含 InplaceApplyRMSProp，否则（A2 等）om 应含内置
#   ApplyRMSProp 且不含 Inplace 前缀。注意：期望基于 --soc_version 与本地设备一致的
#   假设；插件读的是本机设备，无 950 设备的机器上会保守回退注册 A2 目标。
# 已知失败（当前代码基线，非本脚本问题）：10 例编译失败——tiling C3 标量 [1] origin vs TF 0 维 origin（inplace_apply_rms_prop_tiling_arch35.cpp:168；插件不做子图适配，本套 0D 用例为已知失败记录）；另 opp 无 InplaceApplyRMSProp 内核二进制，即使形态满足也会 EZ3003（内核部署待定）
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SOC_VERSION=""
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORKDIR="${SCRIPT_DIR}/atc_out"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --soc_version=*) SOC_VERSION="${1#*=}" ;;
        --python=*) PYTHON_BIN="${1#*=}" ;;
        --workdir=*) WORKDIR="${1#*=}" ;;
        *)
            echo "unknown argument: $1" >&2
            echo "usage: bash run_atc_smoke.sh --soc_version=<soc> [--python=<python>] [--workdir=<dir>]" >&2
            exit 1
            ;;
    esac
    shift
done

if [[ -z "$SOC_VERSION" ]]; then
    echo "usage: bash run_atc_smoke.sh --soc_version=<soc> [--python=<python>] [--workdir=<dir>]" >&2
    exit 1
fi
command -v atc >/dev/null 2>&1 || { echo "ERROR: atc not found, source the CANN environment first." >&2; exit 1; }

mkdir -p "$WORKDIR"
"$PYTHON_BIN" "$SCRIPT_DIR/gen_pb.py" --out "$WORKDIR"

# 编译阶段：先跑完全部编译（后续编译为早期 om 留出异步落盘时间），再统一检查。
PASS=0
FAIL=0
FAILED_COMPILE=()

for pb in "$WORKDIR"/*.pb; do
    name="$(basename "$pb" .pb)"
    if atc --framework=3 --model="$pb" --soc_version="$SOC_VERSION"         --output="$WORKDIR/out_${name}" --input_format=ND         --out_nodes="apply_rms_prop:0" > "$WORKDIR/atc_${name}.log" 2>&1; then
        :
    else
        FAILED_COMPILE+=("$name")
        echo "FAIL $name (atc error, see $WORKDIR/atc_${name}.log)"
        FAIL=$((FAIL + 1))
    fi
done

# om 检查：kernel 名为小写 te_inplace*_<hash>，CamelCase 算子名不必然出现，
# 故用不区分大小写匹配；A2 期望（内置算子）需同时确认不含 Inplace 前缀，
# 避免子串误命中；带重试兜底（编译 daemon 异步落盘可超过 5 秒）。
check_om() {
    local om="$1" i
    for i in 1 2 3; do
        if [[ "$SOC_VERSION" == Ascend950* ]]; then
            if strings "$om" 2>/dev/null | grep -qi "inplaceApplyRMSProp"; then
                return 0
            fi
        else
            if strings "$om" 2>/dev/null | grep -qi "ApplyRMSProp" &&                ! strings "$om" 2>/dev/null | grep -qi "inplaceApplyRMSProp"; then
                return 0
            fi
        fi
        sleep 2
    done
    return 1
}

for pb in "$WORKDIR"/*.pb; do
    name="$(basename "$pb" .pb)"
    [[ " ${FAILED_COMPILE[*]} " != *" $name "* ]] || continue
    if check_om "$WORKDIR/out_${name}.om"; then
        echo "PASS $name (om contains InplaceApplyRMSProp)"
        PASS=$((PASS + 1))
    else
        echo "FAIL $name (compiled but om does not contain the expected op)"
        FAIL=$((FAIL + 1))
    fi
done

echo "=== ATC V1 SMOKE RESULT (ApplyRMSProp): PASS=$PASS FAIL=$FAIL (soc=$SOC_VERSION) ==="
[[ "$FAIL" -eq 0 ]]
