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

# ApplyAdagradDA TF 插件 atc 离线通路 smoke：两种 TF 变体（V1/Resource）× 两种 dtype（fp32/fp16）。
#
# 用法:
#   bash run_atc_smoke.sh --soc_version=Ascend950PR_957b [--python=<TF环境python>] [--workdir=<输出目录>]
# 前置:
#   - 已 source CANN 环境（atc 可用）
#   - --python 指向带 TensorFlow 的 python（CPU 即可，用于 gen_pb.py 生成 pb）
# 判定:
#   期望算子与插件装载期路由同规则（IsSocVersionAtLeast(950)）：soc 版本号 >= 950 时
#   om 应含 InplaceApplyAdagradDA，否则（A2 等）om 应含内置 ApplyAdagradDA。
#   注意：期望基于 --soc_version 与本地设备一致的假设；无设备交叉编译场景下插件
#   会保守回退注册 A2 目标，om 中将是 ApplyAdagradDA。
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

# 期望算子判定：与插件 IsSocVersionAtLeast(950) 同规则
soc_num="$(echo "$SOC_VERSION" | grep -oE '^Ascend[0-9]+' | grep -oE '[0-9]+' || true)"
if [[ -z "$soc_num" ]]; then
    echo "ERROR: cannot parse version number from soc_version '$SOC_VERSION'." >&2
    exit 1
fi
if [[ "$soc_num" -ge 950 ]]; then
    EXPECTED_OP="InplaceApplyAdagradDA"
else
    EXPECTED_OP="ApplyAdagradDA"
fi

mkdir -p "$WORKDIR"
"$PYTHON_BIN" "$SCRIPT_DIR/gen_pb.py" --out "$WORKDIR"

PASS=0
FAIL=0
TAGS=(v1_fp32 v1_fp16 resource_fp32 resource_fp16)
declare -A COMPILED=()

# 编译阶段：atc 返回后 om 可能尚未写完（并行编译 daemon 异步落盘，可超过 5 秒），
# 故先跑完全部编译（后续编译为早期 om 留出落盘时间），再统一检查。
for tag in "${TAGS[@]}"; do
    pb="$WORKDIR/apply_adagrad_da_${tag}.pb"
    extra=""
    [[ "$tag" == v1_* ]] && extra="--out_nodes=apply_adagrad_da:0"
    if atc --framework=3 --model="$pb" --soc_version="$SOC_VERSION" --output="$WORKDIR/out_${tag}" \
        --input_format=ND $extra > "$WORKDIR/atc_${tag}.log" 2>&1; then
        COMPILED[$tag]=1
    else
        COMPILED[$tag]=0
        echo "FAIL $tag (atc error, see $WORKDIR/atc_${tag}.log)"
        FAIL=$((FAIL + 1))
    fi
done

# om 检查：kernel 名为小写 te_inplaceapplyadagradda_<hash>，CamelCase 算子名不必然出现，
# 故用不区分大小写匹配；且 "applyadagradda" 是 "inplaceapplyadagradda" 的子串，
# A2 期望（内置算子）需同时确认不含 Inplace 前缀，避免子串误命中；带重试兜底。
check_om() {
    local om="$1"
    local i
    for i in 1 2 3; do
        if [[ "$EXPECTED_OP" == "InplaceApplyAdagradDA" ]]; then
            if strings "$om" 2>/dev/null | grep -qi "inplaceapplyadagradda"; then
                return 0
            fi
        else
            if strings "$om" 2>/dev/null | grep -qi "applyadagradda" && \
               ! strings "$om" 2>/dev/null | grep -qi "inplaceapplyadagradda"; then
                return 0
            fi
        fi
        sleep 2
    done
    return 1
}

for tag in "${TAGS[@]}"; do
    [[ "${COMPILED[$tag]}" == 1 ]] || continue
    if check_om "$WORKDIR/out_${tag}.om"; then
        echo "PASS $tag (om contains $EXPECTED_OP)"
        PASS=$((PASS + 1))
    else
        echo "FAIL $tag (compiled but om does not contain $EXPECTED_OP)"
        FAIL=$((FAIL + 1))
    fi
done

echo "=== ATC SMOKE RESULT: PASS=$PASS FAIL=$FAIL (soc=$SOC_VERSION, expected op=$EXPECTED_OP) ==="
[[ "$FAIL" -eq 0 ]]
