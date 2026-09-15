#!/usr/bin/env bash
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# TTK NPUSim simulation for the CLA gate forward TND case.
#
# Usage:
#   source /path/to/cann/set_env.sh
#   bash attention/cla_gate_quant/tests/st/arch35/run_ttk_kernel_sim.sh
#
# By default only the fp16 + scale_alg=1 case is executed.
# Override with: TTK_TESTCASE=ClaGateQuant_bf16_cublas_random
# Additional TTK args can still be appended after the script name.
set -euo pipefail

TESTCASE="${TTK_TESTCASE:-ClaGateQuant_fp16_cublas_random}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"

# TTK source root; can be overridden with TTK_ROOT=/path/to/ops-test-kit.
TTK_ROOT="${TTK_ROOT:-/tmp/ttk_root}"
if [ ! -d "$TTK_ROOT" ]; then
    echo "TTK_ROOT does not exist: $TTK_ROOT" >&2
    exit 1
fi

CASE_DIR="$OP_DIR/tests/st/arch35"
CASE_FILE="$CASE_DIR/ttk_kernel_cla_gate_quant.csv"
RESULT_FILE="$CASE_DIR/cla_gate_sim_result.csv"
SIM_OUTPUT_DIR="$CASE_DIR/sim_output"

if ! command -v cannsim >/dev/null 2>&1; then
    echo "cannsim is unavailable; source the CANN environment before running this script." >&2
    exit 1
fi

export PYTHONPATH="$TTK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$TTK_ROOT"

python3 -m ttk kernel \
    --backend npusim \
    -i "$CASE_FILE" \
    -t "$TESTCASE" \
    -o "$RESULT_FILE" \
    --plugin "${TTK_GOLDEN_PLUGIN:-$OP_DIR/tests/assets/golden_small_op.py}" \
    --sim-soc Ascend950 \
    --sim-cores 4 \
    --sim-output "$SIM_OUTPUT_DIR" \
    --sim-report \
    --warmup=false \
    --proc-timeout 3600 \
    -d=true \
    "$@"
