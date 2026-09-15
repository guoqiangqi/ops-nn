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

# Run from the TTK root so CANN and TTK use the same kernel_meta directory.
#
# By default all cases in the CSV are executed.
# Set TTK_TESTCASE=<case_name> to run a single case.
set -euo pipefail


SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"


TTK_ROOT=/tmp/ttk_root


CASE_FILE="$OP_DIR/tests/st/arch35/ttk_kernel_cla_gate_quant_general.csv"
RESULT_FILE="$OP_DIR/tests/st/arch35/cla_gate_result.csv"

export PYTHONPATH="$TTK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
cd "$TTK_ROOT"

TESTCASE_ARGS=()
if [ -n "${TTK_TESTCASE:-}" ]; then
    TESTCASE_ARGS=(-t "$TTK_TESTCASE")
fi

python3 -m ttk kernel \
    -i "$CASE_FILE" \
    "${TESTCASE_ARGS[@]}" \
    -o "$RESULT_FILE" \
    --plugin "${TTK_GOLDEN_PLUGIN:-$OP_DIR/tests/assets/golden_npu.py}" \
    --run=10 \
    -d=true \
    "$@"
