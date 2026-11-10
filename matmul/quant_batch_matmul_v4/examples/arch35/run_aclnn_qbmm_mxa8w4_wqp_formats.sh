#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

set -euo pipefail

EXAMPLE_BIN="${1:-./test_aclnn_qbmm_mxa8w4_wqp_formats}"

run_case() {
    local use_wqp="$1"
    local weight_format="$2"
    local scale_b_format="$3"
    local output
    local rc

    set +e
    output=$(QMM_USE_WQP="${use_wqp}" QMM_WEIGHT_FORMAT="${weight_format}" \
        QMM_SCALE_B_FORMAT="${scale_b_format}" "${EXAMPLE_BIN}" 2>&1)
    rc=$?
    set -e

    echo "=== use_wqp=${use_wqp}, weight=${weight_format}, scaleB=${scale_b_format}, rc=${rc}"
    echo "${output}"

    if [[ ${rc} -ne 0 ]]; then
        echo "Expected PASS, but case failed."
        return 1
    fi
}

for use_wqp in 0 1; do
    run_case "${use_wqp}" nd nd
    run_case "${use_wqp}" nz nd
    run_case "${use_wqp}" nz nz
    # The executable verifies that this invalid combination is rejected.
    run_case "${use_wqp}" nd nz
done
