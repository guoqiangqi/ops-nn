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
# Build and run the fused_sgd aclnn invocation example on a real NPU.
# Supported platforms: Atlas A2 / Atlas A3 / Ascend 950 (A5, DAV_3510).
#
# Usage:
#   ./run.sh
#
# Prerequisites:
#   1. A CANN toolkit is installed and set_env.sh is sourced (ASCEND_HOME_PATH set).
#   2. The fused_sgd custom operator package is available; this script sources the
#      package's bin/set_env.bash so aclnn can locate the operator implementation.
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OP_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"

# ---- 1. CANN toolkit environment ----
CANN_ENV="${ASCEND_HOME_PATH:-/home/developer/Ascend/cann-9.0.0-beta.2}/set_env.sh"
if [ -f "${CANN_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${CANN_ENV}"
fi
if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "ERROR: ASCEND_HOME_PATH not set. Source your CANN set_env.sh first." >&2
    exit 1
fi
echo "[run.sh] ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"

# ---- 2. Custom operator package environment ----
CUSTOM_OPP_ROOT="${OP_ROOT}/tests/st/custom_opp_install/vendors/custom_nn"
CUSTOM_ENV="${CUSTOM_OPP_ROOT}/bin/set_env.bash"
if [ -f "${CUSTOM_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${CUSTOM_ENV}"
    echo "[run.sh] Sourced custom opp env: ${CUSTOM_ENV}"
else
    echo "[run.sh] WARNING: custom opp set_env.bash not found at ${CUSTOM_ENV}" >&2
fi

# ---- 3. Configure & build ----
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake -DCUSTOM_OPP_PATH="${CUSTOM_OPP_ROOT}" "${SCRIPT_DIR}"
cmake --build . -j

# ---- 4. Run on NPU ----
echo "[run.sh] ===== Running test_aclnn_fused_sgd on device ====="
"${BUILD_DIR}/test_aclnn_fused_sgd"
RC=$?
echo "[run.sh] test_aclnn_fused_sgd exit code: ${RC}"
exit ${RC}
