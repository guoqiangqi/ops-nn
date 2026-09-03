#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Build & run the L2Normalize GE IR example (registry invoke; no aclnn interface).
#
# Prerequisites:
#   1. CANN environment:            source <cann>/set_env.sh
#   2. Vendor operator package env: source <cann>/vendors/custom_nn/bin/set_env.bash
#      (required, otherwise GE cannot find the ascend950 implementation of L2Normalize)
#   3. Operator package deployed + NPU available

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# build parallelism cap (prevent OOM / starving the machine)
JOBS=$(( $(nproc) > 16 ? 16 : $(nproc) ))

if [[ -z "$ASCEND_HOME_PATH" ]]; then
    echo "ERROR: ASCEND_HOME_PATH is not set, source the CANN environment first, e.g.:"
    echo "      source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh"
    exit 1
fi
echo "ASCEND_HOME_PATH: ${ASCEND_HOME_PATH}"

# vendor custom operator package env (GE registry invoke discovers the ascend950
# implementation through this path)
VENDOR_ENV="${ASCEND_HOME_PATH%/}/vendors/custom_nn/bin/set_env.bash"
if [[ -z "${ASCEND_CUSTOM_OPP_PATH}" && -f "${VENDOR_ENV}" ]]; then
    # shellcheck disable=SC1090
    source "${VENDOR_ENV}"
    echo "ASCEND_CUSTOM_OPP_PATH: ${ASCEND_CUSTOM_OPP_PATH}"
fi

BUILD_DIR="${SCRIPT_DIR}/build"
echo "----------------------------------------"
echo "[1/2] Build the example (GE IR libraries)"
echo "----------------------------------------"
mkdir -p "${BUILD_DIR}"
cd "${BUILD_DIR}"
cmake ..
make -j"${JOBS}"

echo ""
echo "----------------------------------------"
echo "[2/2] Run the example on the device"
echo "----------------------------------------"
# LD_LIBRARY_PATH must contain the CANN lib64 (set by set_env.sh; fallback here)
export LD_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64:${LD_LIBRARY_PATH}"
./test_geir_l2_normalize
