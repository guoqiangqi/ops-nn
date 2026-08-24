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
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
CANN_HOME="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/cann-9.0.0}}"
SYSTEM_OPP_ROOT="${ASCEND_OPP_PATH:-${CANN_HOME}/opp}"
INSTALL_ROOT="${SIGMOID_FOCAL_LOSS_ST_INSTALL_ROOT:-${TMPDIR:-/tmp}/sigmoid_focal_loss_aclnn_st}"
PACKAGE="${REPO_ROOT}/build_out/cann-ops-nn-custom_linux-x86_64.run"
CUSTOM_OP_ROOT="${INSTALL_ROOT}/vendors/custom_nn"
BUILD_DIR="${SCRIPT_DIR}/build"
EXECUTABLE="${BUILD_DIR}/test_aclnn_sigmoid_focal_loss_validation"

(cd "${REPO_ROOT}" && bash build.sh --pkg --soc=ascend950 --ops=sigmoid_focal_loss -j8)
rm -rf "${INSTALL_ROOT}"
mkdir -p "${INSTALL_ROOT}"
"${PACKAGE}" --quiet --install-path="${INSTALL_ROOT}"

export ASCEND_CUSTOM_OPP_PATH="${CUSTOM_OP_ROOT}"
export ASCEND_OPP_PATH="${SYSTEM_OPP_ROOT}"
export LD_LIBRARY_PATH="${CUSTOM_OP_ROOT}/op_api/lib:${CANN_HOME}/lib64:${LD_LIBRARY_PATH:-}"

rm -rf "${BUILD_DIR}"
cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCANN_HOME="${CANN_HOME}" \
    -DCUSTOM_OP_ROOT="${CUSTOM_OP_ROOT}"
cmake --build "${BUILD_DIR}" -j8

ctest --test-dir "${BUILD_DIR}" -R '^aclnn_schema$' --output-on-failure

LOADED_CUST_OPAPI="$(ldd "${EXECUTABLE}" | python3 -c '
import sys
for line in sys.stdin:
    if "libcust_opapi.so =>" in line:
        print(line.split("=>", 1)[1].strip().split()[0])
        break
')"
EXPECTED_CUST_OPAPI="$(realpath "${CUSTOM_OP_ROOT}/op_api/lib/libcust_opapi.so")"
if [[ "$(realpath "${LOADED_CUST_OPAPI}")" != "${EXPECTED_CUST_OPAPI}" ]]; then
    echo "FAILED: libcust_opapi.so loaded from ${LOADED_CUST_OPAPI}, expected ${EXPECTED_CUST_OPAPI}" >&2
    exit 1
fi
echo "Verified libcust_opapi.so: ${LOADED_CUST_OPAPI}"

"${EXECUTABLE}" --positive
"${EXECUTABLE}" --negative
