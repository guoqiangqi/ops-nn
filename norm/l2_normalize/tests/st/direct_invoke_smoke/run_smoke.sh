#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


# Iteration-2 integration smoke: build l2n_smoke (mainline kernels, zero-copy
# include) and run the full 5-template x dual-dtype matrix under cannsim.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

die() { echo "ERROR: $*" >&2; exit 1; }

CANN="${ASCEND_HOME_PATH:-/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0}"
[ -d "$CANN" ] || die "CANN dir not found: $CANN"
# shellcheck disable=SC1091
source "${CANN}/bin/setenv.bash" 2>/dev/null || true
export ASCEND_HOME_PATH="$CANN"

# camodel simulator dir (cannsim direct execution: LD_LIBRARY_PATH front-injected)
CAMODEL="${CANN}/tools/simulator/Ascend950PR_9599/camodel"
[ -d "$CAMODEL" ] || die "camodel dir not found: ${CAMODEL} (cannsim unavailable)"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

echo "=== [1/2] build l2n_smoke (ascend950 / dav-3510, -j16 cap; mainline headers zero-copy) ==="
if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/l2n_smoke" ] || die "--skip-build given but build/l2n_smoke missing"
    echo "skip build (reuse existing artifact)"
else
    mkdir -p build
    cd build
    cmake .. || die "cmake configure failed"
    make l2n_smoke -j16 || die "make l2n_smoke failed"
    cd ..
fi
[ -f "build/l2n_smoke" ] || die "artifact build/l2n_smoke missing"

echo ""
echo "=== [2/2] cannsim smoke: 5 templates x {fp16, fp32} x FP64 golden ==="
export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="${CANN}/opp"
export ASCEND_AICPU_PATH="$CANN"
export LD_LIBRARY_PATH="${CAMODEL}:${CANN}/lib64:${CANN}/lib64/plugin/opskernel:${LD_LIBRARY_PATH:-}"

python3 scripts/run_smoke_all.py --binary build/l2n_smoke --workdir build/smoke_io
