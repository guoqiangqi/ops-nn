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
cd "${SCRIPT_DIR}"

SKIP_BUILD=0
for arg in "$@"; do
    case "$arg" in
        --skip-build) SKIP_BUILD=1 ;;
    esac
done

die() { echo "ERROR: $*" >&2; exit 1; }

CANN="${ASCEND_HOME_PATH:-/workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0}"
[ -d "$CANN" ] || die "CANN 目录不存在: $CANN"
# shellcheck disable=SC1091
source "${CANN}/bin/setenv.bash" 2>/dev/null || true
export ASCEND_HOME_PATH="$CANN"

# camodel 仿真目录（cannsim 直接执行方式：LD_LIBRARY_PATH 前置注入仿真 driver）
CAMODEL="${CANN}/tools/simulator/Ascend950PR_9599/camodel"
[ -d "$CAMODEL" ] || die "camodel 目录不存在: $CAMODEL（cannsim 不可用）"

echo "=== [1/3] 编译（ascend950 / dav-3510，-j16 上限；主线 kernel 头零拷贝引用） ==="
if [ "${SKIP_BUILD}" -eq 1 ]; then
    [ -f "build/l2n_arfullload" ] || die "--skip-build 指定但 build/l2n_arfullload 不存在"
    echo "跳过编译（复用已有产物）"
else
    mkdir -p build
    cd build
    cmake .. || die "cmake 配置失败"
    make -j16 || die "make 编译失败"
    cd ..
fi
[ -f "build/l2n_arfullload" ] || die "编译产物 build/l2n_arfullload 不存在"

# ---------------------------------------------------------------------------
# cannsim 仿真执行（fixture fixture 由 ST 工程生成：见 ../scripts/gen_l2n_fixture.py）
# ---------------------------------------------------------------------------
FIXTURES="${SCRIPT_DIR}/../build-mock/fixtures"
[ -f "${FIXTURES}/manifest.tsv" ] || die "ST fixture 缺失: ${FIXTURES}/manifest.tsv（先执行 bash ../run.sh --mock）"

echo ""
echo "=== [2/3] cannsim 环境注入 + [3/3] ST fixture AR 路由用例仿真验证 ==="
export ASCEND_HOME_PATH="$CANN"
export ASCEND_TOOLKIT_HOME="$CANN"
export ASCEND_OPP_PATH="${CANN}/opp"
export ASCEND_AICPU_PATH="$CANN"
export LD_LIBRARY_PATH="${CAMODEL}:${CANN}/lib64:${CANN}/lib64/plugin/opskernel:${LD_LIBRARY_PATH:-}"

python3 scripts/run_st_arfullload.py --binary build/l2n_arfullload --fixtures "${FIXTURES}" --dtype float16
