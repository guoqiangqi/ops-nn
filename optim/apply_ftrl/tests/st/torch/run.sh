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
# apply_ftrl PyTorch ST 入口 —— ACLNN 两段式接口 PyTorch 接入验证（Real 模式，真机 NPU）。
#
#   bash run.sh --torch            # 等价 --level ALL：编译（如缺）+ 跑 L0+L1 全量
#   bash run.sh --torch --level L0 # 仅 L0
#   bash run.sh --self-test        # 仅 golden/compare/equiv_ref 自测（不需 NPU）
#
# 前置：自定义算子包 customize_nn 已部署到 <issue-29>/custom_opp（含 libcust_opapi.so），
#       并可 source 其 set_env.bash；PyTorch + torch_npu 环境就位。
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

LEVEL="ALL"
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --torch)     ;;                            # 兼容统一入口约定，PyTorch ST 默认路径
        --level)     LEVEL="$2"; shift ;;
        --self-test) EXTRA+=("--self-test") ;;
        *)           EXTRA+=("$1") ;;
    esac
    shift
done

# 部署树 custom_opp（相对本目录：st/torch -> 上溯 6 层到 issue-29 根）
DP_ROOT="$(cd "${SCRIPT_DIR}/../../../../../.." && pwd)"
CUSTOM_OPP="${DP_ROOT}/custom_opp"
SET_ENV="${CUSTOM_OPP}/vendors/customize_nn/bin/set_env.bash"

if [ -f "${SET_ENV}" ]; then
    # shellcheck disable=SC1090
    source "${SET_ENV}"
    export ASCEND_CUSTOM_OPP_PATH="${CUSTOM_OPP}/vendors/customize_nn:${ASCEND_CUSTOM_OPP_PATH}"
    echo "[run.sh] sourced ${SET_ENV}"
else
    echo "[run.sh] WARN: ${SET_ENV} 不存在，若跑真机需先部署 customize_nn 包"
fi

# 编译（缺 .so 时自动 cmake+make）
LIB="${SCRIPT_DIR}/build/libtorch_adapter.so"
if [ ! -f "${LIB}" ]; then
    echo "[run.sh] 未见 ${LIB}，开始编译…"
    mkdir -p build && cd build
    cmake .. -DCUSTOM_OPP_PATH="${CUSTOM_OPP}"
    make -j
    cd "${SCRIPT_DIR}"
fi

echo "[run.sh] 运行 test.py --level ${LEVEL}"
python3 test.py --lib "${LIB}" --level "${LEVEL}" "${EXTRA[@]}"
