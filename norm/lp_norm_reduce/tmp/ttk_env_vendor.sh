#!/bin/bash
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# GEIR/图模式环境（vendor 通道，build_deploy.sh --pkg 正规部署）
# 与 ttk_env_iter1.sh 的区别：custom 通道（ASCEND_CUSTOM_OPP_PATH）必须关闭，
# 否则 custom 后加载会盖掉 vendor 登记（ascendc-ttk-devops 踩坑 29）。
# vendor: $CANN/opp/vendors/custom_nn（config.ini load_priority=custom_nn 已登记）

export CANN_ROOT=/workspace/cannbot-debug/LpNormReduce/Ascend/cann
export PROJECT_ROOT=/workspace/cannbot-debug/LpNormReduce

_target_real="$(readlink -f "$CANN_ROOT" 2>/dev/null || echo "$CANN_ROOT")"
for _var in PATH LD_LIBRARY_PATH PYTHONPATH; do
    _raw="${!_var:-}"
    _clean=""
    IFS=':' read -r -a _entries <<< "$_raw"
    for _entry in "${_entries[@]}"; do
        [[ -z "$_entry" ]] && continue
        case "$_entry" in
            "$CANN_ROOT"|"$CANN_ROOT"/*|"$_target_real"|"$_target_real"/*) ;;
            */Ascend/cann|*/Ascend/cann/*|*/Ascend/cann-*|*/Ascend/cann-*/*|\
            */Ascend/ascend-toolkit|*/Ascend/ascend-toolkit/*)
                continue ;;
        esac
        _clean="${_clean:+${_clean}:}${_entry}"
    done
    printf -v "$_var" '%s' "$_clean"
    export "$_var"
done
unset _var _raw _clean _entries _entry _target_real
hash -r 2>/dev/null || true

unset ASCEND_OPP_PATH ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME \
      ASCEND_AICPU_PATH ASCEND_CUSTOM_OPP_PATH ASCEND_CUSTOM_PATH TOOLKIT_HOME
source "$CANN_ROOT/set_env.sh"
# vendor 通道：不加 ASCEND_CUSTOM_OPP_PATH（踩坑 29）

export TTK_DISABLE_BUILTIN=0
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
