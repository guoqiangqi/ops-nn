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

# iter1 汇合验证环境（TTK kernel binary-only，custom 通道指向 A1-Main 构建产物）
# 用法: source /workspace/cannbot-debug/LpNormReduce/ops-nn/norm/lp_norm_reduce/tmp/ttk_env_iter1.sh
# 依据 ascendc-ttk-devops SKILL.md 踩坑 9（切 CANN 清旧路径）/ 29（custom 通道）
#     / 踩坑 7/8（TTK_DISABLE_BUILTIN / TORCH_DEVICE_BACKEND_AUTOLOAD）

export CANN_ROOT=/workspace/cannbot-debug/LpNormReduce/Ascend/cann
export PROJECT_ROOT=/workspace/cannbot-debug/LpNormReduce

# ---- purge 旧 CANN 路径项（照 _init.sh purge_cann_path_entries）----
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

# ---- 指向目标 CANN（清指针后 source，防系统 CANN 劫持）----
unset ASCEND_OPP_PATH ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME \
      ASCEND_AICPU_PATH ASCEND_CUSTOM_OPP_PATH ASCEND_CUSTOM_PATH TOOLKIT_HOME
source "$CANN_ROOT/set_env.sh"

# ---- custom 通道：ASCEND_CUSTOM_OPP_PATH 指向 A1-Main 构建产物 staging ----
# 布局（TTK op_info_keeper/platform.py 推导契约）:
#   <staging>/op_impl/ai_core/tbe/config/ascend950/aic-ascend950-ops-info.json   ops-info
#   <staging>/op_impl/ai_core/tbe/impl -> ops-nn/build/tbe                      tiling python + ascendc 源码
#   <staging>/op_impl/ai_core/tbe/kernel -> ops-nn/build/binary/ascend950/bin   binary .o + binary_info_config.json
#   <staging>/op_impl/ai_core/tbe/op_tiling/liboptiling.so -> build/libophost_nn.so  定向构建 tiling 注册 so
export ASCEND_CUSTOM_OPP_PATH=/workspace/cannbot-debug/LpNormReduce/ops-nn/build/custom_opp

# ---- TTK 运行约定（踩坑 7/8）----
export TTK_DISABLE_BUILTIN=0
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
