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

# ============================================================================
# ApplyFtrl examples 聚合执行入口 — 委托到 kernel 直调示例
# ----------------------------------------------------------------------------
#   路线B（无 aclnn/op_api）：ApplyFtrl A5 基线不暴露 aclnn，故无 test_aclnn/test_geir
#   可运行示例；生产调用路径为 kernel 直调。本脚本委托到 kernel_direct_apply_ftrl/run.sh，
#   在真机 Ascend950PR device 0 上编译并运行 kernel 直调示例（fp32/fp16/bf16）。
#
#   用法:
#     source ${ASCEND_HOME_PATH}/set_env.sh
#     export ASCEND_RT_VISIBLE_DEVICES=0
#     bash run.sh [透传参数: --skip-build / --dtype fp32 ...]
# ============================================================================
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== ApplyFtrl examples（路线B：kernel 直调，无 aclnn/geir 可运行示例）==="
exec bash "${SCRIPT_DIR}/kernel_direct_apply_ftrl/run.sh" "$@"
