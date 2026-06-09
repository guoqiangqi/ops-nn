# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# lamb_apply_weight_assign 算子（5-in / 1-out，input_param in-place，仅 ascend950 / arch35）。
# 手写 arch35 kernel（非 DAG/ATVOSS），命名链：OPTYPE snake = lamb_apply_weight_assign
#   → convert_to_camel → LambApplyWeightAssign（= OP_ADD / IMPL_OP_INFERSHAPE /
#   IMPL_OP_OPTILING 类名 = op_kernel/arch35/*_struct.h ASCENDC_TPL_ARGS_DECL 第一参
#   = op_kernel/*_apt.cpp 入口函数名）。aclnn 接口 = aclnnLambApplyWeightAssign。
# 与 CANN 内置 LambApplyWeightAssign 同名，靠 DISABLE_IN_OPP TRUE 隔离；保留 aclnn + 图模式。
# tiling 自由函数已内联进 op_host/arch35/*_tiling_arch35.cpp，由 TILING_DIR=arch35 自动纳入。
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE lamb_apply_weight_assign ACLNNTYPE aclnn COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
