# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 按芯片路由 tiling 目录:A2(ascend910b/ascend910_93)只用 op_host/ 根下的基线 tiling;
# arch35(ascend950)在其之上叠加 op_host/arch35/ 的 A5 独立 tiling(内含 host 侧 UB 预算计算)。
# 注册点唯一(留在根 tiling),arch35 那份只实现被分派调用的 Do...950,故不会重复注册。
# 对齐仓上双代先例 loss/chamfer_distance_grad + optim/lars_v2_update 的组织方式。
# 只为 ascend950 指定 arch35;其余 soc 不在表内,find_value_by_key 返回空 -> 仅编 op_host/ 根下的
# 基线 tiling,与本改动前的行为逐字相同(不引入重复源文件,不触碰 AUTO_SYNC/DISABLE_IN_OPP)。
set(SUPPORT_COMPUTE_UNIT "ascend950")
set(SUPPORT_TILING_DIR "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE multilabel_margin_loss ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})
