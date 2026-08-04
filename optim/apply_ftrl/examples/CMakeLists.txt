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
# ApplyFtrl examples 聚合构建入口
# ----------------------------------------------------------------------------
#   路线B（无 aclnn/op_api）：ApplyFtrl A5 基线不暴露 aclnnApplyFtrl 两段式接口，
#   故 examples/ 下不提供 test_aclnn_*.cpp。生产调用路径为 kernel 直调，示例见
#   kernel_direct_apply_ftrl/（可编译可运行，真机 Ascend950PR 验证）。
#
#   examples/test_geir_apply_ftrl.cpp 为原始 A5 模板遗留的图模式示例（依赖 GE 构图栈），
#   非本次 RegBase 重写生产路径，不纳入本聚合构建。
# ============================================================================

cmake_minimum_required(VERSION 3.16)
project(apply_ftrl_examples NONE)

# kernel 直调调用示例（独立可编译子工程，含自己的 --npu-arch=dav-3510 配置）。
add_subdirectory(kernel_direct_apply_ftrl)
