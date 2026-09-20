# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ActConv only provides stable host-side registrations and tiling. op_kernel holds
# just the tiling-key headers the host tiling needs; there is no AI Core kernel source.
add_modules_sources(
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE act_conv2d_v2 act_extend_conv2d
    ACLNNTYPE aclnn_exclude aclnn_exclude
    COMPUTE_UNIT mc62
    TILING_DIR op_tiling
    DISABLE_IN_OPP FALSE)

# op_host/op_tiling resolves the intra-tiling includes; the module root resolves
# the op_kernel/... tiling-key includes.
target_include_directories(
    ${OPHOST_NAME}_tiling_obj
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host/op_tiling
            ${CMAKE_CURRENT_SOURCE_DIR})
