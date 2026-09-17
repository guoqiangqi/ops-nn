# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# ActConv only provides stable host-side registrations and tiling. The recursive
# op_tiling collection intentionally avoids registering an AI Core kernel source.
add_modules_sources(
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE conv2d_v2 extend_conv2d
    ACLNNTYPE aclnn_exclude aclnn_exclude
    COMPUTE_UNIT mc62
    TILING_DIR op_tiling
    DISABLE_IN_OPP TRUE)

target_include_directories(
    ${OPHOST_NAME}_tiling_obj
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_host/op_tiling)
