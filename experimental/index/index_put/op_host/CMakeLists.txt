# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# optiling and opapi（aclnn_exclude：禁用 autogen 接口，使用手写 op_api/l0op::IndexPut）
# op_api 位于算子根目录（与 masked_scatter 同族结构一致），DIR 指向算子根目录以收录顶层 op_api
get_filename_component(INDEX_PUT_OP_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${INDEX_PUT_OP_ROOT} OPTYPE index_put
                    ACLNNTYPE aclnn_exclude DEPENDENCIES index_check_experimental)

# op_api 依赖仓库公共头 op_api/op_api_def.h 等,显式补充 include(CI 环境下 OPAPI_INCLUDE 可能未覆盖)
target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
    ${OPS_NN_DIR}/common/inc
    ${OPS_NN_DIR}/common/inc/op_api)
