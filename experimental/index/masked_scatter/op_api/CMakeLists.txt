# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 将实验版 masked_scatter 的 aclnn 源文件添加到共享 opapi_obj 目标
# 不使用 add_modules_sources，避免与稳定版 masked_scatter 的目标命名冲突
if(TARGET ${OPHOST_NAME}_opapi_obj)
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_masked_scatter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter.cpp
    )
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# 安装头文件到 package 中
# 注意：与稳定版 index/masked_scatter/op_api/aclnn_masked_scatter.h 同名但 API 不同
# (实验版非 in-place，稳定版 in-place)。部署后两个版本的头文件均需可用。
set(ACLNN_INC_INSTALL_DIR packages/vendors/${VENDOR_NAME}/op_api/include)
set(ACLNN_OP_INC_INSTALL_DIR packages/vendors/${VENDOR_NAME}/op_api/include/aclnnop)

install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_masked_scatter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter.h
    DESTINATION ${ACLNN_INC_INSTALL_DIR}
    OPTIONAL
)
install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/aclnn_masked_scatter.h
    ${CMAKE_CURRENT_SOURCE_DIR}/masked_scatter.h
    DESTINATION ${ACLNN_OP_INC_INSTALL_DIR}
    OPTIONAL
)
