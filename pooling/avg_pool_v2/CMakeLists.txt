# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

set(SUPPORT_COMPUTE_UNIT "ascend950")

set(SUPPORT_TILING_DIR "arch35")

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE avg_pool_v2
                    ACLNNTYPE aclnn_exclude COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE DEPENDENCIES avg_pool)

# When building as a standalone custom vendor, the sources from avg_pool3_d and matmul/common
# are not compiled automatically. Add them explicitly so libcust_opapi.so is self-contained.
if(ENABLE_CUSTOM)
    set(AVG_POOL3D_OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../avg_pool3_d/op_api)
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        ${AVG_POOL3D_OP_API_DIR}/pooling.cpp
        ${AVG_POOL3D_OP_API_DIR}/avgpool_update.cpp
        ${AVG_POOL3D_OP_API_DIR}/avgpool_v2.cpp
        ${AVG_POOL3D_OP_API_DIR}/avgpool3d.cpp
    )
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE ${AVG_POOL3D_OP_API_DIR})

    set(MATMUL_COMMON_OP_API_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../matmul/common/op_host/op_api)
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        ${MATMUL_COMMON_OP_API_DIR}/cube_util.cpp
    )
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE ${MATMUL_COMMON_OP_API_DIR})
endif()