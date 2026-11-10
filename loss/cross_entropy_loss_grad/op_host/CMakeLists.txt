# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
message(STATUS "=== Debug: start ops.loss.cross_entropy_loss_grad.op_host.CMakeLists.txt ")

if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950" AND NOT PREPROCESS_ONLY)
    add_modules_sources(DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE cross_entropy_loss_grad_a5 ACLNNTYPE aclnn DEPENDENCIES cross_entropy_loss)
    target_compile_definitions(${OPHOST_NAME}_tiling_obj PRIVATE CROSS_ENTROPY_LOSS_A5_LSE=1)
    target_compile_definitions(${OPHOST_NAME}_infer_obj PRIVATE CROSS_ENTROPY_LOSS_A5_LSE=1)
else()
    add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE cross_entropy_loss_grad ACLNNTYPE aclnn)
endif()
