# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE mat_mul_v3 ACLNNTYPE aclnn_exclude DEPENDENCIES batch_mat_mul_v3)

# Compile the bounded online selector into the host tiling library. It has no
# HiGHS dependency and does not alter the device kernel build.
set(MMV3_SELECTOR_MODEL ${CMAKE_SOURCE_DIR}/experimental/mip_selector/model)
target_sources(${OPHOST_NAME}_tiling_obj PRIVATE
    ${MMV3_SELECTOR_MODEL}/mip_solver.cpp
    ${MMV3_SELECTOR_MODEL}/plan_finalizer.cpp
    ${CMAKE_SOURCE_DIR}/matmul/common/op_host/op_tiling/debug_tiling.cpp)
target_include_directories(${OPHOST_NAME}_tiling_obj PRIVATE ${MMV3_SELECTOR_MODEL})
