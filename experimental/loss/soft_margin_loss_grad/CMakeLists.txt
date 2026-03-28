# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
  
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
 	 
# 我们正常的版权申明，下面是我们的备注
# 
# NOTE: Portions of this code were AI-generated and have been
# technically reviewed for functional accuracy and security

cmake_minimum_required(VERSION 3.14)
project(SoftMarginLossGrad)

set(CMAKE_CXX_STANDARD 17)

if(NOT DEFINED ENV{ASCEND_TOOLKIT_PATH})
    if(EXISTS "/home/developer/Ascend/cann-8.5.0")
        set(ASCEND_TOOLKIT_PATH /home/developer/Ascend/cann-8.5.0)
    else()
        set(ASCEND_TOOLKIT_PATH /usr/local/Ascend/ascend-toolkit/latest)
    endif()
else()
    set(ASCEND_TOOLKIT_PATH $ENV{ASCEND_TOOLKIT_PATH})
endif()

message(STATUS "Using ASCEND_TOOLKIT_PATH: ${ASCEND_TOOLKIT_PATH}")

include_directories(
    ${ASCEND_TOOLKIT_PATH}/include
    ${ASCEND_TOOLKIT_PATH}/aarch64-linux/include
    ${ASCEND_TOOLKIT_PATH}/aarch64-linux/ascendc/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

link_directories(
    ${ASCEND_TOOLKIT_PATH}/lib64
    ${ASCEND_TOOLKIT_PATH}/aarch64-linux/lib64
)

set(KERNEL_SOURCES
    op_kernel/soft_margin_loss_grad_arch32.cpp
)

add_library(soft_margin_loss_grad_kernel SHARED ${KERNEL_SOURCES})
target_compile_options(soft_margin_loss_grad_kernel PRIVATE -fPIC)

set(HOST_SOURCES
    op_host/soft_margin_loss_grad_def.cpp
    op_host/soft_margin_loss_grad_infershape.cpp
    op_host/arch32/soft_margin_loss_grad_tiling.cpp
    op_host/aclnn_soft_margin_loss_grad.cpp
)

add_library(soft_margin_loss_grad_host SHARED ${HOST_SOURCES})
target_link_libraries(soft_margin_loss_grad_host
    ascendcl
    acl_op_compiler
    register
)

add_executable(test_soft_margin_loss_grad tests/st/test_aclnn_soft_margin_loss_grad.cpp)
target_link_libraries(test_soft_margin_loss_grad
    soft_margin_loss_grad_host
    ascendcl
    acl_op_compiler
)

install(TARGETS soft_margin_loss_grad_kernel soft_margin_loss_grad_host
    LIBRARY DESTINATION lib
)

install(FILES op_host/aclnn_soft_margin_loss_grad.h
    DESTINATION include
)
