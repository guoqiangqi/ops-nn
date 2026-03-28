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

cmake_minimum_required(VERSION 3.10)
project(soft_margin_loss_grad_st_test)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use Mock mode (CPU golden only)" OFF)

if(USE_MOCK)
    message(STATUS "Building in Mock mode (CPU golden only)")
    add_definitions(-DUSE_MOCK_ACLNN)
else()
    message(STATUS "Building in Real mode (NPU execution)")

    if(DEFINED ENV{ASCEND_HOME_PATH})
        set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
    elseif(EXISTS "/home/developer/Ascend/cann-8.5.0")
        set(ASCEND_PATH "/home/developer/Ascend/cann-8.5.0")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    else()
        message(FATAL_ERROR "Cannot find Ascend toolkit")
    endif()

    message(STATUS "Using Ascend toolkit at: ${ASCEND_PATH}")

    include_directories(
        ${ASCEND_PATH}/include
        ${CMAKE_SOURCE_DIR}/../../op_host
    )

    link_directories(
        ${ASCEND_PATH}/lib64
    )
endif()

add_executable(test_aclnn_soft_margin_loss_grad test_aclnn_soft_margin_loss_grad.cpp)

if(NOT USE_MOCK)
    target_link_libraries(test_aclnn_soft_margin_loss_grad
        ascendcl
        acl_op_compiler
    )
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
