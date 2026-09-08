# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for fused_linear_cross_entropy_loss_grad ST test
cmake_minimum_required(VERSION 3.10)
project(aclnn_fused_linear_cross_entropy_loss_grad_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use mock aclnn for testing without real operator" OFF)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden - full test validation without NPU")
else()
    message(STATUS "Building with REAL aclnn - NPU output vs CPU golden comparison")
endif()

# Set CANN paths (use official ASCEND_HOME_PATH)
if(NOT USE_MOCK)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH environment variable is not set! source set_env.sh in cann install directory first.")
    endif()
    if(NOT EXISTS "$ENV{ASCEND_HOME_PATH}")
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH directory does not exist!")
    endif()

    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})

    # Detect architecture subdirectory (x86_64-linux or aarch64-linux)
    if(EXISTS "${CANN_ROOT}/x86_64-linux")
        set(CANN_ARCH_DIR "x86_64-linux")
    elseif(EXISTS "${CANN_ROOT}/aarch64-linux")
        set(CANN_ARCH_DIR "aarch64-linux")
    else()
        set(CANN_ARCH_DIR "")
    endif()

    set(ASCENDCL_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(ASCENDCL_LIBRARIES ${CANN_ROOT}/lib64/libascendcl.so)
    set(CANN_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(CANN_LIBRARIES ${CANN_ROOT}/lib64/libopapi.so)

    message(STATUS "CANN_ROOT: ${CANN_ROOT}")
endif()

add_executable(test_aclnn_fused_linear_cross_entropy_loss_grad
    test_aclnn_fused_linear_cross_entropy_loss_grad.cpp)

# Link Ascend libraries for Real mode
if(NOT USE_MOCK)
    # Find custom operator include directory (search common vendor paths)
    find_path(CUSTOM_OP_INCLUDE_DIR
        NAMES aclnn_fused_linear_cross_entropy_loss_grad.h
        PATHS
            ${CANN_ROOT}/vendors/custom_nn/op_api/include
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/include
            ${CANN_ROOT}/${CANN_ARCH_DIR}/include/aclnnop
            ${CANN_ROOT}/${CANN_ARCH_DIR}/include/aclnnop/level2
            /usr/local/Ascend/opp/vendors/customize_op/op_api/include
            /usr/local/Ascend/opp/vendors/fused_linear_cross_entropy_loss_grad/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/customize_op/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/fused_linear_cross_entropy_loss_grad/op_api/include
    )

    if(CUSTOM_OP_INCLUDE_DIR)
        message(STATUS "Found operator include dir: ${CUSTOM_OP_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "Operator include directory not found. Please install the operator or check CANN include paths.")
    endif()

    target_include_directories(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE
        ${ASCENDCL_INCLUDE_DIRS}
        ${CANN_INCLUDE_DIRS}
        ${CANN_ROOT}/${CANN_ARCH_DIR}/include
        ${CANN_ROOT}/${CANN_ARCH_DIR}/include/aclnn
        ${CANN_ROOT}/${CANN_ARCH_DIR}/include/aclnnop
        ${CANN_ROOT}/${CANN_ARCH_DIR}/include/aclnnop/level2
        ${CANN_ROOT}/runtime/include
        ${CANN_ROOT}/runtime/include/aclnn
        ${CUSTOM_OP_INCLUDE_DIR}
    )

    # Find custom operator library
    find_library(CUSTOM_OP_LIBRARY cust_opapi
        PATHS
            ${CANN_ROOT}/vendors/custom_nn/op_api/lib
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
            ${CANN_ROOT}/lib64
            /usr/local/Ascend/opp/vendors/customize_op/op_api/lib
            /usr/local/Ascend/opp/vendors/fused_linear_cross_entropy_loss_grad/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/customize_op/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/fused_linear_cross_entropy_loss_grad/op_api/lib
    )

    if(NOT CUSTOM_OP_LIBRARY)
        message(WARNING "cust_opapi library not found, using default linkage via libopapi.so")
    endif()

    # Detect vendor lib path for link directories and rpath
    find_path(CUSTOM_OP_LIB_DIR
        NAMES libcust_opapi.so
        PATHS
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
            ${CANN_ROOT}/vendors/custom_nn/op_api/lib
            ${CANN_ROOT}/lib64
            /usr/local/Ascend/opp/vendors/customize_op/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/customize_op/op_api/lib
    )

    target_link_directories(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE
        ${CANN_ROOT}/lib64
        ${CUSTOM_OP_LIB_DIR}
        /usr/local/Ascend/driver/lib64/driver
        /usr/local/Ascend/driver/lib64/common
    )

    set_target_properties(test_aclnn_fused_linear_cross_entropy_loss_grad PROPERTIES
        BUILD_RPATH "${CUSTOM_OP_LIB_DIR}"
        INSTALL_RPATH "${CUSTOM_OP_LIB_DIR}"
    )

    target_link_libraries(test_aclnn_fused_linear_cross_entropy_loss_grad
        ${ASCENDCL_LIBRARIES}
        cust_opapi
        ${CANN_LIBRARIES}
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CANN_ROOT}/lib64/libopapi_transformer.so
        opapi_math
    )
endif()

# Install target
install(TARGETS test_aclnn_fused_linear_cross_entropy_loss_grad DESTINATION bin)
