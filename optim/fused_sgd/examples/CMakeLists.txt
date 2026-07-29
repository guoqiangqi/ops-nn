# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for fused_sgd aclnn invocation example.
# Builds test_aclnn_fused_sgd.cpp against the installed fused_sgd custom operator package.
# Supported platforms: Atlas A2 / Atlas A3 / Ascend 950 (A5, DAV_3510).
cmake_minimum_required(VERSION 3.10)
project(fused_sgd_example)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CANN toolkit (official ASCEND_HOME_PATH from set_env.sh) ----
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH is not set. Please source <cann>/set_env.sh first.")
endif()
if(NOT EXISTS "$ENV{ASCEND_HOME_PATH}")
    message(FATAL_ERROR "ASCEND_HOME_PATH directory does not exist: $ENV{ASCEND_HOME_PATH}")
endif()

set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
message(STATUS "CANN_ROOT: ${CANN_ROOT}")

# ---- Locate the installed custom operator package (vendors/custom_nn) ----
# CUSTOM_OPP_PATH may be passed via -DCUSTOM_OPP_PATH=... ; otherwise fall back to the
# in-repo package used by the ST suite, then to standard install locations.
set(_DEFAULT_CUSTOM_OPP "${CMAKE_CURRENT_SOURCE_DIR}/../tests/st/custom_opp_install/vendors/custom_nn")
if(DEFINED CUSTOM_OPP_PATH)
    set(_CUSTOM_OPP "${CUSTOM_OPP_PATH}")
elseif(DEFINED ENV{ASCEND_CUSTOM_OPP_PATH} AND EXISTS "$ENV{ASCEND_CUSTOM_OPP_PATH}")
    set(_CUSTOM_OPP "$ENV{ASCEND_CUSTOM_OPP_PATH}")
else()
    set(_CUSTOM_OPP "${_DEFAULT_CUSTOM_OPP}")
endif()
message(STATUS "Custom opp package: ${_CUSTOM_OPP}")

find_path(CUSTOM_OP_INCLUDE_DIR
    NAMES aclnnop/aclnn_fused_sgd.h aclnn_fused_sgd.h
    PATHS
        ${_CUSTOM_OPP}/op_api/include
        ${CANN_ROOT}/opp/vendors/customize/op_api/include
)
if(NOT CUSTOM_OP_INCLUDE_DIR)
    message(FATAL_ERROR "aclnn_fused_sgd.h not found. Install the fused_sgd custom operator package first.")
endif()
message(STATUS "Custom op include dir: ${CUSTOM_OP_INCLUDE_DIR}")

find_library(CUSTOM_OP_LIBRARY cust_opapi
    PATHS
        ${_CUSTOM_OPP}/op_api/lib
        ${CANN_ROOT}/opp/vendors/customize/op_api/lib
)
if(NOT CUSTOM_OP_LIBRARY)
    message(FATAL_ERROR "libcust_opapi.so not found. Install the fused_sgd custom operator package first.")
endif()
message(STATUS "Custom op library: ${CUSTOM_OP_LIBRARY}")

add_executable(test_aclnn_fused_sgd test_aclnn_fused_sgd.cpp)

target_include_directories(test_aclnn_fused_sgd PRIVATE
    ${CANN_ROOT}/include
    ${CANN_ROOT}/include/aclnn
    ${CANN_ROOT}/include/aclnnop
    ${CUSTOM_OP_INCLUDE_DIR}
    ${CUSTOM_OP_INCLUDE_DIR}/aclnnop
)

target_link_libraries(test_aclnn_fused_sgd PRIVATE
    ${CANN_ROOT}/lib64/libascendcl.so
    ${CANN_ROOT}/lib64/libnnopbase.so
    ${CANN_ROOT}/lib64/libopapi.so
    ${CUSTOM_OP_LIBRARY}
)
