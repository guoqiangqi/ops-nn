# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for ApplyFtrl ST test (C++ native; Mock / Real switch via -DUSE_MOCK=ON)
cmake_minimum_required(VERSION 3.10)
project(aclnn_apply_ftrl_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use mock aclnn (CPU golden only) for testing without real operator/NPU" OFF)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "[ApplyFtrl ST] Building with MOCK (CPU golden/comparator/validator self-test + L0+L1 numeric + L2 reject-contract + determinism, no NPU)")
else()
    message(STATUS "[ApplyFtrl ST] Building with REAL aclnn (aclnnApplyFtrl NPU output vs CPU golden, 3 in-place outputs; L2 reject + determinism on NPU)")
endif()

# ----------------------------------------------------------------------------------------------------------
# CANN paths (Real mode only)
# ----------------------------------------------------------------------------------------------------------
if(NOT USE_MOCK)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH is not set! source set_env.sh in CANN install directory first.")
    endif()
    if(NOT EXISTS "$ENV{ASCEND_HOME_PATH}")
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH directory does not exist!")
    endif()

    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
    set(ASCENDCL_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(ASCENDCL_LIBRARIES ${CANN_ROOT}/lib64/libascendcl.so)
    set(CANN_INCLUDE_DIRS ${CANN_ROOT}/include)
    set(CANN_LIBRARIES ${CANN_ROOT}/lib64/libopapi.so)
    message(STATUS "[ApplyFtrl ST] CANN_ROOT: ${CANN_ROOT}")
endif()

add_executable(test_aclnn_apply_ftrl test_aclnn_apply_ftrl.cpp)

# 注入黑盒用例 CSV 目录（运行时解析 L0/L1 testcases；可被 --cases-dir / APPLY_FTRL_CASES_DIR 覆盖）
target_compile_definitions(test_aclnn_apply_ftrl PRIVATE
    ST_TESTCASES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/testcases")

if(NOT USE_MOCK)
    # Locate the derived aclnn header/lib of the custom ApplyFtrl op. The vendor package name produced by
    # build.sh may vary (custom_nn / apply_ftrl_custom / customize); search the common candidates.
    find_path(CUSTOM_OP_INCLUDE_DIR
        NAMES aclnn_apply_ftrl.h
        PATHS
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/include
            ${CANN_ROOT}/opp/vendors/apply_ftrl_custom/op_api/include
            ${CANN_ROOT}/opp/vendors/customize/op_api/include
            /usr/local/Ascend/opp/vendors/custom_nn/op_api/include
            /usr/local/Ascend/opp/vendors/apply_ftrl_custom/op_api/include
            /usr/local/Ascend/opp/vendors/customize/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/custom_nn/op_api/include
            $ENV{HOME}/Ascend/opp/vendors/apply_ftrl_custom/op_api/include
    )

    if(CUSTOM_OP_INCLUDE_DIR)
        message(STATUS "[ApplyFtrl ST] Found custom op include dir: ${CUSTOM_OP_INCLUDE_DIR}")
        target_include_directories(test_aclnn_apply_ftrl PRIVATE ${CUSTOM_OP_INCLUDE_DIR})
    else()
        message(FATAL_ERROR "aclnn_apply_ftrl.h not found. Install the ApplyFtrl custom op package first (Real mode).")
    endif()

    target_include_directories(test_aclnn_apply_ftrl PRIVATE
        ${ASCENDCL_INCLUDE_DIRS}
        ${CANN_INCLUDE_DIRS}
    )

    find_library(CUSTOM_OP_LIBRARY
        NAMES cust_opapi custom_opapi opapi_custom
        PATHS
            ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
            ${CANN_ROOT}/opp/vendors/apply_ftrl_custom/op_api/lib
            ${CANN_ROOT}/opp/vendors/customize/op_api/lib
            /usr/local/Ascend/opp/vendors/custom_nn/op_api/lib
            /usr/local/Ascend/opp/vendors/apply_ftrl_custom/op_api/lib
            /usr/local/Ascend/opp/vendors/customize/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/custom_nn/op_api/lib
            $ENV{HOME}/Ascend/opp/vendors/apply_ftrl_custom/op_api/lib
    )

    if(NOT CUSTOM_OP_LIBRARY)
        message(WARNING "[ApplyFtrl ST] custom opapi library not found; relying on default opapi linkage.")
    endif()

    target_link_libraries(test_aclnn_apply_ftrl
        ${ASCENDCL_LIBRARIES}
        ${CANN_LIBRARIES}
        ${CANN_ROOT}/lib64/libnnopbase.so
        ${CUSTOM_OP_LIBRARY}
    )
endif()

install(TARGETS test_aclnn_apply_ftrl DESTINATION bin)
