# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.norm.bn_training_reduce.tests.ut.op_host.CMakeLists.txt ")

file(GLOB_RECURSE OP_HOST_UT_SRC
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    file(GLOB_RECURSE OP_HOST_UT_SRC_ARCH35
        "${CMAKE_CURRENT_SOURCE_DIR}/arch35/*.cpp"
    )
    list(APPEND OP_HOST_UT_SRC ${OP_HOST_UT_SRC_ARCH35})
endif()

add_executable(ut_bn_training_reduce_host ${OP_HOST_UT_SRC})

target_link_libraries(ut_bn_training_reduce_host PRIVATE
    gtest
    gtest_main
    pthread
    ${OPHOST_NAME}
    infer_shape_test_util
)

target_include_directories(ut_bn_training_reduce_host PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    target_include_directories(ut_bn_training_reduce_host PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/arch35
    )
endif()

add_test(NAME ut_bn_training_reduce_host COMMAND ut_bn_training_reduce_host)
