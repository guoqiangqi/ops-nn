# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.norm.bn_training_reduce.tests.ut.op_kernel.CMakeLists.txt ")

file(GLOB_RECURSE OP_KERNEL_UT_SRC
    "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
)

add_executable(ut_bn_training_reduce_kernel ${OP_KERNEL_UT_SRC})

target_link_libraries(ut_bn_training_reduce_kernel PRIVATE
    gtest
    gtest_main
    pthread
    ascendc_kernels
    tikicpulib
    data_utils
)

target_include_directories(ut_bn_training_reduce_kernel PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel/arch35
)

add_test(NAME ut_bn_training_reduce_kernel COMMAND ut_bn_training_reduce_kernel)
