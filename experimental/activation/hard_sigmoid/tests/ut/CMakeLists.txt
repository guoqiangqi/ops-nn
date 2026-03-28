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
project(hard_sigmoid_ut_test)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 GTest
find_package(GTest)

if(NOT GTEST_FOUND)
    message(STATUS "GTest not found, trying to use system installation")
    # 尝试使用系统安装的 GTest
    find_path(GTEST_INCLUDE_DIR gtest/gtest.h
        PATHS /usr/include /usr/local/include
    )
    find_library(GTEST_LIBRARY gtest
        PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
    )
    find_library(GTEST_MAIN_LIBRARY gtest_main
        PATHS /usr/lib /usr/local/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu
    )

    if(GTEST_INCLUDE_DIR AND GTEST_LIBRARY AND GTEST_MAIN_LIBRARY)
        message(STATUS "Found GTest: ${GTEST_LIBRARY}")
        set(GTEST_FOUND TRUE)
        include_directories(${GTEST_INCLUDE_DIR})
    else()
        message(WARNING "GTest not found. Unit tests will not be built.")
        message(WARNING "Install GTest: sudo apt-get install libgtest-dev")
        return()
    endif()
endif()

# 包含目录
include_directories(
    ${CMAKE_SOURCE_DIR}/../../op_host
    ${CMAKE_SOURCE_DIR}/../../op_kernel
)

# 添加测试可执行文件
add_executable(test_hard_sigmoid_tiling
    op_host/test_hard_sigmoid_tiling.cpp
)

# 链接 GTest 库
if(GTEST_FOUND)
    target_link_libraries(test_hard_sigmoid_tiling
        ${GTEST_LIBRARY}
        ${GTEST_MAIN_LIBRARY}
        pthread
    )
endif()

# 启用测试
enable_testing()
add_test(NAME HardSigmoidTilingTest COMMAND test_hard_sigmoid_tiling)

# 设置输出目录
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
