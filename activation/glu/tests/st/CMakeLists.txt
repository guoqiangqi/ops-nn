# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

cmake_minimum_required(VERSION 3.14)
project(test_aclnn_glu)

# 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 编译选项
add_compile_options(-Wall -Wextra)

# Mock 模式开关（默认 Mock 模式）
option(USE_MOCK "Use Mock mode for testing" ON)

if(USE_MOCK)
    message(STATUS "Building in Mock mode")
    add_definitions(-DUSE_MOCK_ACLNN)

    # Mock 模式：仅编译测试代码
    add_executable(test_aclnn_glu test_aclnn_glu.cpp)

else()
    message(STATUS "Building in Real mode")

    # Real 模式：需要 ACL 库
    if(NOT DEFINED ENV{ASCEND_TOOLKIT_HOME})
        message(FATAL_ERROR "ASCEND_TOOLKIT_HOME environment variable is not set")
    endif()

    set(ASCEND_TOOLKIT_HOME $ENV{ASCEND_TOOLKIT_HOME})

    # 包含目录
    include_directories(
        ${ASCEND_TOOLKIT_HOME}/include
        ${ASCEND_TOOLKIT_HOME}/include/aclnn
    )

    # 库目录
    link_directories(
        ${ASCEND_TOOLKIT_HOME}/lib64
    )

    # 编译可执行文件
    add_executable(test_aclnn_glu test_aclnn_glu.cpp)

    # 链接库
    target_link_libraries(test_aclnn_glu
        ascendcl
        nnopbase
        opapi
    )
endif()

# 设置输出目录
set_target_properties(test_aclnn_glu PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
