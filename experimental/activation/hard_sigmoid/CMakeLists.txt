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
project(HardSigmoid)

set(CMAKE_CXX_STANDARD 17)

# 设置 ASCEND_TOOLKIT_PATH
if(NOT DEFINED ENV{ASCEND_TOOLKIT_PATH})
    set(ASCEND_TOOLKIT_PATH /usr/local/Ascend/ascend-toolkit/latest)
else()
    set(ASCEND_TOOLKIT_PATH $ENV{ASCEND_TOOLKIT_PATH})
endif()

# 包含路径
include_directories(
    ${ASCEND_TOOLKIT_PATH}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# 链接库路径
link_directories(
    ${ASCEND_TOOLKIT_PATH}/lib64
)

# 编译 kernel 库
set(KERNEL_SOURCES
    op_kernel/hard_sigmoid_arch32.cpp
)

add_library(hard_sigmoid_kernel SHARED ${KERNEL_SOURCES})
target_compile_options(hard_sigmoid_kernel PRIVATE -fPIC)

# 编译 host 库
set(HOST_SOURCES
    op_host/hard_sigmoid_def.cpp
    op_host/hard_sigmoid_infershape.cpp
    op_host/arch32/hard_sigmoid_tiling.cpp
    op_host/aclnn_hard_sigmoid.cpp
)

add_library(hard_sigmoid_host SHARED ${HOST_SOURCES})
target_link_libraries(hard_sigmoid_host
    ascendcl
    acl_op_compiler
    register
)

# 编译测试程序
add_executable(test_hard_sigmoid tests/st/test_aclnn_hard_sigmoid.cpp)
target_link_libraries(test_hard_sigmoid
    hard_sigmoid_host
    ascendcl
    acl_op_compiler
)

# 安装规则
install(TARGETS hard_sigmoid_kernel hard_sigmoid_host
    LIBRARY DESTINATION lib
)

install(FILES op_host/aclnn_hard_sigmoid.h
    DESTINATION include
)
