# ----------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 1.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)

# 设置工程名
project(ACLNN_EXAMPLE)

# Compile options
add_compile_options(-std=c++11)

# 设置编译选项
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY  "./bin")    
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")

# 1. 获取LD_LIBRARY_PATH环境变量
if(NOT DEFINED ENV{LD_LIBRARY_PATH})
    message(FATAL_ERROR "LD_LIBRARY_PATH environment variable is not set")
endif()
set(LD_LIB_PATH "$ENV{LD_LIBRARY_PATH}")

# 2. 分割路径列表并找到包含/vendors/的路径
string(REPLACE ":" ";" LD_LIB_LIST "${LD_LIB_PATH}")
set(TARGET_PATH "")
foreach(path ${LD_LIB_LIST})
    # 匹配包含/vendors/的路径（不区分位置）
    if(path MATCHES "/vendors/")
        set(TARGET_PATH "${path}")
        break()
    endif()
endforeach()

if(NOT TARGET_PATH)
    message(FATAL_ERROR "未在LD_LIBRARY_PATH中找到包含/vendors/的路径")
endif()
# 3. 提取/vendors/后面的第一级目录名
# 正则匹配/vendors/后的第一个目录（非/字符）
if(TARGET_PATH MATCHES "/vendors/([^/]+)")
    set(TARGET_SUBDIR "${CMAKE_MATCH_1}")
else()
    message(FATAL_ERROR "在路径${TARGET_PATH}中未找到/vendors/的直接子目录")
endif()

# 设置可执行文件名，并指定待运行算子文件*.cpp所在目录
add_executable(test_aclnn_conv3d_backprop_filter_v2
               test_aclnn_conv3d_backprop_filter_v2.cpp) 

# 设置ASCEND_PATH（CANN软件包目录，请根据实际路径修改）和INCLUDE_BASE_DIR（头文件目录）
if(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")      
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/latest")
endif()
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${INCLUDE_BASE_DIR}/aclnnop
    ${ASCEND_PATH}/opp/vendors/${TARGET_SUBDIR}/op_api/include
)

# 设置链接的库文件路径
target_link_libraries(test_aclnn_conv3d_backprop_filter_v2 PRIVATE
                      ${ASCEND_PATH}/lib64/libascendcl.so
                      ${ASCEND_PATH}/lib64/libnnopbase.so
                      ${ASCEND_PATH}/lib64/libopapi.so
                      ${ASCEND_PATH}/opp/vendors/${TARGET_SUBDIR}/op_api/lib/libcust_opapi.so
                      )

# 可执行文件在CMakeLists文件所在目录的bin目录下
install(TARGETS test_aclnn_conv3d_backprop_filter_v2 DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})