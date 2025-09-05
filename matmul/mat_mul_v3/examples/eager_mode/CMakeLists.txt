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

# 设置可执行文件名，并指定待运行算子文件*.cpp所在目录
add_executable(test_aclnn_addmm_aclnninplace_addmm
               test_aclnn_addmm_aclnninplace_addmm.cpp)
add_executable(test_aclnn_matmul_weight_nz_910_95
               test_aclnn_matmul_weight_nz_910_95.cpp)
add_executable(test_aclnn_matmul_weight_nz_at
               test_aclnn_matmul_weight_nz_at.cpp)
add_executable(test_aclnn_matmul
               test_aclnn_matmul.cpp)
add_executable(test_aclnn_mm
               test_aclnn_mm.cpp)

# 设置ASCEND_PATH（CANN软件包目录，请根据实际路径修改）和INCLUDE_BASE_DIR（头文件目录）
if(NOT "$ENV{ASCEND_CUSTOM_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_CUSTOM_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()
set(INCLUDE_BASE_DIR "${ASCEND_PATH}/include")
include_directories(
    ${INCLUDE_BASE_DIR}
    ${INCLUDE_BASE_DIR}/aclnn
)

# 设置链接的库文件路径
set(target_libraries    ${ASCEND_PATH}/lib64/libascendcl.so
                        ${ASCEND_PATH}/lib64/libnnopbase.so
                        ${ASCEND_PATH}/lib64/libopapi.so)
target_link_libraries(test_aclnn_addmm_aclnninplace_addmm PRIVATE ${target_libraries})
target_link_libraries(test_aclnn_matmul_weight_nz_910_95 PRIVATE ${target_libraries})
target_link_libraries(test_aclnn_matmul_weight_nz_at PRIVATE ${target_libraries})
target_link_libraries(test_aclnn_matmul PRIVATE ${target_libraries})
target_link_libraries(test_aclnn_mm PRIVATE ${target_libraries})

# 可执行文件在CMakeLists文件所在目录的bin目录下
install(TARGETS test_aclnn_addmm_aclnninplace_addmm DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
install(TARGETS test_aclnn_matmul_weight_nz_910_95 DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
install(TARGETS test_aclnn_matmul_weight_nz_at DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
install(TARGETS test_aclnn_matmul DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})
install(TARGETS test_aclnn_mm DESTINATION ${CMAKE_RUNTIME_OUTPUT_DIRECTORY})