# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.14)
set(DEMO_NAME demo_conv3dv2)
project(DEMO_NAME)

# 获取ascend 环境变量
set(ASCEND_HOME_PATH "$ENV{ASCEND_HOME_PATH}")
set(ASCEND_OPP_PATH "$ENV{ASCEND_OPP_PATH}")
message(STATUS ${ASCEND_HOME_PATH} )
message(STATUS ${ASCEND_OPP_PATH})

# 获取硬件架构
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    set(ARCH_DIR "x86_64-linux")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
    set(ARCH_DIR "aarch64-linux")
else()
    message(FATAL_ERROR "Unsupported architecture: ${CMAKE_SYSTEM_PROCESSOR}")
endif()
message(STATUS "ARCH_DIR = ${ARCH_DIR}")

# 源文件
file(GLOB DEMO_SOURCES  ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
# file(GLOB DEMO_SOURCES  ${CMAKE_CURRENT_SOURCE_DIR}/conv3d_v2.cpp)

add_executable(${DEMO_NAME} ${DEMO_SOURCES})

# 编译选项
target_compile_options(${DEMO_NAME} PRIVATE
    --npu-soc=Ascend910_9589
    # --npu-soc=Ascend910B2
    -g -O0 -gdwarf-4
    -xasc
)
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)

set(CONV3D_V2_OP_HOST ${CMAKE_CURRENT_SOURCE_DIR}/../../op_host)
set(CONV3D_V2_OP_KERNEL ${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel)
set(CONV_COMMON ${CMAKE_CURRENT_SOURCE_DIR}/../../../common)
set(OPS_NN ${CMAKE_CURRENT_SOURCE_DIR}/../../../..)

target_include_directories(${DEMO_NAME} PRIVATE 
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ASCEND_HOME_PATH}/${ARCH_DIR}/include
    ${CONV3D_V2_OP_HOST}/op_tiling
    ${CONV3D_V2_OP_HOST}/op_tiling/arch35
    ${CONV_COMMON}/op_host/op_tiling/arch35
    ${CONV_COMMON}/inc                              # kernel 引入
    ${CONV_COMMON}/op_kernel/arch35/                # kernel 引入
    ${OPS_NN}                                       # kernel 引入
    ${CONV3D_V2_OP_KERNEL}                          # kernel 引入
    ${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/conv3d_v2_apt
    ${ASCEND_HOME_PATH}/opp/built-in/op_impl/ai_core/tbe/impl/ascendc/conv3d_v2_apt/arch35
)

target_link_directories(${DEMO_NAME} PRIVATE 
    ${ASCEND_HOME_PATH}/${ARCH_DIR}/lib64
    ${ASCEND_OPP_PATH}/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64
)

target_link_libraries(${DEMO_NAME} liboptiling.so -ltiling_api -lplatform -lregister -lascendcl ${CMAKE_DL_LIBS} -lm -lstdc++)
