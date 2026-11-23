# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the License for the specific language governing permissions and limitations under the License.
# ----------------------------------------------------------------------------

# Conv3Dv2Probe: conv3dv2 通路拆解探针工程(AscendC <<<>>> 直调, 无 aclnn/libopapi 依赖)
# 模板来源: AicStlPort/demo_addop(已在 950PR 验证)

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)
project(Conv3Dv2Probe LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 架构目录探测(与 demo_addop 一致)
if(EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
    set(ARCH_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
else()
    set(ARCH_DIR "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
endif()

add_executable(conv3dprobe op_host/probe_main.asc)

target_include_directories(conv3dprobe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ARCH_DIR}/include
    $ENV{ASCEND_HOME_PATH}/include          # host 侧 fp16_t.h 等位于 aclnn/opdev/
)

target_link_directories(conv3dprobe PRIVATE
    ${ARCH_DIR}/lib64
    $ENV{ASCEND_HOME_PATH}/lib64
)

target_link_libraries(conv3dprobe PRIVATE
    ascendcl tiling_api register platform unified_dlog dl m graph_base
)

# Ascend950 (DAV_3510) 目标架构; CXX 侧与 CANN 预编译库 ABI 对齐
target_compile_options(conv3dprobe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_USE_CXX11_ABI=0>
)
