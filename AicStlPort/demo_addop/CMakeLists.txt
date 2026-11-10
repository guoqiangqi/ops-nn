# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
# ----------------------------------------------------------------------------------------------------------

# add_demo - AscendC Kernel 直调对照 demo（Ascend950 / dav-3510）
# 构建前提: source <CANN>/set_env.sh (需 ASCEND_HOME_PATH)

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(add_demo LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

# arch 目录自动探测(aarch64-linux / x86_64-linux)
if(EXISTS "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
    set(ARCH_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux")
else()
    set(ARCH_DIR "$ENV{ASCEND_HOME_PATH}/x86_64-linux")
endif()

add_executable(add_demo op_host/add_demo.asc)

target_include_directories(add_demo PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ARCH_DIR}/include
)

target_link_directories(add_demo PRIVATE
    ${ARCH_DIR}/lib64
    $ENV{ASCEND_HOME_PATH}/lib64
)

target_link_libraries(add_demo PRIVATE
    ascendcl
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

# Ascend950 (DAV_3510) 目标架构
target_compile_options(add_demo PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:CXX>:-D_GLIBCXX_USE_CXX11_ABI=0>
)
