# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CMake 构建配置 - l2_normalize AR_SPLIT_D 穿刺（Kernel 直调，ascend950 / dav-3510）
# 目标：可执行文件 l2n_split_d（Host main + Kernel <<<>>> 直调）
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(l2n_split_d LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

# ============================================================================
# Target: 可执行文件（直调验证）
# ============================================================================
add_executable(l2n_split_d op_host/l2n_split_d.asc)

target_link_libraries(l2n_split_d PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(l2n_split_d PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    $ENV{ASCEND_HOME_PATH}/include
)

# 目标架构：dav-3510（Ascend950 / DAV_3510，arch35）
target_compile_options(l2n_split_d PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
