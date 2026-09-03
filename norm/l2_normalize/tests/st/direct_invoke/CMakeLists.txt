# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# CMake 构建配置 - l2_normalize AR_FULLLOAD 直调联调（Kernel 直调，ascend950 / dav-3510）
# 目标：可执行文件 l2n_arfullload（Host main + Kernel <<<>>> 直调，cannsim 仿真运行）
#
# 被测 kernel = 主线源码零拷贝引用（target_include_directories 指向
# ../../../op_kernel/arch35，主线 kernel 头一行不改；非 .asc 副本）。
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(l2n_arfullload LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

# ============================================================================
# Target: 可执行文件（直调验证）
# ============================================================================
add_executable(l2n_arfullload op_host/l2n_arfullload.asc)

target_link_libraries(l2n_arfullload PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(l2n_arfullload PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    # 主线 kernel 源码目录（零拷贝引用：l2_normalize_regbase_ar_full_load.h /
    # l2_normalize_regbase_common.h / l2_normalize_tiling_data.h）
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel/arch35
    $ENV{ASCEND_HOME_PATH}/include
)

# 目标架构：dav-3510（Ascend950 / DAV_3510，arch35）
target_compile_options(l2n_arfullload PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
