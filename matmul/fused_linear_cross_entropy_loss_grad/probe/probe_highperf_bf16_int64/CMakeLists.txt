# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# CMake 构建配置 — 模板穿刺 probe_highperf_bf16_int64（Kernel 直调，DAV_3510 / Ascend950PR）
# 参考模板：ascendc-direct-invoke-template add_custom（结构）+ asc-devkit matmul_high_performance
# （`__global__ __cube__` + AscendC::Matmul 直调形态，该样例显式支持 dav-3510）
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(probe_flceg_bf16 LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

add_executable(probe_flceg_bf16 op_host/probe_main.asc)

target_include_directories(probe_flceg_bf16 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    $ENV{ASCEND_HOME_PATH}/x86_64-linux/include
)

target_link_libraries(probe_flceg_bf16 PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

# 目标架构：DAV_3510（Ascend 950PR / Ascend 950DT，A5）
target_compile_options(probe_flceg_bf16 PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
