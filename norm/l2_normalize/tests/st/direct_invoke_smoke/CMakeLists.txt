# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# CMake 构建配置 - l2_normalize 迭代二整合冒烟（Kernel 直调，ascend950 / dav-3510）
#
# 目标：l2n_smoke —— 单一可执行文件，env 驱动（L2N_TMPL/L2N_DTYPE/L2N_SHAPE/...）
# 覆盖 5 个计算模板 × {fp16, fp32}；被测 kernel = 主线整合后模板零拷贝引用
# （op_kernel/arch35，A1-Main 迭代二整合产物；非穿刺副本）。
#
# 独立目录动机：tests/st/direct_invoke/ 由 ST 工程会话并行维护（l2n_st_* 穿刺
# 引用目标），本目录与其构建树互不干扰。
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(l2n_smoke LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

add_executable(l2n_smoke op_host/l2n_smoke.asc)

target_link_libraries(l2n_smoke PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(l2n_smoke PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    # 主线 kernel 源码目录（零拷贝引用：全部 arch35 模板头 + tiling data/key）
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_kernel/arch35
    $ENV{ASCEND_HOME_PATH}/include
)

# 目标架构：dav-3510（Ascend950 / DAV_3510，arch35）
target_compile_options(l2n_smoke PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
