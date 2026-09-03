# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details.
# You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License for the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# probe_multi_seg — l2_normalize MULTI_SEG（参考编码 7030）模板穿刺（Kernel 直调）
# 目标：ascend950 / DAV_3510（--npu-arch=dav-3510）
# 运行：CMAKE_ASC_RUN_MODE=sim 链接 camodel 仿真库（tools/simulator/dav_3510/lib）
# ============================================================================
cmake_minimum_required(VERSION 3.16)

# sim 模式：可执行文件直接链接 runtime_camodel / npu_drv_camodel（cannsim 仿真执行）
set(CMAKE_ASC_RUN_MODE "sim")
set(CMAKE_ASC_ARCHITECTURES "dav-3510")

find_package(ASC REQUIRED)

project(probe_multi_seg LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

add_executable(probe_multi_seg op_host/l2_normalize_multi_seg.asc)

target_link_libraries(probe_multi_seg PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(probe_multi_seg PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
)

# kernel_tiling/kernel_tiling.h（adv_api reduce 内部依赖）所在路径
target_include_directories(probe_multi_seg PRIVATE
    $ENV{ASCEND_HOME_PATH}/x86_64-linux/ascendc/include/highlevel_api
)

target_compile_options(probe_multi_seg PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:ASC>:-O2>
)
