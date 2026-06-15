# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CMake 构建 — ApplyFtrl fp32 直算穿刺（NPU Kernel 直调，真实运行主线 kernel）
#   复用主线 op_kernel/apply_ftrl.h；目标架构 dav-2201 (Ascend910B)
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(apply_ftrl_probe LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

# 主线 op_kernel 目录（apply_ftrl.h / apply_ftrl_tiling_data.h / apply_ftrl_tiling_key.h）。
# probe/apply_ftrl_fp32_direct/ -> ../../op_kernel
get_filename_component(MAINLINE_OP_KERNEL_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel" ABSOLUTE)

add_executable(apply_ftrl_probe op_host/apply_ftrl_probe.asc)

target_link_libraries(apply_ftrl_probe PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(apply_ftrl_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${MAINLINE_OP_KERNEL_DIR}
)

# Ascend910B (Atlas A2/A3) -> DAV_2201
target_compile_options(apply_ftrl_probe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)
