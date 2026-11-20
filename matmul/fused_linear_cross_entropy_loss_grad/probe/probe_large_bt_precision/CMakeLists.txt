# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details when using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# probe_large_bt_precision — Ascend C Kernel 直调（Ascend 950PR / dav-3510）
# 单 TU 形态（host .asc include kernel .asc，probe_highperf_bf16_int64 实证构建口径）：
#   __vector__ 更新链/U 物化 + __cube__ dgrad/wgrad 双 GEMM（fp16 高性能模式，大 BT 大 K 规约）
# ============================================================================

cmake_minimum_required(VERSION 3.16)

if(DEFINED ENV{ASCEND_HOME_PATH})
    set(ASCEND_DIR "$ENV{ASCEND_HOME_PATH}")
else()
    set(ASCEND_DIR "/usr/local/Ascend/cann-9.0.1")
endif()
message(STATUS "Ascend toolkit path: ${ASCEND_DIR}")
set(CMAKE_PREFIX_PATH ${ASCEND_DIR}/)

find_package(ASC REQUIRED)

project(probe_flceg_largebt LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)

add_executable(probe_flceg_largebt op_host/flceg_largebt_host.asc)

target_include_directories(probe_flceg_largebt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_DIR}/x86_64-linux/include
)

target_link_libraries(probe_flceg_largebt PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

# 目标架构：DAV_3510（Ascend 950PR / 950DT，A5）
target_compile_options(probe_flceg_largebt PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
