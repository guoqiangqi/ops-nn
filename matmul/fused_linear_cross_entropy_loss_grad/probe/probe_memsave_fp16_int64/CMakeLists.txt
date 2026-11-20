# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on using this file in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# probe_memsave_fp16_int64 — Ascend C Kernel 直调（Ascend 950PR / dav-3510）
# 3 kernel TU（cube×2 + vector×1）+ host main，均以 ASC 语言编译（bisheng host/device 双模式）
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

project(flceg_memsave_probe LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# include 根：
#   ${ASCEND_DIR}/include                                              —— host 框架头（register/ 等）
#   ${ASCEND_DIR}/x86_64-linux/include                                 —— acl/acl.h
#   ${ASCEND_DIR}/x86_64-linux/asc/include                             —— kernel_operator.h / adv_api 树
#   ${ASCEND_DIR}/x86_64-linux/ascendc/include/highlevel_api           —— lib/matmul_intf.h、kernel_tiling/
#                                                                          tiling/matrix|platform/（host+kernel 共用）
set(ASC_INC "${ASCEND_DIR}/x86_64-linux/asc/include")
set(HLAPI_INC "${ASCEND_DIR}/x86_64-linux/ascendc/include/highlevel_api")

add_executable(flceg_memsave_probe
    op_host/flceg_memsave_probe_host.cpp
    op_kernel/flceg_fwd_gemm_kernel.asc
    op_kernel/flceg_vector_kernel.asc
    op_kernel/flceg_bwd_gemm_kernel.asc
)

target_include_directories(flceg_memsave_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASCEND_DIR}/include
    ${ASCEND_DIR}/x86_64-linux/include
    ${ASC_INC}
    ${HLAPI_INC}
)

target_link_directories(flceg_memsave_probe PRIVATE ${ASCEND_DIR}/lib64)

target_link_libraries(flceg_memsave_probe PRIVATE
    tiling_api
    register
    platform
    ascendcl
    ascendc_runtime
    unified_dlog
    graph_base
    c_sec
    mmpa
    profapi
    runtime
    dl
    m
)

target_compile_options(flceg_memsave_probe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:ASC>:-w>
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
)
