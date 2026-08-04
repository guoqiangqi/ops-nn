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
# CMake build config — apply_ftrl ST (graph/kernel 直调).
# ----------------------------------------------------------------------------
#   Route: DESIGN v1.1 — ApplyFtrl A5 baseline has NO op_api/aclnn interface.
#   ST verifies the PRODUCTION RegBase kernel (op_kernel/arch35/apply_ftrl_regbase.h,
#   __VEC_SCOPE__ MicroAPI) on real Ascend950PR (dav-3510 / arch35) by directly
#   #include-ing the kernel header — the被测代码即为在测代码 — across bf16/fp16/fp32,
#   comparing three in-place writeback tensors (var/accum/linear) vs CPU golden.
#
#   Harness pattern reused from probe/probe_full_chain (validated 3/3 dtype on NPU).
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(apply_ftrl_st LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

# atvoss 头文件根（apply_ftrl_tiling_data.h -> atvoss/elewise/elewise_base_struct.h）
set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/x86_64-linux/pkg_inc/op_common")
if(NOT EXISTS "${ATVOSS_INC_ROOT}/atvoss/elewise/elewise_base_struct.h")
    set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/op_common")
endif()

# 生产 kernel/tiling-data 头文件目录（被测代码）；ST 位于 tests/st，op_kernel 在 ../../
set(OP_KERNEL_ARCH35 "${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel/arch35")

# The production RegBase kernel header (apply_ftrl_regbase.h) uses AscendC::MicroAPI
# RegTensor / __VEC_SCOPE__ at __aicore__ namespace scope. Those symbols only exist
# in the DEVICE pass (__NPU_ARCH__==3510). Compile the kernel wrapper as its OWN .asc
# translation unit so the production header is confined to the device kernel TU; the
# host driver TU (apply_ftrl_st.asc) only forward-declares the extern "C" entries.
add_executable(apply_ftrl_st
    op_host/apply_ftrl_st.asc
    op_kernel/apply_ftrl_st_kernel.asc
)

target_link_libraries(apply_ftrl_st PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(apply_ftrl_st PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${OP_KERNEL_ARCH35}
    ${ATVOSS_INC_ROOT}
)

# [CONFIG] NPU 架构配置 - dav-3510: Ascend950PR / arch35 (RegBase VF, 本 ST 目标架构)
target_compile_options(apply_ftrl_st PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)

message(STATUS "apply_ftrl_st executable will be built for --npu-arch=dav-3510 (Ascend950PR / arch35)")
message(STATUS "  atvoss include root: ${ATVOSS_INC_ROOT}")
message(STATUS "  op_kernel/arch35   : ${OP_KERNEL_ARCH35}")
