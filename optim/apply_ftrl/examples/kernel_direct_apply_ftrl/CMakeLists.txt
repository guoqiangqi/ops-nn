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
# CMake build config — ApplyFtrl 调用示例（kernel 直调）
# ----------------------------------------------------------------------------
#   直调流程的 op_host / op_kernel 代码已收敛到 optim/apply_ftrl/pta/（唯一实现），
#   本示例不再自带副本，直接编译 pta 的 .asc 源，产出 CLI 可执行 apply_ftrl_direct，
#   在真机 Ascend950PR（dav-3510 / arch35）上下发被测生产 RegBase kernel，覆盖
#   bf16/fp16/fp32，比对三路原地回写（var/accum/linear）与 CPU golden。
# ============================================================================

cmake_minimum_required(VERSION 3.16)

# 本示例是本地开发/测试工具（kernel 直调 CLI harness），只在 Ascend950PR（dav-3510 /
# arch35）真机验证，不进上库编包流程。ops-nn 编包时 cmake/func.cmake::add_op_subdirectory
# 会 glob 算子子目录并 add_subdirectory examples/ → 本目录，若不拦截，本示例会随包编译，
# 其硬编码的 --npu-arch=dav-3510 在非 950 SoC（如 kirinx90）的 bisheng 上
# `error: unsupported option '--npu-arch=dav-3510'` 导致整包失败。standalone 构建
# （run.sh 直接 `cmake <kernel_direct_apply_ftrl>`）时本目录为顶层，
# CMAKE_SOURCE_DIR == 本目录，正常构建；被 ops-nn 顶层 add_subdirectory 拉入时两者不等，
# 直接 return，不产出任何 target。
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(STATUS "apply_ftrl/examples/kernel_direct: skipped in package build (dev/test-only, not packaged)")
    return()
endif()

find_package(ASC REQUIRED)

project(apply_ftrl_example LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

# atvoss 头文件根（kernel 头依赖 atvoss/elewise）
set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/x86_64-linux/pkg_inc/op_common")
if(NOT EXISTS "${ATVOSS_INC_ROOT}/atvoss/elewise/elewise_base_struct.h")
    set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/op_common")
endif()

# 生产 kernel/tiling-data 头目录（被测代码）与 pta 直调源目录
set(OP_KERNEL_ARCH35 "${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel/arch35")
set(PTA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../pta")

# 直接编译 pta 单一实现的三个 .asc（CLI main + <<<>>> dispatch + device kernel）。
add_executable(apply_ftrl_example
    ${PTA_DIR}/op_host/apply_ftrl_direct.asc
    ${PTA_DIR}/op_host/apply_ftrl_launch.asc
    ${PTA_DIR}/op_kernel/apply_ftrl_direct_kernel.asc
)
# CLI 二进制统一命名 apply_ftrl_direct（run.sh 依赖此名）。
set_target_properties(apply_ftrl_example PROPERTIES OUTPUT_NAME apply_ftrl_direct)

target_link_libraries(apply_ftrl_example PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
)

target_include_directories(apply_ftrl_example PRIVATE
    ${PTA_DIR}/op_host
    ${OP_KERNEL_ARCH35}
    ${ATVOSS_INC_ROOT}
)

# [CONFIG] NPU 架构配置 - dav-3510: Ascend950PR / arch35 (RegBase VF, 本示例目标架构)
target_compile_options(apply_ftrl_example PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)

message(STATUS "apply_ftrl_example -> apply_ftrl_direct (pta 直调源) for --npu-arch=dav-3510 (Ascend950PR / arch35)")
message(STATUS "  atvoss include root: ${ATVOSS_INC_ROOT}")
message(STATUS "  op_kernel/arch35   : ${OP_KERNEL_ARCH35}")
message(STATUS "  pta 直调源目录     : ${PTA_DIR}")
