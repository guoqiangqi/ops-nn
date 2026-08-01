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
#   路线B：ApplyFtrl A5 基线无 op_api/aclnn 接口。本示例通过直接 #include 生产
#   RegBase kernel 头（op_kernel/arch35/apply_ftrl_regbase.h，__VEC_SCOPE__ MicroAPI）
#   在真机 Ascend950PR（dav-3510 / arch35）上下发被测生产 kernel，覆盖 bf16/fp16/fp32，
#   比对三路原地回写（var/accum/linear）与 CPU golden。
#
#   直调 harness 范式复用 tests/st / probe/probe_full_chain（已在 NPU 验证 3/3 dtype）。
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(apply_ftrl_example LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(ACL_LIB_DIR "$ENV{ASCEND_HOME_PATH}/lib64")

# atvoss 头文件根（apply_ftrl_tiling_data.h -> atvoss/elewise/elewise_base_struct.h）
set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/x86_64-linux/pkg_inc/op_common")
if(NOT EXISTS "${ATVOSS_INC_ROOT}/atvoss/elewise/elewise_base_struct.h")
    set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/op_common")
endif()

# 生产 kernel/tiling-data 头文件目录（被测代码）；示例位于 examples/kernel_direct_apply_ftrl，
# op_kernel 在 ../../../
set(OP_KERNEL_ARCH35 "${CMAKE_CURRENT_SOURCE_DIR}/../../op_kernel/arch35")

# 生产 RegBase kernel 头（apply_ftrl_regbase.h）在 __aicore__ 命名空间作用域使用
# AscendC::MicroAPI RegTensor / __VEC_SCOPE__，这些符号只在 DEVICE pass
# (__NPU_ARCH__==3510) 存在。把 kernel 封装编成独立 .asc TU，把生产头限定在设备 kernel TU；
# host 驱动 TU (apply_ftrl_example.asc) 仅前置声明 extern "C" 入口。
add_executable(apply_ftrl_example
    op_host/apply_ftrl_example.asc
    op_kernel/apply_ftrl_example_kernel.asc
)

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
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${OP_KERNEL_ARCH35}
    ${ATVOSS_INC_ROOT}
)

# [CONFIG] NPU 架构配置 - dav-3510: Ascend950PR / arch35 (RegBase VF, 本示例目标架构)
target_compile_options(apply_ftrl_example PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)

message(STATUS "apply_ftrl_example will be built for --npu-arch=dav-3510 (Ascend950PR / arch35)")
message(STATUS "  atvoss include root: ${ATVOSS_INC_ROOT}")
message(STATUS "  op_kernel/arch35   : ${OP_KERNEL_ARCH35}")
