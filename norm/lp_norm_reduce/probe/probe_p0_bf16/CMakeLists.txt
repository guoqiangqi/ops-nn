# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# You may refer to the License for details on how to use this file.
# You should also redistribute it and/or redistribute it under the conditions of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# lp_norm_reduce P0 × bfloat16 × axes=空（全轴归约）Kernel 直调穿刺工程
#
# 框架套用姊妹穿刺 probe_p2_fp32_fullaxis（prelude 头方案，bisheng ASC __vector__
# 直调 + <<<>>> 单阶段编译），DAG 替换为 P0 非零计数分支（Compare EQ + Select），
# dtype 实例化 bfloat16_t（升 fp32 计算链）。
#
# Kernel 复用 atvoss ReduceSch 归约模板框架（DESIGN.md §3.1 技术路线），
# include 路径对齐标准算子工程（ops-nn FindOPBASE.cmake 同款根路径）：
#   pkg_inc/op_common  → "atvoss/..."
#   include/op_common  → "op_kernel/platform_util.h" / "op_kernel/math_util.h"
#   include            → acl / version 头
# ============================================================================

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(lp_norm_reduce_probe LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(CANN_LINUX "$ENV{ASCEND_HOME_PATH}/x86_64-linux")

add_executable(lp_norm_reduce_probe op_host/lp_norm_reduce_probe.asc)

target_include_directories(lp_norm_reduce_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${CANN_LINUX}/pkg_inc/op_common
    ${CANN_LINUX}/include/op_common
    ${CANN_LINUX}/include
)

target_link_libraries(lp_norm_reduce_probe PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
    ascendcl
    ascendc_runtime
    runtime
)

# 目标架构：Ascend 950PR（DAV_3510 / arch35，平台隔离红线：仅 950）
target_compile_options(lp_norm_reduce_probe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
