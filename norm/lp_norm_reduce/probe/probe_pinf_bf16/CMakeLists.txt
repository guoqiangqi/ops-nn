# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# You should redistribute it and/or redistribute it under the conditions of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# lp_norm_reduce P_INF × bf16 × axes=空（全轴归约）Kernel 直调穿刺工程
#
# 编译模型（atvoss 框架约束，两阶段编译，标准算子工程同款原理，
# 姊妹穿刺 probe_p2_fp16_inner_axis 先例）：
#   阶段 1：kernel .asc 以 --aicore-only 纯 device 编译（__CCE_AICORE__ 全程定义，
#           atvoss 头的 #ifndef __CCE_AICORE__ 空宏重定义不触发）→ device binary .o
#           ——与主线 bf16 per-dtype binary 编译路径一致（DTYPE_X/DTYPE_Y=bfloat16 注入等价）
#   阶段 2：host .cpp 以纯 CXX 编译（g++），运行时经 aclrtBinaryLoadFromData →
#           aclrtBinaryGetFunction → aclrtLaunchKernelWithArgsArray 加载启动
#
# include 路径对齐标准算子工程（ops-nn FindOPBASE.cmake 同款根路径）：
#   pkg_inc/op_common  → "atvoss/..."（kernel 阶段）
#   include/op_common  → "op_kernel/platform_util.h" / "op_kernel/math_util.h"（kernel 阶段）
#   asc/include        → "kernel_operator.h" / "adv_api/..."（kernel 阶段，须显式指定
#                        以覆盖 bisheng 编译器内置的 /home/developer/Ascend/cann-9.1.0 旧路径）
# ============================================================================

cmake_minimum_required(VERSION 3.16)

project(lp_norm_reduce_probe LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

set(CANN_LINUX "$ENV{ASCEND_HOME_PATH}/x86_64-linux")

set(PROBE_KERNEL_SRC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lp_norm_reduce_probe_kernel.asc)
set(PROBE_KERNEL_O ${CMAKE_CURRENT_BINARY_DIR}/lp_norm_reduce_probe_kernel.aicore.o)

# ---------------------------------------------------------------------------
# 阶段 1：device kernel（--aicore-only，显式 9.2.0 include 路径防旧版 CANN 混入）
# ---------------------------------------------------------------------------
add_custom_command(
    OUTPUT ${PROBE_KERNEL_O}
    COMMAND $ENV{ASCEND_HOME_PATH}/bin/bisheng --asc-aicore-lang --npu-arch=dav-3510 --aicore-only
            -c ${PROBE_KERNEL_SRC}
            -I ${CANN_LINUX}/asc/include
            -I ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
            -I ${CANN_LINUX}/pkg_inc/op_common
            -I ${CANN_LINUX}/include/op_common
            -I ${CANN_LINUX}/include
            -o ${PROBE_KERNEL_O}
    DEPENDS ${PROBE_KERNEL_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lp_norm_reduce_probe_dag.h
            ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/lp_norm_reduce_probe_tiling.h
    COMMENT "aicore-only compile: lp_norm_reduce_probe_kernel.asc (P_INF x bf16)"
    VERBATIM
)
add_custom_target(probe_kernel_o DEPENDS ${PROBE_KERNEL_O})

# ---------------------------------------------------------------------------
# 阶段 2：host main（纯 CXX + ACL 手动 launch）
# ---------------------------------------------------------------------------
add_executable(lp_norm_reduce_probe op_host/lp_norm_reduce_probe.cpp)
add_dependencies(lp_norm_reduce_probe probe_kernel_o)

target_include_directories(lp_norm_reduce_probe PRIVATE
    ${CANN_LINUX}/include
    ${CANN_LINUX}/pkg_inc/op_common
)

target_link_directories(lp_norm_reduce_probe PRIVATE
    ${CANN_LINUX}/lib64
)

target_link_libraries(lp_norm_reduce_probe PRIVATE
    ascendcl
    dl
    m
)
