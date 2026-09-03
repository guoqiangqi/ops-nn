# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# All rights reserved.
#
# CMake 构建配置 - l2_normalize ST 直调联调（Kernel 直调，ascend950 / dav-3510）
# 迭代一：l2n_arfullload（主线 AR_FULLLOAD kernel 零拷贝引用，fp16）
# 迭代二：全路由 × 双 dtype ——
#   l2n_arfullload / l2n_arfullload_fp32    主线 AR_FULLLOAD（op_kernel/arch35 零拷贝）
#   l2n_st_routes / l2n_st_routes_fp32      主线 ELEWISE / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG
#                                          四路由统一 harness（op_kernel/arch35 零拷贝；
#                                          Host tiling = 主线 l2_normalize_tiling.cpp 公式复刻，
#                                          判定表 auto 路由，AR_FULLLOAD 领域 exit 3 交给专用 harness）
# 迭代二背景：主线非 AR 模板由 a1_main 整合完成（PLAN 迭代二），本 harness 直测正式实现。
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(l2n_st_direct_invoke LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(_ST_LINK_LIBS tiling_api register platform unified_dlog dl m graph_base)
set(_ST_CANN_INC "$ENV{ASCEND_HOME_PATH}/include")
set(_OP_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../..) # norm/l2_normalize（tests/st/direct_invoke 起三层）
set(_MAINLINE_KERNEL ${_OP_DIR}/op_kernel/arch35)

# 目标生成函数：add_st_route(<target> <src> <inc-dir-list> [defs...])
function(add_st_route target src inc_dirs)
    add_executable(${target} ${src})
    target_link_libraries(${target} PRIVATE ${_ST_LINK_LIBS})
    target_include_directories(${target} PRIVATE
        ${inc_dirs}
        ${CMAKE_CURRENT_SOURCE_DIR}/op_host
        ${_ST_CANN_INC}
    )
    target_compile_options(${target} PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    )
    if(ARGN)
        target_compile_definitions(${target} PRIVATE ${ARGN})
    endif()
endfunction()

# ============================================================================
# AR_FULLLOAD：主线 kernel 零拷贝（迭代一 harness 扩展 fp32 变体）
# ============================================================================
set(AR_INC ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel ${_MAINLINE_KERNEL})
add_st_route(l2n_arfullload op_host/l2n_arfullload.asc "${AR_INC}")
add_st_route(l2n_arfullload_fp32 op_host/l2n_arfullload.asc "${AR_INC}" L2N_ST_FP32)

# ============================================================================
# ELEWISE / AR_SPLIT_D / ARA_STRIDED / MULTI_SEG 四路由统一 harness（主线零拷贝）
# ============================================================================
add_st_route(l2n_st_routes op_host/l2n_st_routes.asc "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel;${_MAINLINE_KERNEL}")
add_st_route(l2n_st_routes_fp32 op_host/l2n_st_routes.asc
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel;${_MAINLINE_KERNEL}" L2N_ST_FP32)
