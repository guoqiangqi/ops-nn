# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for ApplyAdamD ST test (C++ native)
cmake_minimum_required(VERSION 3.10)
project(apply_adam_d_st_test CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Mock: CPU golden 自测（route=st_cpp，无需 NPU，本开发任务）
# Real: GE 图模式 NPU 执行（route=st_real，经 custom_opp 的 op_host/op_kernel 产物 libcust*.so）
option(USE_MOCK "Build CPU-golden self-test (st_cpp), no NPU required" OFF)

if(USE_MOCK)
    add_definitions(-DST_USE_MOCK)
    message(STATUS "[ApplyAdamD ST] MOCK mode: CPU golden self-test (route=st_cpp), no NPU.")
else()
    message(STATUS "[ApplyAdamD ST] REAL mode: GE graph-mode (GEIR) on NPU (route=st_real).")
endif()

add_executable(test_apply_adam_d test_apply_adam_d.cpp)

if(NOT USE_MOCK)
    # Real 模式：ApplyAdamD 无 aclnn → 经 GE 图模式（GEIR）下发自定义算子包 custom_opp。
    # 依赖 GE/graph 头与运行时，以及 op_host(infershape+tiling) / op_kernel(apply_adam_d) 的
    # custom_opp vendor 产物（libcust_op_proto.so / libcust_opmaster.so 等）。
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ASCEND_HOME_PATH not set; source <ascend>/set_env.sh first (Real mode).")
    endif()
    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})

    target_include_directories(test_apply_adam_d PRIVATE
        ${CANN_ROOT}/include
        ${CANN_ROOT}/include/graph
        ${CANN_ROOT}/include/ge
    )

    # custom_opp（op_host / op_kernel 安装产物）库查找：libcust*.so
    find_library(CUST_OP_PROTO_LIB
        NAMES cust_op_proto cust_opsproto
        PATHS
            ${CANN_ROOT}/opp/vendors/apply_adam_d_custom/op_proto/lib
            ${CANN_ROOT}/opp/vendors/apply_adam_d_custom/op_graph/lib
            /usr/local/Ascend/opp/vendors/apply_adam_d_custom/op_proto/lib
    )
    if(NOT CUST_OP_PROTO_LIB)
        message(WARNING "custom_opp libcust*.so (op_host/op_proto) not found; install custom op package first.")
    endif()

    target_link_libraries(test_apply_adam_d
        ${CANN_ROOT}/lib64/libgraph.so
        ${CANN_ROOT}/lib64/libge_runner.so
        ${CUST_OP_PROTO_LIB}
    )
endif()

install(TARGETS test_apply_adam_d DESTINATION bin)
