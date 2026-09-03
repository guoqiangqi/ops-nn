# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for l2_normalize ST test（GE IR / registry invoke；无 aclnn 接口）
#
#   Mock（-DUSE_MOCK=ON）: 无 NPU/CANN 依赖 —— CPU golden 自测 + numpy 独立参考对拍 + 管线演练
#   Real（默认）        : GE IR 构图 + ge::Session::RunGraph（registry invoke），需 CANN + 算子包部署
cmake_minimum_required(VERSION 3.10)
project(test_geir_l2_normalize)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Mock 模式：无 NPU/CANN，仅 CPU golden + 独立参考对拍" OFF)

if(USE_MOCK)
    add_definitions(-DUSE_MOCK)
    message(STATUS "Building with MOCK - CPU golden + fixture cross-check, no NPU/CANN needed")
else()
    message(STATUS "Building with REAL - GE IR graph + registry invoke on NPU")

    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH 未设置！请先 source CANN 安装目录下 set_env.sh"
                            "（如 source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh）")
    endif()
    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
    if(NOT EXISTS "${CANN_ROOT}/include/graph/graph.h")
        message(FATAL_ERROR "ERROR: ${CANN_ROOT}/include/graph/graph.h 不存在，请检查 CANN 安装")
    endif()

    # GE IR 头文件（graph.h / ge_api.h / array_ops.h）
    find_path(GE_GRAPH_INCLUDE_DIR NAMES graph.h PATHS ${CANN_ROOT}/include/graph REQUIRED)
    find_path(GE_API_INCLUDE_DIR NAMES ge_api.h PATHS ${CANN_ROOT}/include/ge REQUIRED)
    find_path(GE_PROTO_INCLUDE_DIR NAMES array_ops.h
        PATHS ${CANN_ROOT}/opp/built-in/op_proto/inc ${CANN_ROOT}/opp/built-in/op_graph/inc REQUIRED)

    # GE IR 动态库（libgraph / libge_runner，兼容多种安装布局）
    find_library(GRAPH_LIBRARY graph
        PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
    find_library(GE_RUNNER_LIBRARY ge_runner
        PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
    find_library(GE_COMPILER_LIBRARY ge_compiler
        PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
    find_library(GRAPH_BASE_LIBRARY graph_base
        PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
    if(NOT GRAPH_LIBRARY OR NOT GE_RUNNER_LIBRARY)
        message(FATAL_ERROR "ERROR: 未找到 GE IR 依赖库（libgraph/libge_runner），请检查 CANN 安装")
    endif()
    message(STATUS "CANN_ROOT: ${CANN_ROOT}")
    message(STATUS "libgraph: ${GRAPH_LIBRARY}")
    message(STATUS "libge_runner: ${GE_RUNNER_LIBRARY}")
endif()

add_executable(test_geir_l2_normalize test_geir_l2_normalize.cpp)

# 设备行为探测战役（spec pending_device_probes；无 golden 断言，仅记录行为）
add_executable(probe_l2_normalize probe/probe_l2_normalize.cpp)
add_executable(negative_l2_normalize probe/negative_l2_normalize.cpp)
add_executable(dyn_l2_normalize probe/dyn_l2_normalize.cpp)

if(NOT USE_MOCK)
    target_include_directories(test_geir_l2_normalize PRIVATE
        ${GE_GRAPH_INCLUDE_DIR}
        ${GE_API_INCLUDE_DIR}
        ${GE_PROTO_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../op_graph   # l2_normalize_proto.h（算子自带 REG_OP）
        ${CANN_ROOT}/include
    )
    target_link_libraries(test_geir_l2_normalize PRIVATE ${GRAPH_LIBRARY} ${GE_RUNNER_LIBRARY})
    target_include_directories(probe_l2_normalize PRIVATE
        ${GE_GRAPH_INCLUDE_DIR}
        ${GE_API_INCLUDE_DIR}
        ${GE_PROTO_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../op_graph
        ${CANN_ROOT}/include
    )
    target_link_libraries(probe_l2_normalize PRIVATE ${GRAPH_LIBRARY} ${GE_RUNNER_LIBRARY})
    target_include_directories(negative_l2_normalize PRIVATE
        ${GE_GRAPH_INCLUDE_DIR}
        ${GE_API_INCLUDE_DIR}
        ${GE_PROTO_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../op_graph
        ${CANN_ROOT}/include
    )
    target_link_libraries(negative_l2_normalize PRIVATE ${GRAPH_LIBRARY} ${GE_RUNNER_LIBRARY})
    target_include_directories(dyn_l2_normalize PRIVATE
        ${GE_GRAPH_INCLUDE_DIR}
        ${GE_API_INCLUDE_DIR}
        ${GE_PROTO_INCLUDE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../../op_graph
        ${CANN_ROOT}/include
    )
    target_link_libraries(dyn_l2_normalize PRIVATE ${GRAPH_LIBRARY} ${GE_RUNNER_LIBRARY})
    if(GE_COMPILER_LIBRARY)
        target_link_libraries(test_geir_l2_normalize PRIVATE ${GE_COMPILER_LIBRARY})
        target_link_libraries(probe_l2_normalize PRIVATE ${GE_COMPILER_LIBRARY})
        target_link_libraries(negative_l2_normalize PRIVATE ${GE_COMPILER_LIBRARY})
        target_link_libraries(dyn_l2_normalize PRIVATE ${GE_COMPILER_LIBRARY})
    endif()
    if(GRAPH_BASE_LIBRARY)
        target_link_libraries(test_geir_l2_normalize PRIVATE ${GRAPH_BASE_LIBRARY})
        target_link_libraries(probe_l2_normalize PRIVATE ${GRAPH_BASE_LIBRARY})
        target_link_libraries(negative_l2_normalize PRIVATE ${GRAPH_BASE_LIBRARY})
        target_link_libraries(dyn_l2_normalize PRIVATE ${GRAPH_BASE_LIBRARY})
    endif()
endif()

install(TARGETS test_geir_l2_normalize probe_l2_normalize negative_l2_normalize dyn_l2_normalize DESTINATION bin)
