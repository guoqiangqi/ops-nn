# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for the L2Normalize GE IR example (registry invoke; no aclnn interface).
#
# Requires CANN environment: source <cann>/set_env.sh and the vendor package env
# (vendors/custom_nn/bin/set_env.bash) before running.
cmake_minimum_required(VERSION 3.10)
project(test_geir_l2_normalize)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH is not set! Source the CANN environment first, e.g. "
                        "source /workspace/cannbot-debug/L2Normalize/Ascend/cann-9.2.0/set_env.sh")
endif()
set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
if(NOT EXISTS "${CANN_ROOT}/include/graph/graph.h")
    message(FATAL_ERROR "ERROR: ${CANN_ROOT}/include/graph/graph.h not found, check the CANN installation")
endif()

# GE IR headers (graph.h / ge_api.h / array_ops.h)
find_path(GE_GRAPH_INCLUDE_DIR NAMES graph.h PATHS ${CANN_ROOT}/include/graph REQUIRED)
find_path(GE_API_INCLUDE_DIR NAMES ge_api.h PATHS ${CANN_ROOT}/include/ge REQUIRED)
find_path(GE_PROTO_INCLUDE_DIR NAMES array_ops.h
    PATHS ${CANN_ROOT}/opp/built-in/op_proto/inc ${CANN_ROOT}/opp/built-in/op_graph/inc REQUIRED)

# GE IR libraries (libgraph / libge_runner, multiple install layouts supported)
find_library(GRAPH_LIBRARY graph
    PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
find_library(GE_RUNNER_LIBRARY ge_runner
    PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
find_library(GE_COMPILER_LIBRARY ge_compiler
    PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
find_library(GRAPH_BASE_LIBRARY graph_base
    PATHS ${CANN_ROOT}/lib64 ${CANN_ROOT}/aarch64-linux/lib64 ${CANN_ROOT}/compiler/lib64/stub)
if(NOT GRAPH_LIBRARY OR NOT GE_RUNNER_LIBRARY)
    message(FATAL_ERROR "ERROR: GE IR libraries (libgraph/libge_runner) not found, check the CANN installation")
endif()
message(STATUS "CANN_ROOT: ${CANN_ROOT}")
message(STATUS "libgraph: ${GRAPH_LIBRARY}")
message(STATUS "libge_runner: ${GE_RUNNER_LIBRARY}")

add_executable(test_geir_l2_normalize test_geir_l2_normalize.cpp)

target_include_directories(test_geir_l2_normalize PRIVATE
    ${GE_GRAPH_INCLUDE_DIR}
    ${GE_API_INCLUDE_DIR}
    ${GE_PROTO_INCLUDE_DIR}
    ${CANN_ROOT}/include
)
target_link_libraries(test_geir_l2_normalize PRIVATE ${GRAPH_LIBRARY} ${GE_RUNNER_LIBRARY})
if(GE_COMPILER_LIBRARY)
    target_link_libraries(test_geir_l2_normalize PRIVATE ${GE_COMPILER_LIBRARY})
endif()
if(GRAPH_BASE_LIBRARY)
    target_link_libraries(test_geir_l2_normalize PRIVATE ${GRAPH_BASE_LIBRARY})
endif()

install(TARGETS test_geir_l2_normalize DESTINATION bin)
