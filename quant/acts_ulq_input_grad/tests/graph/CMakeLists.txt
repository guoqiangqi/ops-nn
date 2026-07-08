# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# GE IR graph-mode real-NPU harness build for ActsULQInputGrad (migration Step 6, ops-nn location).
# ----------------------------------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.14)
project(ACTS_ULQ_INPUT_GRAD_GEIR_MIGRATE)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- host arch (aarch64 / x86_64) ----
if(NOT DEFINED ASCEND_HOST_ARCH)
    execute_process(COMMAND uname -m OUTPUT_VARIABLE _UNAME_M OUTPUT_STRIP_TRAILING_WHITESPACE)
    set(ASCEND_HOST_ARCH ${_UNAME_M})
endif()
set(ASCEND_HOST_LINUX "${ASCEND_HOST_ARCH}-linux")
message(STATUS "ASCEND_HOST_ARCH: ${ASCEND_HOST_ARCH}")

# ---- CANN root ----
if(NOT "$ENV{ASCEND_OPP_PATH}" STREQUAL "")
    get_filename_component(ASCEND_PATH $ENV{ASCEND_OPP_PATH} DIRECTORY)
elseif(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()
message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

# migrated proto lives in ../../op_graph
get_filename_component(OP_GRAPH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../op_graph" ABSOLUTE)
message(STATUS "OP_GRAPH_DIR: ${OP_GRAPH_DIR}")

add_executable(run_geir_migrate_verify run_geir_migrate_verify.cpp)
add_executable(run_geir_rank0_verify run_geir_rank0_verify.cpp)
add_executable(run_geir_special_probe run_geir_special_probe.cpp)

# ---- libraries ----
find_library(GRAPH_LIBRARY graph
    PATHS ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/lib64 ${ASCEND_PATH}/compiler/lib64/stub ${ASCEND_PATH}/lib64)
find_library(GE_RUNNER_LIBRARY ge_runner
    PATHS ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/lib64 ${ASCEND_PATH}/compiler/lib64/stub ${ASCEND_PATH}/lib64)
find_library(GRAPH_BASE_LIBRARY graph_base
    PATHS ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/lib64 ${ASCEND_PATH}/compiler/lib64 ${ASCEND_PATH}/lib64)
find_library(GE_COMPILER_LIBRARY ge_compiler
    PATHS ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/lib64 ${ASCEND_PATH}/compiler/lib64 ${ASCEND_PATH}/lib64)

if(NOT GRAPH_LIBRARY OR NOT GE_RUNNER_LIBRARY)
    message(FATAL_ERROR "GE IR deps not found (libgraph/libge_runner); check CANN install")
endif()

# ---- headers ----
find_path(GE_GRAPH_INCLUDE_DIR NAMES graph.h
    PATHS ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/include/graph ${ASCEND_PATH}/compiler/include/graph ${ASCEND_PATH}/include/graph)
find_path(GE_API_INCLUDE_DIR NAMES ge_api.h
    PATHS ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/include/ge ${ASCEND_PATH}/compiler/include/ge ${ASCEND_PATH}/include/ge)

foreach(_tgt run_geir_migrate_verify run_geir_rank0_verify run_geir_special_probe)
    target_link_libraries(${_tgt} PRIVATE ${GRAPH_LIBRARY} ${GE_RUNNER_LIBRARY})
    if(GRAPH_BASE_LIBRARY)
        target_link_libraries(${_tgt} PRIVATE ${GRAPH_BASE_LIBRARY})
    endif()
    if(GE_COMPILER_LIBRARY)
        target_link_libraries(${_tgt} PRIVATE ${GE_COMPILER_LIBRARY})
    endif()
    target_include_directories(${_tgt} PRIVATE
        ${GE_GRAPH_INCLUDE_DIR}
        ${GE_API_INCLUDE_DIR}
        ${OP_GRAPH_DIR}
        ${ASCEND_PATH}/opp/built-in/op_proto/inc/
        ${ASCEND_PATH}/opp/built-in/op_graph/inc/
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${ASCEND_PATH}/${ASCEND_HOST_LINUX}/include
        ${ASCEND_PATH}/compiler/include)
endforeach()
