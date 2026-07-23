cmake_minimum_required(VERSION 3.14)

project(GE_IR_E2E_VERIFY)

if(NOT "$ENV{ASCEND_OPP_PATH}" STREQUAL "")
    get_filename_component(ASCEND_PATH $ENV{ASCEND_OPP_PATH} DIRECTORY)
elseif(NOT "$ENV{ASCEND_HOME_PATH}" STREQUAL "")
    set(ASCEND_PATH $ENV{ASCEND_HOME_PATH})
else()
    set(ASCEND_PATH "/usr/local/Ascend/cann")
endif()

message(STATUS "ASCEND_PATH: ${ASCEND_PATH}")

file(GLOB files CONFIGURE_DEPENDS
     test_geir_inplace_apply_keras_momentum.cpp
)

add_executable(test_geir_inplace_apply_keras_momentum ${files})

find_library(GRAPH_LIBRARY graph
    PATHS
        ${ASCEND_PATH}/aarch64-linux/lib64
        ${ASCEND_PATH}/compiler/lib64/stub
        ${ASCEND_PATH}/lib64
)
find_library(GE_RUNNER_LIBRARY ge_runner
    PATHS
        ${ASCEND_PATH}/aarch64-linux/lib64
        ${ASCEND_PATH}/compiler/lib64/stub
        ${ASCEND_PATH}/lib64
)
find_library(GRAPH_BASE_LIBRARY graph_base
    PATHS
        ${ASCEND_PATH}/aarch64-linux/lib64
        ${ASCEND_PATH}/compiler/lib64
        ${ASCEND_PATH}/lib64
)
find_library(GE_COMPILER_LIBRARY ge_compiler
    PATHS
        ${ASCEND_PATH}/aarch64-linux/lib64
        ${ASCEND_PATH}/compiler/lib64
        ${ASCEND_PATH}/lib64
)

if(NOT GRAPH_LIBRARY OR NOT GE_RUNNER_LIBRARY)
    message(FATAL_ERROR "未找到 GE IR 依赖库 (libgraph/libge_runner)，请检查 CANN 安装")
endif()

target_link_libraries(test_geir_inplace_apply_keras_momentum PRIVATE
     ${GRAPH_LIBRARY}
     ${GE_RUNNER_LIBRARY}
)
if(GRAPH_BASE_LIBRARY)
    target_link_libraries(test_geir_inplace_apply_keras_momentum PRIVATE ${GRAPH_BASE_LIBRARY})
endif()
if(GE_COMPILER_LIBRARY)
    target_link_libraries(test_geir_inplace_apply_keras_momentum PRIVATE ${GE_COMPILER_LIBRARY})
endif()

find_path(GE_GRAPH_INCLUDE_DIR
    NAMES graph.h
    PATHS
        ${ASCEND_PATH}/aarch64-linux/include/graph
        ${ASCEND_PATH}/compiler/include/graph
        ${ASCEND_PATH}/x86_64-linux/include/graph
        ${ASCEND_PATH}/include/graph
)
find_path(GE_API_INCLUDE_DIR
    NAMES ge_api.h
    PATHS
        ${ASCEND_PATH}/aarch64-linux/include/ge
        ${ASCEND_PATH}/compiler/include/ge
        ${ASCEND_PATH}/x86_64-linux/include/ge
        ${ASCEND_PATH}/include/ge
)

# 父目录用于解析 operator.h 内的 #include "graph/ge_error_codes.h" 等嵌套引用
get_filename_component(GE_INCLUDE_PARENT ${GE_GRAPH_INCLUDE_DIR} DIRECTORY)

target_include_directories(test_geir_inplace_apply_keras_momentum PRIVATE
     ${GE_GRAPH_INCLUDE_DIR}
     ${GE_API_INCLUDE_DIR}
     ${GE_INCLUDE_PARENT}
     ${ASCEND_PATH}/opp/built-in/op_graph/inc/
     ${ASCEND_PATH}/opp/built-in/op_proto/inc/
     ${CMAKE_CURRENT_SOURCE_DIR}
     ${ASCEND_PATH}/aarch64-linux/include
     ${ASCEND_PATH}/compiler/include
     ${ASCEND_PATH}/x86_64-linux/include
)
