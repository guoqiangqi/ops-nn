cmake_minimum_required(VERSION 3.16)
project(ops_nn_common_graph_fusion)

# C++标准
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 设置头文件路径
set(GRAPH_FUSION_INC_DIR ${CMAKE_CURRENT_SOURCE_DIR})

# 源文件
set(FIXPIPE_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_utils.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_common.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_platform_adapter.cc
)

# 头文件
set(FIXPIPE_HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_utils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_common.h
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_addinputstrategy.h
    ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe/fixpipe_platform_adapter.h
)

# 创建静态库
add_library(ops_nn_common_graph_fusion STATIC ${FIXPIPE_SOURCES})

# 设置头文件包含路径
target_include_directories(ops_nn_common_graph_fusion
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
        $<INSTALL_INTERFACE:include>
)

# 安装规则
install(TARGETS ops_nn_common_graph_fusion
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
)

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/fixpipe
    DESTINATION include/ops_nn/common/graph_fusion/fixpipe
    FILES_MATCHING PATTERN "*.h"
)
