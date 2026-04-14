# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# =============================================================================
# Host source files - Op Definition
# =============================================================================
set(host_ops_def_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/relu6_def.cpp
)

# =============================================================================
# Host source files - InferShape
# =============================================================================
set(host_ops_infershape_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/relu6_infershape.cpp
)

# =============================================================================
# Host source files - Tiling (architecture-specific)
# =============================================================================
set(host_ops_tiling_srcs)

# Arch35 chips: ascend950
if(ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    list(APPEND host_ops_tiling_srcs
        ${CMAKE_CURRENT_SOURCE_DIR}/arch35/relu6_tiling.cpp
    )
else()
    message(FATAL_ERROR "Unsupported ASCEND_COMPUTE_UNIT: ${ASCEND_COMPUTE_UNIT}. Only 'ascend950' is supported for Relu6.")
endif()

# =============================================================================
# Combine all host sources
# =============================================================================
set(host_ops_srcs
    ${host_ops_def_srcs}
    ${host_ops_infershape_srcs}
    ${host_ops_tiling_srcs}
)

# =============================================================================
# Run autogen to set framework properties (but we use hand-written sources)
# =============================================================================
npu_op_code_gen(
    SRC ${host_ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        -I$ENV{ASCEND_HOME_PATH}/include
        -I$ENV{ASCEND_HOME_PATH}/asc/include/tiling
        -I$ENV{ASCEND_HOME_PATH}/pkg_inc
        -I$ENV{ASCEND_HOME_PATH}/pkg_inc/op_common
        -I$ENV{ASCEND_HOME_PATH}/pkg_inc/base
        -I$ENV{ASCEND_HOME_PATH}/pkg_inc/exe_graph
        -I$ENV{ASCEND_HOME_PATH}/pkg_inc/graph
)

npu_op_library(cust_optiling TILING
    ${host_ops_srcs}
)

target_include_directories(cust_optiling PRIVATE
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/pkg_inc/base
)

# =============================================================================
# ACLNN library (hand-written)
# =============================================================================
set(op_api_dir ${CMAKE_CURRENT_SOURCE_DIR}/../op_api)
set(op_api_srcs
    ${op_api_dir}/aclnn_relu6.cpp
    ${op_api_dir}/relu6.cpp
)
npu_op_library(cust_opapi ACLNN
    ${op_api_srcs}
)

target_include_directories(cust_opapi PRIVATE
    ${op_api_dir}
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/include/aclnn
    $ENV{ASCEND_HOME_PATH}/asc/include
    $ENV{ASCEND_HOME_PATH}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/pkg_inc/base
    $ENV{ASCEND_HOME_PATH}/pkg_inc/aicpu
)

# ACLNN headers require C++17
set_target_properties(cust_opapi PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)

# =============================================================================
# Graph proto library (auto-generated)
# =============================================================================
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${host_ops_srcs}
    ${proto_src}
)

target_include_directories(cust_op_proto PRIVATE
    $ENV{ASCEND_HOME_PATH}/include
    $ENV{ASCEND_HOME_PATH}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/pkg_inc/base
)

# =============================================================================
# Add libraries to package
# =============================================================================
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)
