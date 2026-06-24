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
    ${CMAKE_CURRENT_SOURCE_DIR}/apply_adagrad_v2d_def.cpp
)

# =============================================================================
# Host source files - InferShape
# =============================================================================
set(host_ops_infershape_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/apply_adagrad_v2d_infershape.cpp
)

# =============================================================================
# Host source files - Tiling (architecture-specific)
# =============================================================================
set(host_ops_tiling_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/arch35/apply_adagrad_v2d_tiling.cpp
)

# =============================================================================
# Combine all host sources
# =============================================================================
set(host_ops_srcs
    ${host_ops_def_srcs}
    ${host_ops_infershape_srcs}
    ${host_ops_tiling_srcs}
)

# =============================================================================
# Run autogen to set framework properties
# =============================================================================
npu_op_code_gen(
    SRC ${host_ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include/tiling
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/exe_graph
        -I$ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/graph
)

npu_op_library(cust_optiling TILING
    ${host_ops_srcs}
)

target_include_directories(cust_optiling PRIVATE
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
)

set(SECURE_COMPILE_OPTIONS -fPIC -fstack-protector-all)
set(SECURE_LINK_OPTIONS -Wl,-z,relro -Wl,-z,now -Wl,-z,noexecstack)

target_compile_options(cust_optiling PRIVATE ${SECURE_COMPILE_OPTIONS})
target_link_options(cust_optiling PRIVATE ${SECURE_LINK_OPTIONS})

# =============================================================================
# ACLNN library
# =============================================================================
set(op_api_dir ${CMAKE_CURRENT_SOURCE_DIR}/../op_api)
set(op_api_srcs
    ${op_api_dir}/aclnn_apply_adagrad_v2d.cpp
    ${op_api_dir}/apply_adagrad_v2d.cpp
)
npu_op_library(cust_opapi ACLNN
    ${op_api_srcs}
)

target_include_directories(cust_opapi PRIVATE
    ${op_api_dir}
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include/aclnn
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/aicpu
)

target_compile_options(cust_opapi PRIVATE ${SECURE_COMPILE_OPTIONS} -std=c++17)
# 使用 --allow-multiple-definition 确保自定义 aclnn 实现优先于框架自动生成的版本
target_link_options(cust_opapi PRIVATE ${SECURE_LINK_OPTIONS} -Wl,--allow-multiple-definition)
target_link_libraries(cust_opapi PRIVATE
    $ENV{ASCEND_HOME_PATH}/lib64/libopapi.so
    $ENV{ASCEND_HOME_PATH}/lib64/libopapi_math.so
)

# =============================================================================
# Graph proto library
# =============================================================================
file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)
npu_op_library(cust_op_proto GRAPH
    ${host_ops_srcs}
    ${proto_src}
)

target_include_directories(cust_op_proto PRIVATE
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/include
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${ASCEND_HOST_LINUX}/pkg_inc/base
)

target_compile_options(cust_op_proto PRIVATE ${SECURE_COMPILE_OPTIONS})
target_link_options(cust_op_proto PRIVATE ${SECURE_LINK_OPTIONS})

# =============================================================================
# Add libraries to package
# =============================================================================
npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_opapi
        cust_op_proto
)
