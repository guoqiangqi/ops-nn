# Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.

cmake_minimum_required(VERSION 3.14)

project(conv3d_backprop_input_vec)

set(CMAKE_CXX_STANDARD 17)

# 框架相关路径
set(ASCEND_CANN_PACKAGE_PATH $ENV{ASCEND_CANN_PACKAGE_PATH} CACHE PATH "Ascend CANN package path")
if(NOT ASCEND_CANN_PACKAGE_PATH)
    set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(ASCEND_DIR ${ASCEND_CANN_PACKAGE_PATH})
set(ASCEND_LIB_PATH ${ASCEND_DIR}/lib64)

# 算子类型
set(OPTYPE "Conv3dBackpropInputVec")

# 包含 cmake 配置
include(cmake/config.cmake)
include(cmake/util/makeself.cmake)

# 编译 op_kernel
add_subdirectory(op_kernel)

# 编译 op_host
add_subdirectory(op_host)
