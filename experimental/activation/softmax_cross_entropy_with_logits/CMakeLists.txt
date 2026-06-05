# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

cmake_minimum_required(VERSION 3.14)
set(OP_NAME SoftmaxCrossEntropyWithLogits)
set(CMAKE_CXX_FLAGS_DEBUG "-fPIC -O0 -g -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-fPIC -O2 -Wall")
add_ops_info_target(${OP_NAME} ${CMAKE_CURRENT_SOURCE_DIR}/op_host)
add_ops_kernel_target(${OP_NAME} ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel)
