# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.16)
# Build the PyTorch adapter as a standalone extension.
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    return()
endif()
project(chunk_loss_grad_pytorch LANGUAGES CXX)
find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
execute_process(COMMAND ${Python3_EXECUTABLE} -c
    "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_package(Torch REQUIRED HINTS ${TORCH_PREFIX})
execute_process(COMMAND ${Python3_EXECUTABLE} -c
    "import pathlib, torch_npu; print(pathlib.Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE NPU_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${Python3_EXECUTABLE} -c
    "import torch; version = torch.__version__.split('.'); print('V' + version[0] + 'R' + version[1])"
    OUTPUT_VARIABLE OP_PLUGIN_TORCH_VERSION OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
find_path(ACLNN_COMMON_INCLUDE_DIR aclnn_common.h
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../../../torch_extension/cann_ops_nn/common REQUIRED)
find_library(ASCENDCL_LIBRARY ascendcl HINTS $ENV{ASCEND_HOME_PATH}/lib64 REQUIRED)
find_library(TORCH_NPU_LIBRARY torch_npu HINTS ${NPU_ROOT}/lib REQUIRED)
add_library(chunk_loss_grad_torch SHARED chunk_loss_grad.cpp)
target_compile_features(chunk_loss_grad_torch PRIVATE cxx_std_20)
target_compile_definitions(chunk_loss_grad_torch PRIVATE CURRENT_VERSION=${OP_PLUGIN_TORCH_VERSION})
target_compile_options(chunk_loss_grad_torch PRIVATE ${TORCH_CXX_FLAGS} -O2)
target_include_directories(chunk_loss_grad_torch PRIVATE ${TORCH_INCLUDE_DIRS}
    ${NPU_ROOT}/include ${NPU_ROOT}/include/third_party/acl/inc ${ACLNN_COMMON_INCLUDE_DIR}
    ${NPU_ROOT}/include/third_party/op-plugin
    ${CMAKE_CURRENT_SOURCE_DIR}/../op_api
    $ENV{ASCEND_HOME_PATH}/include ${Python3_INCLUDE_DIRS})
target_link_libraries(chunk_loss_grad_torch PRIVATE ${TORCH_LIBRARIES}
    ${TORCH_NPU_LIBRARY} ${ASCENDCL_LIBRARY} Python3::Python ${CMAKE_DL_LIBS})
