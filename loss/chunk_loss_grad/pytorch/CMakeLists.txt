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
# ops-nn discovers nested CMake files. Build this test adapter only standalone.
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
add_library(chunk_loss_grad_torch SHARED chunk_loss_grad.cpp)
target_compile_features(chunk_loss_grad_torch PRIVATE cxx_std_20)
target_compile_options(chunk_loss_grad_torch PRIVATE ${TORCH_CXX_FLAGS} -O2)
target_include_directories(chunk_loss_grad_torch PRIVATE ${TORCH_INCLUDE_DIRS}
    ${NPU_ROOT}/include ${NPU_ROOT}/include/third_party/acl/inc
    $ENV{ASCEND_HOME_PATH}/include ${Python3_INCLUDE_DIRS})
target_link_libraries(chunk_loss_grad_torch PRIVATE ${TORCH_LIBRARIES}
    ${NPU_ROOT}/lib/libtorch_npu.so Python3::Python dl)

option(CHUNKLOSS_BUILD_ADAPTER_TESTS "Build ACLNN adapter lifetime unit tests" OFF)
if(CHUNKLOSS_BUILD_ADAPTER_TESTS)
    find_package(GTest REQUIRED)
    enable_testing()
    add_executable(test_torch_aclnn_resources ../tests/ut/op_api/test_torch_aclnn_resources.cpp)
    target_compile_features(test_torch_aclnn_resources PRIVATE cxx_std_20)
    target_compile_options(test_torch_aclnn_resources PRIVATE ${TORCH_CXX_FLAGS} -UNDEBUG)
    target_include_directories(test_torch_aclnn_resources PRIVATE ${TORCH_INCLUDE_DIRS}
        ${NPU_ROOT}/include ${NPU_ROOT}/include/third_party/acl/inc
        $ENV{ASCEND_HOME_PATH}/include ${Python3_INCLUDE_DIRS})
    target_link_libraries(test_torch_aclnn_resources PRIVATE ${TORCH_LIBRARIES} GTest::gtest_main
        ${NPU_ROOT}/lib/libtorch_npu.so $ENV{ASCEND_HOME_PATH}/lib64/libascendcl.so Python3::Python dl)
    add_test(NAME torch_aclnn_resources COMMAND test_torch_aclnn_resources)
    set_tests_properties(torch_aclnn_resources PROPERTIES
        ENVIRONMENT "LD_LIBRARY_PATH=${TORCH_INSTALL_PREFIX}/lib:${NPU_ROOT}/lib:$ENV{LD_LIBRARY_PATH}")
endif()
