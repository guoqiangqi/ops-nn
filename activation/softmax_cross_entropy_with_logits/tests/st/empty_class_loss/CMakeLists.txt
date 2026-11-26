# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
project(softmax_cross_entropy_empty_class_loss_st LANGUAGES CXX)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "Source the CANN toolkit set_env.sh before configuring this test.")
endif()
set(ASCEND_HOME "$ENV{ASCEND_HOME_PATH}")
set(CANN_OP_API_LIBRARY "${ASCEND_HOME}/lib64/libopapi.so" CACHE FILEPATH
    "Operator API library containing aclnnSoftmaxCrossEntropyWithLogits")

enable_testing()
add_executable(test_empty_class_loss test_empty_class_loss.cpp)
target_compile_features(test_empty_class_loss PRIVATE cxx_std_14)
target_include_directories(test_empty_class_loss PRIVATE "${ASCEND_HOME}/include")
target_link_directories(test_empty_class_loss PRIVATE "${ASCEND_HOME}/lib64")
target_link_libraries(test_empty_class_loss PRIVATE "${CANN_OP_API_LIBRARY}" ascendcl nnopbase)
target_link_options(test_empty_class_loss PRIVATE "-Wl,--allow-shlib-undefined")
add_test(NAME softmax_cross_entropy_empty_class_loss COMMAND test_empty_class_loss)
