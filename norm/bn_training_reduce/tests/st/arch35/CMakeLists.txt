# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# Standalone device regression tests; run after sourcing the CANN environment.
cmake_minimum_required(VERSION 3.16)
project(bn_training_reduce_runtime_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN installation")
set(CUSTOM_OPP_ROOT "" CACHE PATH "Optional installed custom operator package")
set(ASCEND_DRIVER_LIB_DIR "/usr/local/Ascend/driver/lib64/driver" CACHE PATH "Ascend driver libraries")

find_library(BN_OPAPI_LIBRARY NAMES cust_opapi opapi
    HINTS "${CUSTOM_OPP_ROOT}/op_api/lib" "${CANN_ROOT}/lib64" NO_DEFAULT_PATH)
if(NOT BN_OPAPI_LIBRARY)
    message(FATAL_ERROR "Set CANN_ROOT or CUSTOM_OPP_ROOT to an installation containing the operator API library")
endif()

add_executable(test_aclnn_layout test_aclnn_batch_norm_reduce_layout.cpp)
target_include_directories(test_aclnn_layout PRIVATE
    "${CUSTOM_OPP_ROOT}/op_api/include" "${CUSTOM_OPP_ROOT}/op_api/include/aclnnop"
    "${CANN_ROOT}/include" "${CANN_ROOT}/include/aclnnop")
target_link_directories(test_aclnn_layout PRIVATE "${CANN_ROOT}/lib64")
target_link_options(test_aclnn_layout PRIVATE "-Wl,-rpath-link,${ASCEND_DRIVER_LIB_DIR}")
target_link_libraries(test_aclnn_layout PRIVATE "${BN_OPAPI_LIBRARY}" ascendcl nnopbase)

add_executable(test_geir_reuse test_geir_bn_training_reduce_reuse.cpp)
target_compile_definitions(test_geir_reuse PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_include_directories(test_geir_reuse PRIVATE
    "${CANN_ROOT}/include" "${CANN_ROOT}/include/graph" "${CANN_ROOT}/include/ge"
    "${CANN_ROOT}/include/external" "${CANN_ROOT}/opp/built-in/op_proto/inc"
    "${CANN_ROOT}/opp/built-in/op_graph/inc")
target_link_directories(test_geir_reuse PRIVATE "${CANN_ROOT}/lib64")
target_link_libraries(test_geir_reuse PRIVATE graph ge_runner graph_base ge_compiler msprofiler)

enable_testing()
add_test(NAME bn_training_reduce_output_layout COMMAND test_aclnn_layout)
add_test(NAME bn_training_reduce_graph_reuse COMMAND test_geir_reuse)
set_tests_properties(bn_training_reduce_output_layout bn_training_reduce_graph_reuse PROPERTIES RUN_SERIAL TRUE)
