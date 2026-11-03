# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.16)
project(rms_norm_fusion_validation LANGUAGES CXX)

set(CANN_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit installation")
if(NOT EXISTS "${CANN_PATH}/include/ge/ge_api.h")
    message(FATAL_ERROR "Set CANN_PATH to a complete CANN installation with GE and ES headers")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Werror)
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
include_directories(${CANN_PATH}/include ${CANN_PATH}/include/external ${CANN_PATH}/include/ge
    ${CANN_PATH}/include/es/es_math ${CANN_PATH}/include/es/es_nn)
link_directories(${CANN_PATH}/lib64)

add_library(rms_norm_fusion SHARED ../../../op_graph/fusion_pass/rms_norm_fusion_pass.cpp)
get_filename_component(RMS_NORM_REPO_ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../../.." ABSOLUTE)
target_include_directories(rms_norm_fusion PRIVATE ${RMS_NORM_REPO_ROOT} ${CANN_PATH}/include/op_common)
target_link_libraries(rms_norm_fusion ge_compiler graph graph_base es_math es_nn register
    eager_style_graph_builder_base unified_dlog)
add_executable(rms_norm_fusion_runner rms_norm_fusion_runner.cpp)
target_link_libraries(rms_norm_fusion_runner rms_norm_fusion ge_runner ge_compiler graph graph_base
    es_math es_nn register ascendcl c_sec pthread dl)

option(BUILD_GRAPH_UT "Build graph-only tests (requires GTest built with C++ ABI 0)" OFF)
if(BUILD_GRAPH_UT)
    find_package(GTest REQUIRED)
    enable_testing()
    add_executable(rms_norm_fusion_ut ../../ut/op_graph/test_rms_norm_fusion_pass.cpp)
    target_link_libraries(rms_norm_fusion_ut rms_norm_fusion GTest::gtest_main GTest::gtest
        ge_compiler graph graph_base es_math es_nn register c_sec pthread dl)
    add_test(NAME rms_norm_fusion_ut COMMAND rms_norm_fusion_ut)
endif()
