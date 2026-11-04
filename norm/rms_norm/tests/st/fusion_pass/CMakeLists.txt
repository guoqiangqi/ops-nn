# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
cmake_minimum_required(VERSION 3.18)
project(rms_norm_fusion_device_test CXX)
set(CMAKE_CXX_STANDARD 17)
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
if(NOT EXISTS "${CANN_ROOT}/include/ge/fusion/pass/pattern_fusion_pass.h")
    message(FATAL_ERROR "Source a CANN >= 9.1 environment before configuring")
endif()
include(CheckCXXSourceCompiles)
set(CMAKE_REQUIRED_INCLUDES "${CANN_ROOT}/include")
unset(RMS_NORM_PATTERN_V2_SUPPORTED CACHE)
check_cxx_source_compiles("
#include \"version/ge-compiler_version.h\"
#if !defined(GE_COMPILER_VERSION_NUM) || GE_COMPILER_VERSION_NUM < 90100000U
#error PatternFusionPassV2 requires GE compiler 9.1 or newer
#endif
int main() { return 0; }
" RMS_NORM_PATTERN_V2_SUPPORTED)
unset(CMAKE_REQUIRED_INCLUDES)
if(NOT RMS_NORM_PATTERN_V2_SUPPORTED)
    message(FATAL_ERROR "RMSNorm fusion device tests require GE compiler >= 9.1")
endif()
add_library(rms_norm_fusion SHARED ../../../op_graph/fusion_pass/rms_norm_fusion_pass.cpp)
target_include_directories(rms_norm_fusion SYSTEM PUBLIC
    "${CANN_ROOT}/include" "${CANN_ROOT}/include/external" "${CANN_ROOT}/include/ge"
    "${CANN_ROOT}/include/es/es_math" "${CANN_ROOT}/include/es/es_nn")
target_include_directories(rms_norm_fusion SYSTEM PRIVATE "${CANN_ROOT}/include/op_common")
target_include_directories(rms_norm_fusion PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../common/inc")
target_link_directories(rms_norm_fusion PUBLIC "${CANN_ROOT}/lib64")
target_link_libraries(rms_norm_fusion PUBLIC es_math es_nn graph graph_base register ge_compiler
    c_sec eager_style_graph_builder_base ge_common ge_common_base ascendalog)
target_compile_options(rms_norm_fusion PRIVATE -Wall -Wextra -Werror)
add_executable(rms_norm_ge_runner rms_norm_ge_runner.cpp)
# Keep the pass library loaded even though the runner only uses its registration.
target_link_libraries(rms_norm_ge_runner PRIVATE
    -Wl,--no-as-needed rms_norm_fusion -Wl,--as-needed ge_runner ascendcl)
add_executable(rms_norm_matrix_runner rms_norm_matrix_runner.cpp)
target_link_libraries(rms_norm_matrix_runner PRIVATE
    -Wl,--no-as-needed rms_norm_fusion -Wl,--as-needed ge_runner ascendcl)
