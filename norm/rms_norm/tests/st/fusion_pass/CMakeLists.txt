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
get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../.." ABSOLUTE)
if(NOT EXISTS "${CANN_ROOT}/include/ge/fusion/pass/fusion_base_pass.h")
    message(FATAL_ERROR "Source a CANN SDK providing FusionBasePass before configuring")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
# Probe actual headers, not the version header: early SDKs do not define its numeric macro.
set(COMPAT_DIR "${CMAKE_BINARY_DIR}/es_compat")
execute_process(COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/prepare_es_builders.py"
    "${CANN_ROOT}" "${COMPAT_DIR}" RESULT_VARIABLE PREPARE_RESULT)
if(NOT PREPARE_RESULT EQUAL 0)
    message(FATAL_ERROR "Cannot prepare missing ES declarations")
endif()
include("${COMPAT_DIR}/missing.cmake")
add_library(rms_norm_sdk INTERFACE)
target_include_directories(rms_norm_sdk SYSTEM INTERFACE
    "${CANN_ROOT}/include" "${CANN_ROOT}/include/external" "${CANN_ROOT}/include/ge"
    "${CANN_ROOT}/include/es/es_math" "${CANN_ROOT}/include/es/es_nn" "${COMPAT_DIR}")
target_link_directories(rms_norm_sdk INTERFACE "${CANN_ROOT}/lib64")
if(RMSNORM_MISSING_ES)
    # One ordinary build DAG: no recursive make, no hidden -j32 in older SDK CMake helpers.
    find_program(GEN_ESB gen_esb HINTS "${CANN_ROOT}/bin" REQUIRED NO_DEFAULT_PATH)
    set(ES_OPP "${CMAKE_BINARY_DIR}/es_opp")
    add_library(rms_norm_test_proto SHARED "${COMPAT_DIR}/missing_proto.cpp")
    set_target_properties(rms_norm_test_proto PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${ES_OPP}/op_proto/custom")
    target_compile_definitions(rms_norm_test_proto PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
    target_include_directories(rms_norm_test_proto SYSTEM PRIVATE "${CANN_ROOT}/include")
    target_link_directories(rms_norm_test_proto PRIVATE "${CANN_ROOT}/lib64")
    target_link_libraries(rms_norm_test_proto PRIVATE graph graph_base register)
    set(ES_SOURCES)
    foreach(OP IN LISTS RMSNORM_MISSING_ES)
        list(APPEND ES_SOURCES "${COMPAT_DIR}/es_${OP}.cpp")
    endforeach()
    add_custom_command(OUTPUT ${ES_SOURCES} "${COMPAT_DIR}/es_rmsnorm_test_ops.h"
        COMMAND "${CMAKE_COMMAND}" -E env "ASCEND_OPP_PATH=${ES_OPP}"
            "${GEN_ESB}" "--output_dir=${COMPAT_DIR}" --module_name=rmsnorm_test
        DEPENDS rms_norm_test_proto VERBATIM)
    add_library(rms_norm_test_es SHARED ${ES_SOURCES})
    target_compile_definitions(rms_norm_test_es PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
    target_include_directories(rms_norm_test_es SYSTEM PRIVATE
        "${CANN_ROOT}/include" "${CANN_ROOT}/include/external" "${CANN_ROOT}/include/ge" "${COMPAT_DIR}")
    target_link_libraries(rms_norm_test_es PRIVATE "${CANN_ROOT}/lib64/libeager_style_graph_builder_base.so")
    # Generated strong builders must precede the SDK base library's weak fallbacks.
    target_link_libraries(rms_norm_sdk INTERFACE -Wl,--no-as-needed rms_norm_test_es -Wl,--as-needed)
    target_compile_options(rms_norm_sdk INTERFACE -include "${COMPAT_DIR}/es_rmsnorm_test_ops.h")
endif()
target_link_libraries(rms_norm_sdk INTERFACE es_math)
if(EXISTS "${CANN_ROOT}/lib64/libes_nn.so")
    target_link_libraries(rms_norm_sdk INTERFACE es_nn)
endif()
target_link_libraries(rms_norm_sdk INTERFACE graph graph_base register ge_compiler
    c_sec eager_style_graph_builder_base ge_common ge_common_base ascendalog)
add_library(rms_norm_fusion SHARED ../../../op_graph/fusion_pass/rms_norm_fusion_pass.cpp
    ../../../op_graph/rms_norm_axis.cpp)
target_link_libraries(rms_norm_fusion PUBLIC rms_norm_sdk PRIVATE platform)
target_include_directories(rms_norm_fusion SYSTEM PRIVATE
    "${CANN_ROOT}/include/op_common" "${CANN_ROOT}/pkg_inc/op_common" "${CANN_ROOT}/pkg_inc"
    "${CANN_ROOT}/pkg_inc/base")
target_include_directories(rms_norm_fusion PRIVATE "${REPO_ROOT}/common/inc")
# The platform API passes std::string across the SDK boundary and uses the old C++ ABI.
target_compile_definitions(rms_norm_fusion PRIVATE LOG_CPP _GLIBCXX_USE_CXX11_ABI=0)
target_compile_options(rms_norm_fusion PRIVATE -Wall -Wextra -Werror)
set(RMSNORM_AXIS_INCLUDE_DIR "" CACHE PATH "Headers installed by the GE axis-registration package")
if(RMSNORM_AXIS_INCLUDE_DIR)
    target_include_directories(rms_norm_fusion SYSTEM PRIVATE "${RMSNORM_AXIS_INCLUDE_DIR}")
endif()
foreach(RUNNER rms_norm_ge_runner rms_norm_matrix_runner rms_norm_offline_runner)
    add_executable(${RUNNER} ${RUNNER}.cpp)
    # Never link the pass: baseline must have no registered custom pass in its process.
    target_link_libraries(${RUNNER} PRIVATE rms_norm_sdk ge_runner ascendcl dl)
endforeach()
option(RMSNORM_BUILD_UT "Build graph contract tests using the selected real SDK" OFF)
if(RMSNORM_BUILD_UT)
    find_package(GTest REQUIRED)
    add_executable(test_rms_norm_fusion ../../ut/op_graph/test_rms_norm_fusion_pass.cpp)
    target_link_libraries(test_rms_norm_fusion PRIVATE rms_norm_fusion GTest::gtest_main ge_runner ascendcl dl)
endif()

# The platform probe modifies only process-local SDK metadata, with the SDK's C++ ABI.
add_executable(rms_norm_platform_probe rms_norm_platform_probe.cpp)
target_compile_definitions(rms_norm_platform_probe PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
target_link_libraries(rms_norm_platform_probe PRIVATE rms_norm_fusion platform ge_runner ascendcl)

# Internal headers are test-only: production registers through the published API.
set(RMSNORM_GE_SOURCE "" CACHE PATH "Matching GE source for the real DataSliceHelper integration probe")
if(RMSNORM_GE_SOURCE AND RMSNORM_AXIS_INCLUDE_DIR)
    add_executable(rms_norm_axis_probe rms_norm_axis_probe.cpp)
    target_compile_definitions(rms_norm_axis_probe PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
    target_include_directories(rms_norm_axis_probe SYSTEM PRIVATE
        "${CANN_ROOT}/include" "${CANN_ROOT}/include/external" "${CANN_ROOT}/include/ge"
        "${RMSNORM_AXIS_INCLUDE_DIR}" "${RMSNORM_GE_SOURCE}/inc"
        "${RMSNORM_GE_SOURCE}/inc/graph_metadef" "${RMSNORM_GE_SOURCE}/inc/graph_metadef/external"
        "${RMSNORM_GE_SOURCE}/inc/external" "${RMSNORM_GE_SOURCE}/base"
        "${RMSNORM_GE_SOURCE}/base/metadef/pkg_inc"
        "${CANN_ROOT}/pkg_inc" "${CANN_ROOT}/pkg_inc/base" "${CANN_ROOT}/include/experiment/metadef")
    target_link_libraries(rms_norm_axis_probe PRIVATE -Wl,--no-as-needed rms_norm_fusion
        -Wl,--as-needed slice ge_runner ascendcl)
endif()
