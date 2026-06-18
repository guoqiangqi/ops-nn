# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    cmake_minimum_required(VERSION 3.16)
    project(add_rms_norm_timer_s1_st LANGUAGES CXX)
endif()

option(ADD_RMS_NORM_BUILD_TIMER_S1_ST
    "Build Timer-S1 aclnnAddRmsNorm standalone system test."
    OFF)

if(NOT ADD_RMS_NORM_BUILD_TIMER_S1_ST)
    message(STATUS "Timer-S1 AddRmsNorm ST is disabled. Set -DADD_RMS_NORM_BUILD_TIMER_S1_ST=ON to build it.")
    return()
endif()

set(ADD_RMS_NORM_ASCEND_HOME "$ENV{ASCEND_HOME_PATH}" CACHE PATH
    "Ascend CANN toolkit root used by Timer-S1 AddRmsNorm ST.")
if(NOT ADD_RMS_NORM_ASCEND_HOME AND DEFINED ENV{ASCEND_TOOLKIT_HOME})
    set(ADD_RMS_NORM_ASCEND_HOME "$ENV{ASCEND_TOOLKIT_HOME}")
endif()
if(NOT ADD_RMS_NORM_ASCEND_HOME AND DEFINED ENV{CANN_HOME})
    set(ADD_RMS_NORM_ASCEND_HOME "$ENV{CANN_HOME}")
endif()
if(NOT ADD_RMS_NORM_ASCEND_HOME)
    set(ADD_RMS_NORM_ASCEND_HOME "/usr/local/Ascend/ascend-toolkit/latest")
endif()

set(ADD_RMS_NORM_CUSTOM_OPAPI_ROOT "$ENV{ADD_RMS_NORM_CUSTOM_OPAPI_ROOT}" CACHE PATH
    "Installed custom operator op_api root.")
if(NOT ADD_RMS_NORM_CUSTOM_OPAPI_ROOT)
    set(ADD_RMS_NORM_CUSTOM_OPAPI_ROOT
        "${ADD_RMS_NORM_ASCEND_HOME}/opp/vendors/custom_nn/op_api")
endif()

set(ADD_RMS_NORM_ASCEND_INCLUDE "${ADD_RMS_NORM_ASCEND_HOME}/include")
set(ADD_RMS_NORM_CUSTOM_INCLUDE "${ADD_RMS_NORM_CUSTOM_OPAPI_ROOT}/include")
set(ADD_RMS_NORM_ASCEND_LIB "${ADD_RMS_NORM_ASCEND_HOME}/lib64")
set(ADD_RMS_NORM_CUSTOM_LIB "${ADD_RMS_NORM_CUSTOM_OPAPI_ROOT}/lib")

set(_missing "")
foreach(_path
        "${ADD_RMS_NORM_ASCEND_INCLUDE}/acl/acl.h"
        "${ADD_RMS_NORM_CUSTOM_INCLUDE}/aclnnop/aclnn_add_rms_norm.h")
    if(NOT EXISTS "${_path}")
        list(APPEND _missing "${_path}")
    endif()
endforeach()

find_library(ADD_RMS_NORM_ASCENDCL_LIB
    NAMES ascendcl
    PATHS "${ADD_RMS_NORM_ASCEND_LIB}"
    NO_DEFAULT_PATH)
find_library(ADD_RMS_NORM_NNOPBASE_LIB
    NAMES nnopbase
    PATHS "${ADD_RMS_NORM_ASCEND_LIB}"
    NO_DEFAULT_PATH)
find_library(ADD_RMS_NORM_CUST_OPAPI_LIB
    NAMES cust_opapi
    PATHS "${ADD_RMS_NORM_CUSTOM_LIB}"
    NO_DEFAULT_PATH)

foreach(_lib
        ADD_RMS_NORM_ASCENDCL_LIB
        ADD_RMS_NORM_NNOPBASE_LIB
        ADD_RMS_NORM_CUST_OPAPI_LIB)
    if(NOT ${_lib})
        list(APPEND _missing "${_lib}")
    endif()
endforeach()

if(_missing)
    message(FATAL_ERROR
        "Cannot build Timer-S1 AddRmsNorm ST. Missing: ${_missing}\n"
        "Set ASCEND_HOME_PATH or ADD_RMS_NORM_ASCEND_HOME to the CANN root, "
        "and ADD_RMS_NORM_CUSTOM_OPAPI_ROOT to the installed custom op_api root.")
endif()

add_executable(add_rms_norm_timer_s1_aclnn_test
    add_rms_norm_aclnn_test.cpp)

target_compile_features(add_rms_norm_timer_s1_aclnn_test PRIVATE cxx_std_17)
target_compile_options(add_rms_norm_timer_s1_aclnn_test PRIVATE -O2)
target_include_directories(add_rms_norm_timer_s1_aclnn_test PRIVATE
    "${ADD_RMS_NORM_ASCEND_INCLUDE}"
    "${ADD_RMS_NORM_CUSTOM_INCLUDE}")
target_link_libraries(add_rms_norm_timer_s1_aclnn_test PRIVATE
    "${ADD_RMS_NORM_ASCENDCL_LIB}"
    "${ADD_RMS_NORM_NNOPBASE_LIB}"
    "${ADD_RMS_NORM_CUST_OPAPI_LIB}")
set_target_properties(add_rms_norm_timer_s1_aclnn_test PROPERTIES
    BUILD_RPATH "${ADD_RMS_NORM_ASCEND_LIB};${ADD_RMS_NORM_CUSTOM_LIB}"
    INSTALL_RPATH "${ADD_RMS_NORM_ASCEND_LIB};${ADD_RMS_NORM_CUSTOM_LIB}")

add_custom_target(run_add_rms_norm_timer_s1_aclnn_test
    COMMAND add_rms_norm_timer_s1_aclnn_test
        --dtype bf16
        --rows 360
        --cols 1024
        --warmup 20
        --iters 100
    DEPENDS add_rms_norm_timer_s1_aclnn_test
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Run Timer-S1 aclnnAddRmsNorm BF16 ACLNN system test.")

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_custom_target(run_add_rms_norm_timer_s1_py_suite
        COMMAND ${Python3_EXECUTABLE}
            ${CMAKE_CURRENT_SOURCE_DIR}/validate_add_rms_norm_correctness_perf.py
            --json-out ${CMAKE_CURRENT_BINARY_DIR}/add_rms_norm_correctness_perf_suite.json
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        COMMENT "Run Timer-S1 AddRmsNorm Python correctness/performance suite.")
endif()
