# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED.
# See the LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for fused_linear_cross_entropy_loss_grad perf comparison test (iter-3)
# Real 模式（NPU + 已安装算子包）：cmake ..
#   需先 source CANN 环境（ASCEND_HOME_PATH）并安装本算子 run 包；
#   链接纪律与 ST 一致：vendor libcust_opapi.so 前置 + --no-as-needed（官方 libopapi.so 同名
#   aclnn 符号劫持防护，官方内置版本平台白名单不含 950 → 361001 拦截）。
cmake_minimum_required(VERSION 3.10)
project(perf_aclnn_fused_linear_cross_entropy_loss_grad)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(perf_aclnn_flceg perf_aclnn_flceg.cpp)

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH not set! source /usr/local/Ascend/ascend-toolkit/set_env.sh first.")
endif()
set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
if(NOT EXISTS "${CANN_ROOT}")
    message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH directory does not exist: ${CANN_ROOT}")
endif()

set(ACLNN_HEADER_NAME aclnn_fused_linear_cross_entropy_loss_grad.h)

# 自定义算子包安装目录（与 ST CMakeLists 同款：vendors/ 与 opp/vendors/ 双布局兼容）
file(GLOB CUST_VENDOR_INC_GLOB "${CANN_ROOT}/vendors/*/op_api/include")
file(GLOB CUST_VENDOR_LIB_GLOB "${CANN_ROOT}/vendors/*/op_api/lib")
file(GLOB CUST_VENDOR_INC_GLOB2 "${CANN_ROOT}/opp/vendors/*/op_api/include")
file(GLOB CUST_VENDOR_LIB_GLOB2 "${CANN_ROOT}/opp/vendors/*/op_api/lib")
list(APPEND CUST_VENDOR_INC_GLOB ${CUST_VENDOR_INC_GLOB2})
list(APPEND CUST_VENDOR_LIB_GLOB ${CUST_VENDOR_LIB_GLOB2})
set(CUSTOM_OP_INCLUDE_DIRS "")
set(CUSTOM_OP_LIB_DIRS "")
foreach(_inc_dir ${CUST_VENDOR_INC_GLOB})
    if(EXISTS "${_inc_dir}/${ACLNN_HEADER_NAME}")
        list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_inc_dir}")
        get_filename_component(_lib_dir "${_inc_dir}" DIRECTORY)
        list(APPEND CUSTOM_OP_LIB_DIRS "${_lib_dir}/lib")
    endif()
endforeach()
file(GLOB CANN_ARCH_INC_GLOB "${CANN_ROOT}/*-linux/include")
foreach(_arch_inc ${CANN_ARCH_INC_GLOB})
    if(EXISTS "${_arch_inc}/aclnn")
        list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_arch_inc}" "${_arch_inc}/aclnnop")
    endif()
endforeach()

if(NOT CUSTOM_OP_INCLUDE_DIRS)
    message(FATAL_ERROR
        "${ACLNN_HEADER_NAME} not found in vendor dirs. Install the operator package first.")
endif()
foreach(_dir ${CUSTOM_OP_INCLUDE_DIRS})
    message(STATUS "Custom operator include dir: ${_dir}")
endforeach()

target_include_directories(perf_aclnn_flceg PRIVATE
    ${CANN_ROOT}/include
    ${CUSTOM_OP_INCLUDE_DIRS}
)

find_library(CUST_OPAPI_LIB cust_opapi
    PATHS ${CUSTOM_OP_LIB_DIRS}
          ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
    NO_DEFAULT_PATH
)
if(NOT CUST_OPAPI_LIB)
    message(FATAL_ERROR
        "libcust_opapi.so not found in vendor dirs. Real mode MUST link the vendor "
        "library: official libopapi.so ships a builtin same-name operator whose "
        "platform whitelist rejects Ascend950 (ret=361001).")
endif()
message(STATUS "Custom operator library: ${CUST_OPAPI_LIB}")
target_link_options(perf_aclnn_flceg PRIVATE "-Wl,--no-as-needed")
target_link_libraries(perf_aclnn_flceg
    ${CUST_OPAPI_LIB}
    ${CANN_ROOT}/lib64/libascendcl.so
    ${CANN_ROOT}/lib64/libopapi.so
    ${CANN_ROOT}/lib64/libnnopbase.so
    dl pthread
)
