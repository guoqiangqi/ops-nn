# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for fused_linear_cross_entropy_loss_grad ST test
# 用法：
#   Mock 模式（无 NPU/无算子包，本地可编译）：cmake .. -DUSE_MOCK=ON
#   Real 模式（NPU + 已安装算子包）：        cmake ..
#     Real 模式需先 source CANN 环境（ASCEND_HOME_PATH）并安装本算子 run 包
#     （ops-nn-a5 仓构建产物，vendor 目录 opp/vendors/custom_nn/，见 run.sh）
cmake_minimum_required(VERSION 3.10)
project(aclnn_fused_linear_cross_entropy_loss_grad_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_MOCK "Use mock aclnn (CPU golden self-test, no NPU/operator package required)" OFF)

# CSV 驱动全量（run.sh --csv）含 514 条用例的 CPU FP64 golden 计算（Σ BT·V·H ≈ 1.8e12），
# 默认 Release（-O3，FP64 严格语义不受影响）保障执行时长；显式传入 CMAKE_BUILD_TYPE 时不覆盖。
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(USE_MOCK)
    add_definitions(-DUSE_MOCK_ACLNN)
    message(STATUS "Building with MOCK aclnn + CPU golden - self-test without NPU")
else()
    message(STATUS "Building with REAL aclnn - NPU execution vs CPU golden comparison")
endif()

add_executable(test_aclnn_fused_linear_cross_entropy_loss_grad
               test_aclnn_fused_linear_cross_entropy_loss_grad.cpp)

# ---- Real 模式：链接 CANN 与自定义算子包 ----
if(NOT USE_MOCK)
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH not set! source /usr/local/Ascend/ascend-toolkit/set_env.sh first.")
    endif()
    set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
    if(NOT EXISTS "${CANN_ROOT}")
        message(FATAL_ERROR "ERROR: ASCEND_HOME_PATH directory does not exist: ${CANN_ROOT}")
    endif()

    set(ACLNN_HEADER_NAME aclnn_fused_linear_cross_entropy_loss_grad.h)

    # 自定义算子包安装目录（ops-nn-a5 仓 VENDOR_PACKAGE_NAME=custom_nn；兼容任意 vendor 目录名）。
    # 兼容两种安装布局：run 包官方安装器落 ${CANN_ROOT}/vendors/<vendor>（P2-4 实测路径，
    # CANN 9.0.x 起 opp 独立于 toolkit root）；旧布局 ${CANN_ROOT}/opp/vendors/<vendor>。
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
    # CANN 架构相关头文件目录（P2-5 实测）：vendor 头文件 #include "aclnn_util.h"（无前缀）与
    # "aclnn/aclnn_base.h" 分别位于 ${CANN_ROOT}/x86_64-linux/include/aclnnop 与 .../include/aclnn。
    file(GLOB CANN_ARCH_INC_GLOB "${CANN_ROOT}/*-linux/include")
    foreach(_arch_inc ${CANN_ARCH_INC_GLOB})
        if(EXISTS "${_arch_inc}/aclnn")
            list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_arch_inc}" "${_arch_inc}/aclnnop")
        endif()
    endforeach()
    # 兜底：仓库源码目录头文件（汇合验证阶段算子包未安装时，指向本仓 op_api）
    if(NOT CUSTOM_OP_INCLUDE_DIRS)
        file(GLOB _SRC_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../op_api")
        if(EXISTS "${_SRC_API_DIR}/${ACLNN_HEADER_NAME}")
            list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_SRC_API_DIR}")
            message(STATUS "Using in-repo op_api headers (operator package not installed yet)")
        endif()
    endif()

    if(NOT CUSTOM_OP_INCLUDE_DIRS)
        message(FATAL_ERROR
            "${ACLNN_HEADER_NAME} not found. Install the fused_linear_cross_entropy_loss_grad "
            "operator package (run custom_opp_*.run) or build with -DUSE_MOCK=ON for CPU self-test.")
    endif()
    foreach(_dir ${CUSTOM_OP_INCLUDE_DIRS})
        message(STATUS "Custom operator include dir: ${_dir}")
    endforeach()

    target_include_directories(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE
        ${CANN_ROOT}/include
        ${CUSTOM_OP_INCLUDE_DIRS}
    )

    find_library(CUST_OPAPI_LIB cust_opapi
        PATHS ${CUSTOM_OP_LIB_DIRS}
              ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
        NO_DEFAULT_PATH
    )
    # 说明：aclCreateTensor/aclDestroyTensor 符号在 libnnopbase.so（已本地实测验证链接依赖）
    # 【符号劫持防护（P2-6 实测踩坑）】官方 libopapi.so 内置同名算子 aclnnFusedLinearCrossEntropyLossGrad*
    # （旧平台白名单 910B/910_93，950 调用被 361001 拦截）。
    # 若仅链 libopapi.so（或 libcust_opapi.so 因 --as-needed 被 linker 丢弃），测试将静默调用
    # 官方内置版本而非 vendors 自定义算子——结果无效。处置：vendor 库置于链接序列最前 +
    # --no-as-needed 强制保留，保证 aclnn 符号优先解析到 vendors 实现并 FATAL 兜底。
    if(NOT CUST_OPAPI_LIB)
        message(FATAL_ERROR
            "libcust_opapi.so not found in vendor dirs. Real mode MUST link the vendor "
            "library: official libopapi.so ships a builtin same-name operator whose "
            "platform whitelist rejects Ascend950 (ret=361001).")
    endif()
    message(STATUS "Custom operator library: ${CUST_OPAPI_LIB}")
    target_link_options(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE
        "-Wl,--no-as-needed")
    target_link_libraries(test_aclnn_fused_linear_cross_entropy_loss_grad
        ${CUST_OPAPI_LIB}
        ${CANN_ROOT}/lib64/libascendcl.so
        ${CANN_ROOT}/lib64/libopapi.so
        ${CANN_ROOT}/lib64/libnnopbase.so
        dl pthread
    )
endif()

install(TARGETS test_aclnn_fused_linear_cross_entropy_loss_grad DESTINATION bin)
