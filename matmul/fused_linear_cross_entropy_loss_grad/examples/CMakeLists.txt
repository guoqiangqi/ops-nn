# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You should have received a copy of the License along with
# this program. If not, see <http://opensource.org/licenses/MIT>.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A
# PARTICULAR PURPOSE.
# See the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for fused_linear_cross_entropy_loss_grad aclnn 调用示例
#
# 独立构建（Ascend 950PR/950DT 环境，需先安装本算子 run 包，vendor 默认 custom_nn）：
#   source /usr/local/Ascend/ascend-toolkit/set_env.sh
#   mkdir -p build && cd build && cmake .. && make -j
#   （或直接执行上级目录的 run.sh，自动完成环境/构建/运行）
#
# 【主构建守卫】matmul/CMakeLists.txt 会递归 add_subdirectory 所有含 CMakeLists.txt 的子目录；
#   被 ops-nn 主构建拉入时直接 return（示例不参与算子包构建），仅独立 cmake 时生效。
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.10)

if(NOT CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    return() # 被仓库主构建递归拉入，示例不参与 ops 包构建
endif()

project(aclnn_fused_linear_cross_entropy_loss_grad_example)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ---- CANN 环境（ASCEND_HOME_PATH，由 ascend-toolkit/set_env.sh 设置） ----
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH environment variable is not set! "
            "source /usr/local/Ascend/ascend-toolkit/set_env.sh first.")
endif()
set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
if(NOT EXISTS "${CANN_ROOT}")
    message(FATAL_ERROR "ASCEND_HOME_PATH directory does not exist: ${CANN_ROOT}")
endif()
message(STATUS "CANN_ROOT: ${CANN_ROOT}")

# ---- 自定义算子包 vendor（头文件 + libcust_opapi.so；兼容两种安装布局） ----
#   新布局 ${CANN_ROOT}/vendors/<vendor>（CANN 9.0.x 官方安装器）
#   旧布局 ${CANN_ROOT}/opp/vendors/<vendor>
set(ACLNN_HEADER_NAME aclnn_fused_linear_cross_entropy_loss_grad.h)
file(GLOB CUST_VENDOR_INC_GLOB "${CANN_ROOT}/vendors/*/op_api/include")
file(GLOB CUST_VENDOR_INC_GLOB2 "${CANN_ROOT}/opp/vendors/*/op_api/include")
list(APPEND CUST_VENDOR_INC_GLOB ${CUST_VENDOR_INC_GLOB2})
set(CUSTOM_OP_INCLUDE_DIRS "")
set(CUSTOM_OP_LIB_DIRS "")
foreach(_inc_dir ${CUST_VENDOR_INC_GLOB})
    if(EXISTS "${_inc_dir}/${ACLNN_HEADER_NAME}")
        list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_inc_dir}")
        get_filename_component(_lib_dir "${_inc_dir}" DIRECTORY)
        list(APPEND CUSTOM_OP_LIB_DIRS "${_lib_dir}/lib")
    endif()
endforeach()
# CANN 架构相关头文件目录：vendor 头文件 #include "aclnn_util.h"（无前缀）与
# "aclnn/aclnn_base.h" 分别位于 ${CANN_ROOT}/<arch>-linux/include/aclnnop 与 .../include/aclnn
file(GLOB CANN_ARCH_INC_GLOB "${CANN_ROOT}/*-linux/include")
foreach(_arch_inc ${CANN_ARCH_INC_GLOB})
    if(EXISTS "${_arch_inc}/aclnn")
        list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_arch_inc}" "${_arch_inc}/aclnnop")
    endif()
endforeach()
if(NOT CUSTOM_OP_INCLUDE_DIRS)
    message(FATAL_ERROR "${ACLNN_HEADER_NAME} not found. Install the fused_linear_cross_entropy_loss_grad "
            "operator run package first (bash build.sh --soc=ascend950 in ops-nn-a5 repo).")
endif()
foreach(_dir ${CUSTOM_OP_INCLUDE_DIRS})
    message(STATUS "Custom operator include dir: ${_dir}")
endforeach()

find_library(CUST_OPAPI_LIB cust_opapi
    PATHS ${CUSTOM_OP_LIB_DIRS}
    NO_DEFAULT_PATH
)
# 【符号劫持防护】官方 libopapi.so 内置同名算子 aclnnFusedLinearCrossEntropyLossGrad*（旧平台
# 白名单 910B/910_93，Ascend950 调用被 361001 拦截）。若示例的 aclnn 符号解析到官方内置版本，
# 将静默调用错误实现——结果无效。处置：vendor 库置于链接序列最前 + --no-as-needed 强制保留，
# 保证 aclnn 符号优先解析到 vendors 实现。
if(NOT CUST_OPAPI_LIB)
    message(FATAL_ERROR "libcust_opapi.so not found in vendor dirs. The example MUST link the vendor "
            "library: official libopapi.so ships a builtin same-name operator whose platform whitelist "
            "rejects Ascend950 (ret=361001).")
endif()
message(STATUS "Custom operator library: ${CUST_OPAPI_LIB}")

add_executable(test_aclnn_fused_linear_cross_entropy_loss_grad
               test_aclnn_fused_linear_cross_entropy_loss_grad.cpp)

target_include_directories(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE
    ${CANN_ROOT}/include
    ${CUSTOM_OP_INCLUDE_DIRS}
)

target_link_options(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE "-Wl,--no-as-needed")
target_link_libraries(test_aclnn_fused_linear_cross_entropy_loss_grad
    ${CUST_OPAPI_LIB}
    ${CANN_ROOT}/lib64/libascendcl.so
    ${CANN_ROOT}/lib64/libopapi.so
    ${CANN_ROOT}/lib64/libnnopbase.so
    dl pthread
)

# rpath 指向 vendor lib 目录：运行时 aclnn 符号优先加载 vendors 实现
get_filename_component(CUSTOM_OP_LIB_DIR ${CUST_OPAPI_LIB} DIRECTORY)
target_link_options(test_aclnn_fused_linear_cross_entropy_loss_grad PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
    "-Wl,-rpath,${CANN_ROOT}/lib64"
)

message(STATUS "")
message(STATUS "========================================")
message(STATUS "Build config:")
message(STATUS "  Output: test_aclnn_fused_linear_cross_entropy_loss_grad")
message(STATUS "  Run:     ./test_aclnn_fused_linear_cross_entropy_loss_grad")
message(STATUS "========================================")
