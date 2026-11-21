# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms of the
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You should have received a copy of the License along with
# this program. If not, see <http://opensource.org/licenses/MIT>.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR
# PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt for fused_linear_cross_entropy_loss_grad PyTorch ST test
# 构建产物：libtorch_adapter.so（PyTorch 适配层，ACLNN 两段式封装）
#
# 用法（容器内，需先 source CANN 环境）：
#   mkdir -p build && cd build
#   cmake .. -DCMAKE_PREFIX_PATH=$(python3 -c "import torch; print(torch.utils.cmake_prefix_path)")
#   make -j
#   python3 ../test.py --lib ./libtorch_adapter.so
#
# 【符号劫持防护】（P2-6 实测踩坑，与 C++ ST CMakeLists 同款先例）：
#   官方 libopapi.so 内置同名算子 aclnnFusedLinearCrossEntropyLossGrad*（旧平台白名单
#   910B/910_93，Ascend950 调用被 361001 拦截）。若适配库的 aclnn 符号解析到官方内置版本，
#   测试将静默调用错误实现——结果无效。处置：
#     1) vendor libcust_opapi.so 置于链接序列最前 + -Wl,--no-as-needed 强制保留；
#     2) rpath 指向 vendor lib 目录，保证运行时依赖优先加载 vendor 实现；
#     3) 运行前 source vendor set_env.bash（ASCEND_CUSTOM_OPP_PATH，缺失时 561103）。
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.18)
project(aclnn_fused_linear_cross_entropy_loss_grad_torch_test)

# torch 2.14 dev 要求 C++20（torch/all.h 内 #error C++20 or later）
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# ============================================================================
# Find PyTorch（-DCMAKE_PREFIX_PATH=.../torch/share/cmake）
# ============================================================================
find_package(Torch REQUIRED)
message(STATUS "PyTorch version: ${TORCH_VERSION}")
message(STATUS "PyTorch path: ${TORCH_INSTALL_PREFIX}")

# ============================================================================
# Find CANN（ASCEND_HOME_PATH，由 set_env.sh 设置）
# ============================================================================
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH environment variable is not set! "
            "source /usr/local/Ascend/ascend-toolkit/set_env.sh first.")
endif()
if(NOT EXISTS "$ENV{ASCEND_HOME_PATH}")
    message(FATAL_ERROR "ASCEND_HOME_PATH directory does not exist!")
endif()
set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
message(STATUS "CANN_ROOT: ${CANN_ROOT}")

# ============================================================================
# Find torch_npu（python 包 include/lib）
# ============================================================================
execute_process(
    COMMAND python3 -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET
)
if(NOT TORCH_NPU_ROOT)
    message(FATAL_ERROR "torch_npu python package not found")
endif()
set(TORCH_NPU_INCLUDE_DIR "${TORCH_NPU_ROOT}/include")
find_library(TORCH_NPU_LIBRARY torch_npu
    PATHS ${TORCH_NPU_ROOT}/lib
    PATH_SUFFIXES lib
)
if(NOT TORCH_NPU_LIBRARY)
    message(FATAL_ERROR "torch_npu library not found in ${TORCH_NPU_ROOT}/lib")
endif()
message(STATUS "torch_npu include dir: ${TORCH_NPU_INCLUDE_DIR}")
message(STATUS "torch_npu library: ${TORCH_NPU_LIBRARY}")

# ============================================================================
# Find 自定义算子包 vendor（头文件 + libcust_opapi.so；兼容新旧两种安装布局）
#   新布局 ${CANN_ROOT}/vendors/<vendor>（CANN 9.0.x 官方安装器）
#   旧布局 ${CANN_ROOT}/opp/vendors/<vendor>
# ============================================================================
set(ACLNN_HEADER_NAME aclnn_fused_linear_cross_entropy_loss_grad.h)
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
# CANN 架构相关头文件目录（vendor 头文件 #include "aclnn_util.h" 与
# "aclnn/aclnn_base.h" 分别位于 ${CANN_ROOT}/<arch>-linux/include/aclnnop 与 .../include/aclnn）
file(GLOB CANN_ARCH_INC_GLOB "${CANN_ROOT}/*-linux/include")
foreach(_arch_inc ${CANN_ARCH_INC_GLOB})
    if(EXISTS "${_arch_inc}/aclnn")
        list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_arch_inc}" "${_arch_inc}/aclnnop")
    endif()
endforeach()
if(NOT CUSTOM_OP_INCLUDE_DIRS)
    # 兜底：仓库源码目录头文件（算子包未安装时，指向本仓 op_host/op_api）
    file(GLOB _SRC_API_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../op_host/op_api")
    if(EXISTS "${_SRC_API_DIR}/${ACLNN_HEADER_NAME}")
        list(APPEND CUSTOM_OP_INCLUDE_DIRS "${_SRC_API_DIR}")
        message(STATUS "Using in-repo op_api headers (operator package not installed)")
    endif()
endif()
if(NOT CUSTOM_OP_INCLUDE_DIRS)
    message(FATAL_ERROR "${ACLNN_HEADER_NAME} not found. Install the "
            "fused_linear_cross_entropy_loss_grad operator package first, or check vendors dirs.")
endif()
foreach(_dir ${CUSTOM_OP_INCLUDE_DIRS})
    message(STATUS "Custom operator include dir: ${_dir}")
endforeach()

find_library(CUST_OPAPI_LIB cust_opapi
    PATHS ${CUSTOM_OP_LIB_DIRS}
          ${CANN_ROOT}/opp/vendors/custom_nn/op_api/lib
    NO_DEFAULT_PATH
)
if(NOT CUST_OPAPI_LIB)
    message(FATAL_ERROR "libcust_opapi.so not found in vendor dirs. The torch adapter MUST "
            "link the vendor library first: official libopapi.so ships a builtin same-name "
            "operator whose platform whitelist rejects Ascend950 (ret=361001).")
endif()
message(STATUS "Custom operator library: ${CUST_OPAPI_LIB}")

# ============================================================================
# Build shared library
# ============================================================================
add_library(torch_adapter SHARED
    torch_adapter.cpp
)

target_include_directories(torch_adapter PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIR}
    ${CANN_ROOT}/include
    ${CUSTOM_OP_INCLUDE_DIRS}
)

# 【符号劫持防护】vendor 库置于链接序列最前 + --no-as-needed 强制保留
target_link_options(torch_adapter PRIVATE "-Wl,--no-as-needed")
target_link_libraries(torch_adapter PRIVATE
    ${CUST_OPAPI_LIB}
    ${CANN_ROOT}/lib64/libascendcl.so
    ${CANN_ROOT}/lib64/libopapi.so
    ${CANN_ROOT}/lib64/libnnopbase.so
    ${TORCH_LIBRARIES}
    ${TORCH_NPU_LIBRARY}
)

# Set rpath：vendor lib 目录优先（运行时依赖加载顺序保障）
get_filename_component(CUSTOM_OP_LIB_DIR ${CUST_OPAPI_LIB} DIRECTORY)
get_filename_component(TORCH_NPU_LIB_DIR ${TORCH_NPU_LIBRARY} DIRECTORY)
target_link_options(torch_adapter PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
    "-Wl,-rpath,${CANN_ROOT}/lib64"
    "-Wl,-rpath,${TORCH_NPU_LIB_DIR}"
)

install(TARGETS torch_adapter DESTINATION lib)

message(STATUS "")
message(STATUS "========================================")
message(STATUS "Build config:")
message(STATUS "  Output: libtorch_adapter.so")
message(STATUS "  Test:   python3 ../test.py --lib ./libtorch_adapter.so")
message(STATUS "  Golden: python3 ../test.py --golden-only   (无 NPU 可跑)")
message(STATUS "========================================")
message(STATUS "")
