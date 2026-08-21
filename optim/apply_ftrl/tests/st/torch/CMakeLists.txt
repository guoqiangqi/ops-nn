# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# CMakeLists.txt —— apply_ftrl PyTorch ST 适配层（libtorch_adapter.so）
#
# 被测符号 aclnnInnerApplyFtrl / ...GetWorkspaceSize 由自定义算子包 customize_nn 提供
# （libcust_opapi.so）。torch_adapter.cpp 已内联 extern "C" 声明，故无需依赖 vendor 头目录。
cmake_minimum_required(VERSION 3.14)
project(aclnn_apply_ftrl_torch_test)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------
find_package(Torch REQUIRED)
message(STATUS "PyTorch version: ${TORCH_VERSION}")

# ---------------------------------------------------------------------------
# CANN
# ---------------------------------------------------------------------------
if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH environment variable is not set!")
endif()
set(CANN_ROOT $ENV{ASCEND_HOME_PATH})
if(NOT EXISTS "${CANN_ROOT}")
    message(FATAL_ERROR "ASCEND_HOME_PATH (${CANN_ROOT}) does not exist!")
endif()
set(ASCENDCL_INCLUDE_DIRS ${CANN_ROOT}/include)
set(ASCENDCL_LIBRARIES     ${CANN_ROOT}/lib64/libascendcl.so)
set(CANN_LIBRARIES         ${CANN_ROOT}/lib64/libopapi.so)
message(STATUS "CANN_ROOT: ${CANN_ROOT}")

# ---------------------------------------------------------------------------
# torch_npu
# ---------------------------------------------------------------------------
execute_process(
    COMMAND python3 -c "import torch_npu, os; print(os.path.dirname(torch_npu.__file__))"
    OUTPUT_VARIABLE TORCH_NPU_ROOT
    OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
if(NOT TORCH_NPU_ROOT)
    message(FATAL_ERROR "torch_npu not found (python3 -c 'import torch_npu').")
endif()
set(TORCH_NPU_INCLUDE_DIR "${TORCH_NPU_ROOT}/include")
find_library(TORCH_NPU_LIBRARY torch_npu PATHS ${TORCH_NPU_ROOT}/lib)
if(NOT TORCH_NPU_LIBRARY)
    message(FATAL_ERROR "torch_npu library not found under ${TORCH_NPU_ROOT}/lib")
endif()
message(STATUS "torch_npu: ${TORCH_NPU_LIBRARY}")

# ---------------------------------------------------------------------------
# 自定义算子包（vendor customize_nn，提供 aclnnInnerApplyFtrl* 符号）
#   默认在工作区部署树 custom_opp 下查找；可用 -DCUSTOM_OPP_PATH=<...> 覆盖。
# ---------------------------------------------------------------------------
set(CUSTOM_OPP_PATH "${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../custom_opp"
    CACHE PATH "custom opp deploy tree root")
find_library(CUSTOM_OP_LIBRARY cust_opapi
    PATHS
        ${CUSTOM_OPP_PATH}/vendors/customize_nn/op_api/lib
        $ENV{ASCEND_CUSTOM_OPP_PATH}/vendors/customize_nn/op_api/lib
        ${CANN_ROOT}/opp/vendors/customize_nn/op_api/lib)
if(NOT CUSTOM_OP_LIBRARY)
    message(FATAL_ERROR "libcust_opapi.so (vendor customize_nn) not found. "
                        "Set -DCUSTOM_OPP_PATH=<deploy tree>.")
endif()
message(STATUS "custom op lib: ${CUSTOM_OP_LIBRARY}")

# ---------------------------------------------------------------------------
# 共享库
# ---------------------------------------------------------------------------
add_library(torch_adapter SHARED torch_adapter.cpp)

target_include_directories(torch_adapter PRIVATE
    ${TORCH_INCLUDE_DIRS}
    ${TORCH_NPU_INCLUDE_DIR}
    ${ASCENDCL_INCLUDE_DIRS})

target_link_libraries(torch_adapter PRIVATE
    ${TORCH_LIBRARIES}
    ${ASCENDCL_LIBRARIES}
    ${CANN_LIBRARIES}
    ${CANN_ROOT}/lib64/libnnopbase.so
    ${CUSTOM_OP_LIBRARY}
    ${TORCH_NPU_LIBRARY})

get_filename_component(CUSTOM_OP_LIB_DIR ${CUSTOM_OP_LIBRARY} DIRECTORY)
get_filename_component(TORCH_NPU_LIB_DIR ${TORCH_NPU_LIBRARY} DIRECTORY)
target_link_options(torch_adapter PRIVATE
    "-Wl,-rpath,${CUSTOM_OP_LIB_DIR}"
    "-Wl,-rpath,${CANN_ROOT}/lib64"
    "-Wl,-rpath,${TORCH_NPU_LIB_DIR}")

message(STATUS "========================================")
message(STATUS "  Output: libtorch_adapter.so")
message(STATUS "  Test:   python3 ../test.py --lib ./libtorch_adapter.so")
message(STATUS "========================================")
