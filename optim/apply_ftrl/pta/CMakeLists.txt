# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# apply_ftrl PTA (PyTorch Adapter) — kernel 直调 单一实现.
# ----------------------------------------------------------------------------
#   本目录是 ApplyFtrl 直调流程的唯一实现（op_host + op_kernel），examples/ 与
#   tests/harness/ 直接引用这里的 .asc 源，不再各自拷贝。本 CMake 产出两个消费端：
#     * apply_ftrl_direct  —— CLI 直调 harness（example/ST 共用可执行）
#     * apply_ftrl_pta.so  —— torch_npu pybind 适配层（PyTorch Adapter）
#
#   NPU 架构 dav-3510 (Ascend950PR / arch35)。生产 RegBase kernel 头
#   (op_kernel/arch35/apply_ftrl_regbase.h, __VEC_SCOPE__ MicroAPI) 仅在 device pass。
# ============================================================================

cmake_minimum_required(VERSION 3.16)

# pta 是本地开发/测试工具（CLI 直调 harness + torch_npu pybind 适配层），不进上库
# 编包流程：ops-nn 编包时 cmake/func.cmake::add_op_subdirectory 会 glob 算子子目录并
# add_subdirectory 每个含 CMakeLists.txt 的目录，若不拦截，pta 的 pybind 会随包编译，
# 其 torch 头在 CI 老 GCC(<9) 上 #error 导致整包失败。standalone 构建（pta/build.sh
# 直接 `cmake <pta>`）时 pta 为顶层，CMAKE_SOURCE_DIR == 本目录，正常构建；被 ops-nn
# 顶层 add_subdirectory 拉入时两者不等，直接 return，不产出任何 target。
if(NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    message(STATUS "apply_ftrl/pta: skipped in package build (dev/test-only, not packaged)")
    return()
endif()

find_package(ASC REQUIRED)

project(apply_ftrl_pta LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# atvoss 头文件根（apply_ftrl_tiling_data.h 自包含，但 kernel 头依赖 atvoss）
set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/x86_64-linux/pkg_inc/op_common")
if(NOT EXISTS "${ATVOSS_INC_ROOT}/atvoss/elewise/elewise_base_struct.h")
    set(ATVOSS_INC_ROOT "$ENV{ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/op_common")
endif()

# 生产 kernel/tiling-data 头目录（被测代码）
set(OP_KERNEL_ARCH35 "${CMAKE_CURRENT_SOURCE_DIR}/../op_kernel/arch35")

set(PTA_CORE_INCLUDES
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${OP_KERNEL_ARCH35}
    ${ATVOSS_INC_ROOT}
)
set(PTA_CANN_LIBS tiling_api register platform unified_dlog dl m graph_base)

# ----------------------------------------------------------------------------
# 共享直调核心：device kernel + <<<>>> dispatch（唯一含 bisheng launch 语法的 TU）。
# 编成 STATIC lib，CLI 与 pybind .so 复用，PIC 以便进 .so。
# ----------------------------------------------------------------------------
add_library(apply_ftrl_direct_core STATIC
    op_host/apply_ftrl_launch.asc
    op_kernel/apply_ftrl_direct_kernel.asc
)
target_include_directories(apply_ftrl_direct_core PUBLIC ${PTA_CORE_INCLUDES})
target_link_libraries(apply_ftrl_direct_core PUBLIC ${PTA_CANN_LIBS})
target_compile_options(apply_ftrl_direct_core PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)

# ----------------------------------------------------------------------------
# CLI 直调 harness（example/ST 共用可执行）
# ----------------------------------------------------------------------------
add_executable(apply_ftrl_direct op_host/apply_ftrl_direct.asc)
target_include_directories(apply_ftrl_direct PRIVATE ${PTA_CORE_INCLUDES})
target_link_libraries(apply_ftrl_direct PRIVATE apply_ftrl_direct_core ${PTA_CANN_LIBS})
target_compile_options(apply_ftrl_direct PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)

# ----------------------------------------------------------------------------
# PyTorch Adapter pybind 模块（torch_npu device tensor）
# ----------------------------------------------------------------------------
option(BUILD_PTA_PYBIND "Build the torch_npu pybind adapter (apply_ftrl_pta.so)" ON)
if(BUILD_PTA_PYBIND)
    find_program(PYTHON_EXE NAMES python3 python REQUIRED)

    execute_process(COMMAND ${PYTHON_EXE} -c
        "from torch.utils.cpp_extension import include_paths;print(';'.join(include_paths()))"
        OUTPUT_VARIABLE TORCH_INCLUDE_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _torch_rc)
    execute_process(COMMAND ${PYTHON_EXE} -c
        "from torch.utils.cpp_extension import library_paths;print(';'.join(library_paths()))"
        OUTPUT_VARIABLE TORCH_LIBRARY_DIRS OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND ${PYTHON_EXE} -c
        "import os,torch_npu;print(os.path.dirname(torch_npu.__file__))"
        OUTPUT_VARIABLE TORCH_NPU_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND ${PYTHON_EXE} -c
        "import sysconfig;print(sysconfig.get_path('include'))"
        OUTPUT_VARIABLE PYTHON_INCLUDE_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND ${PYTHON_EXE} -c
        "import torch;print(1 if torch.compiled_with_cxx11_abi() else 0)"
        OUTPUT_VARIABLE TORCH_CXX11_ABI OUTPUT_STRIP_TRAILING_WHITESPACE)

    if(NOT _torch_rc EQUAL 0)
        message(WARNING "torch not importable -> skipping apply_ftrl_pta pybind module")
    else()
        set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
        if(NOT EXISTS "${ACL_INCLUDE_DIR}/acl/acl.h")
            set(ACL_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/x86_64-linux/include")
        endif()

        add_library(apply_ftrl_pta MODULE pybind/apply_ftrl_pta.cpp)
        set_target_properties(apply_ftrl_pta PROPERTIES PREFIX "" SUFFIX ".so")
        target_include_directories(apply_ftrl_pta PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host
            ${OP_KERNEL_ARCH35}
            ${TORCH_INCLUDE_DIRS}
            ${TORCH_NPU_ROOT}/include
            ${TORCH_NPU_ROOT}/include/third_party
            ${PYTHON_INCLUDE_DIR}
            ${ACL_INCLUDE_DIR}
        )
        target_compile_definitions(apply_ftrl_pta PRIVATE _GLIBCXX_USE_CXX11_ABI=${TORCH_CXX11_ABI})
        target_link_directories(apply_ftrl_pta PRIVATE
            ${TORCH_LIBRARY_DIRS}
            ${TORCH_NPU_ROOT}/lib
            $ENV{ASCEND_HOME_PATH}/lib64
        )
        # ASC executables auto-link the device runtime archive; a plain CXX MODULE
        # does not, so the core lib's launch stubs (e.g. ReportAscendProf) would be
        # undefined at dlopen. Add libascendc_runtime.a explicitly, after the core lib.
        set(ASCENDC_RUNTIME_LIB "$ENV{ASCEND_HOME_PATH}/lib64/libascendc_runtime.a")
        if(NOT EXISTS "${ASCENDC_RUNTIME_LIB}")
            set(ASCENDC_RUNTIME_LIB "$ENV{ASCEND_HOME_PATH}/x86_64-linux/lib64/libascendc_runtime.a")
        endif()
        target_link_libraries(apply_ftrl_pta PRIVATE
            apply_ftrl_direct_core
            ${ASCENDC_RUNTIME_LIB}
            ${PTA_CANN_LIBS}
            ascendcl
            torch torch_cpu c10 torch_python torch_npu
        )
        message(STATUS "apply_ftrl_pta pybind adapter enabled (torch ABI=${TORCH_CXX11_ABI})")
    endif()
endif()

message(STATUS "apply_ftrl PTA build: --npu-arch=dav-3510 (Ascend950PR / arch35)")
message(STATUS "  atvoss include root: ${ATVOSS_INC_ROOT}")
message(STATUS "  op_kernel/arch35   : ${OP_KERNEL_ARCH35}")
