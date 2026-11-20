# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software and you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CMake 构建配置 - Ascend C Kernel 直调（probe_highperf_fp16_int32 模板穿刺）
# 目标芯片：Ascend 950PR（dav-3510）；容器 w30038782 / CANN 9.0.1
# ============================================================================
cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(flceg_probe LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(ASC_INC "$ENV{ASCEND_HOME_PATH}/x86_64-linux/asc/include")
set(HLAPI_INC "$ENV{ASCEND_HOME_PATH}/x86_64-linux/ascendc/include/highlevel_api")

# ============================================================================
# Target：可执行文件（直调验证，host+kernel 一体编译）
# ============================================================================
add_executable(flceg_probe op_host/flceg_probe.asc)

target_include_directories(flceg_probe PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASC_INC}              # host 侧 tiling/matrix、utils/tiling/platform
    ${HLAPI_INC}            # host/kernel 共享 kernel_tiling/kernel_tiling.h（AscendC::tiling::TCubeTiling）
)

target_link_libraries(flceg_probe PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
    ascendcl
)

# A5（DAV_3510）
target_compile_options(flceg_probe PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
if(DEFINED FLCEG_DEBUG_COPYBACK)
    target_compile_definitions(flceg_probe PRIVATE FLCEG_DEBUG_COPYBACK=1)
endif()
if(DEFINED FLCEG_DEBUG_STEP5)
    target_compile_definitions(flceg_probe PRIVATE FLCEG_DEBUG_STEP5=1)
endif()
if(DEFINED FLCEG_DEBUG_STEP4)
    target_compile_definitions(flceg_probe PRIVATE FLCEG_DEBUG_STEP4=1)
endif()
if(DEFINED FLCEG_DEBUG_STEP3)
    target_compile_definitions(flceg_probe PRIVATE FLCEG_DEBUG_STEP3=1)
endif()
if(DEFINED FLCEG_DEBUG_STEP2)
    target_compile_definitions(flceg_probe PRIVATE FLCEG_DEBUG_STEP2=1)
endif()
