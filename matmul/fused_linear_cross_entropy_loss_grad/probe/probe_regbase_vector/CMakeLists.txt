# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details on how to use this file.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

# ============================================================================
# CMake 构建配置 - Ascend C Kernel 直调（probe_regbase_vector 模板穿刺，迭代二穿刺2）
# 目标芯片：Ascend 950PR（dav-3510）；容器 w30038782 / CANN 9.0.1
# A/B 对比：Vector 段 RegBase（__VEC_SCOPE__）vs MemBase 兼容基线 + tile 扫描 + GEMM 负载均衡
# ============================================================================
cmake_minimum_required(VERSION 3.16)

find_package(ASC REQUIRED)

project(probe_regbase LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)

set(ASC_INC "$ENV{ASCEND_HOME_PATH}/x86_64-linux/asc/include")
set(HLAPI_INC "$ENV{ASCEND_HOME_PATH}/x86_64-linux/ascendc/include/highlevel_api")

# ============================================================================
# Target：可执行文件（直调验证，host+kernel 一体编译）
# ============================================================================
add_executable(probe_regbase op_host/probe_regbase_host.asc)

target_include_directories(probe_regbase PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/op_host
    ${ASC_INC}              # host 侧 tiling/matrix、utils/tiling/platform、adv_api kernel_tiling
    ${HLAPI_INC}            # host/kernel 共享 kernel_tiling（AscendC::tiling::TCubeTiling）
)

target_link_libraries(probe_regbase PRIVATE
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
target_compile_options(probe_regbase PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
)
