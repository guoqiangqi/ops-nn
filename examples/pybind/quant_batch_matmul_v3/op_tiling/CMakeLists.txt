# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
find_package(ASC REQUIRED)

project(qbmmv3_tiling_runner LANGUAGES ASC CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ======================================================================================
# 源文件配置
# ======================================================================================
set(TILING_SOURCES
    quant_batch_matmul_v3_basic_tiling.cpp
    quant_batch_matmul_v3_tiling_base.cpp
    quant_batch_matmul_v3_tiling_cache.cpp
    quant_batch_matmul_v3_tiling.cpp
)

# C++ 主程序：手动构造 Context 并调用 tiling
set(MAIN_CPP
    main.cpp  # 你需要创建这个文件，见下方示例
)

# ======================================================================================
# 可执行文件（纯 C++，无 Python）
# ======================================================================================
add_executable(qbmmv3_tiling_runner 
    ${TILING_SOURCES}
    ${MAIN_CPP}
)

target_include_directories(qbmmv3_tiling_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/op_host/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/
    /mnt/workspace/gitCode/cann/ops-nn/common/inc/
    /mnt/workspace/gitCode/cann/ops-nn/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/base/
    /home/developer/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/3rd/ops_legacy/op_tiling/
    /home/developer/Ascend/cann/aarch64-linux/asc/include/
    /home/developer/Ascend/cann/aarch64-linux/include/
)
set(CANN_ROOT /home/developer/Ascend/cann/aarch64-linux/)
target_link_directories(qbmmv3_tiling_runner PRIVATE
    ${CANN_ROOT}/lib64
)

# 链接 tiling 相关库
target_link_libraries(qbmmv3_tiling_runner PRIVATE
    # tiling_api
    # register
    # platform
    # unified_dlog
    # dl
    # m
    # graph_base
    # 2. 然后链接静态库（tiling_api 依赖后面的库）
    tiling_api

    # 3. 最后链接共享库（提供符号实现）
    c_sec           # 提供 memcpy_s 等安全函数
    register
    platform
    unified_dlog
    graph_base
    runtime         # 可能也需要
    
    # 4. 系统库放最后
    dl
    m
    pthread
    rt
)

# ======================================================================================
# NPU 编译选项配置
# ======================================================================================
target_compile_options(qbmmv3_tiling_runner PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-2201>
)

# 如果是 ASC 语言，需要特殊处理链接（通常 tiling 代码是 host 侧，可能不需要特殊链接）
set_target_properties(qbmmv3_tiling_runner PROPERTIES
    ASC_SOURCE_PROPERTY "${TILING_SOURCES}"
)

target_compile_options(qbmmv3_tiling_runner PRIVATE
    -g              # 调试符号
    -O0             # 不优化（调试时必需）
    # 或者 -Og       # 适度优化，保留调试信息（推荐）
)
