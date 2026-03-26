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
    op_tiling/quant_batch_matmul_v3_basic_tiling.asc
    op_tiling/quant_batch_matmul_v3_tiling_base.asc
    op_tiling/quant_batch_matmul_v3_tiling_cache.asc
    op_tiling/quant_batch_matmul_v3_tiling.asc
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
    ${CMAKE_CURRENT_SOURCE_DIR}/../../..
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/op_host/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/
    /mnt/workspace/gitCode/cann/ops-nn/common/inc/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/op_common/
    /home/developer/Ascend/cann/aarch64-linux/pkg_inc/base/
    /home/developer/Ascend/cann/opp/built-in/op_impl/ai_core/tbe/impl/ops_transformer/ascendc/3rd/ops_legacy/op_tiling/
)

# 链接 tiling 相关库
target_link_libraries(qbmmv3_tiling_runner PRIVATE
    tiling_api
    register
    platform
    unified_dlog
    dl
    m
    graph_base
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