# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
#
# ChunkLoss device kernel：ascend950 / arch35 手写 Cube + Reg VF。

if(NOT ASCEND_COMPUTE_UNIT STREQUAL "ascend950")
    message(STATUS "ChunkLoss: skip kernel for ${ASCEND_COMPUTE_UNIT} (only ascend950 supported)")
    return()
endif()

add_ops_compile_options(ChunkLoss
    OPTIONS
        "-I${CMAKE_CURRENT_SOURCE_DIR}"
        "-O3")

add_kernel_sources(
    COMPUTE_UNITS ascend950
)
