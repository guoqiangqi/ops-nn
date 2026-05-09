# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.index.masked_scatter.CMakeLists.txt (experimental) ")

# 注意：此实验版算子与index/masked_scatter（稳定版）同名，编译op_api时会产生目标名称冲突。
# op_api源文件已创建在 experimental/index/masked_scatter/op_api/ 目录中，
# 如需编译到 libcust_opapi.so，需要从顶层CMake或build.sh层面统一处理。
#
# 当前仅编译kernel（op_kernel）部分，op_api部分后续由CANN构建系统统一处理。

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
foreach(SUB_DIR ${CURRENT_DIRS})
    if(SUB_DIR STREQUAL "op_host" OR SUB_DIR STREQUAL "op_kernel" OR SUB_DIR STREQUAL "tests")
        continue()
    endif()
    if(SUB_DIR STREQUAL "op_api")
        # 使用 include 而不是 add_subdirectory，避免重配置时二进制目录冲突
        include(${CMAKE_CURRENT_SOURCE_DIR}/op_api/CMakeLists.txt)
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()
