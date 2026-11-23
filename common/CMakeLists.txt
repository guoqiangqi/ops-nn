# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
foreach(SUB_DIR ${CURRENT_DIRS})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

add_subdirectory(src/framework)
# 单算子选择性构建（build.sh --ops= 即 ASCEND_OP_NAME 已定义）时不挂载桩注册目录：桩仅登记 fe pass
# 名字，pattern 实现分散在各算子模块目录、会随 --ops 裁剪（func.cmake add_category_subdirectory
# 按 ASCEND_OP_NAME 过滤），名字与实现分离会使 GE 图优化按名查 pattern 得 nullptr、报
# E29999（issue #9971）。单算子包的内置 pass 注册表由全量部署的基础环境提供；
# 判定依据 build.sh 约定：不带 --ops 传 -UASCEND_OP_NAME（未定义=全量构建），
# 带 --ops 传 -DASCEND_OP_NAME=算子列表（已定义=单算子选择性构建）
if(NOT DEFINED ASCEND_OP_NAME)
    add_subdirectory(src/op_graph)
endif()
add_subdirectory(src/op_graph/cube_utils)
add_subdirectory(src/op_graph/fusion_pass)
