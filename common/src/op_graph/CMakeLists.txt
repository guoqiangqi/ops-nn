# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# 单算子选择性构建（build.sh --ops= 即 -DASCEND_OP_NAME= 非空）时整体不编入：桩仅登记 fe pass
# 名字，pattern 实现分散在各算子模块目录内、会随 --ops 裁剪（func.cmake add_category_subdirectory
# 按 ASCEND_OP_NAME 过滤），名字与实现分离会使 GE 图优化按名查 pattern 得 nullptr、报
# E29999（issue #9971）。单算子包的内置 pass 注册表由全量部署的基础环境提供，包自身不接管；
# 判定形式与 func.cmake/ut.cmake 既有 ASCEND_OP_NAME 过滤保持一致（空串=全量构建）
if(NOT "${ASCEND_OP_NAME}" STREQUAL "")
    return()
endif()

# 仅收集本目录顶层源文件；子目录 cube_utils/fusion_pass 由各自 CMakeLists 独立编入，避免源文件重复编译
file(GLOB OP_GRAPH_COMMON_SRCS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
if(OP_GRAPH_COMMON_SRCS)
    add_graph_plugin_modules()
    target_include_directories(${GRAPH_PLUGIN_NAME}_obj PRIVATE
        ${OPS_NN_DIR}/common/stub/inc/op_graph
    )
    # 仅编译 soc 含 ascend950 时注入平台宏，桩注册内容才编入
    if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT)
        set_source_files_properties(${OP_GRAPH_COMMON_SRCS} PROPERTIES
            COMPILE_DEFINITIONS OP_GRAPH_NN_ASCEND950=1
        )
    endif()
    target_sources(${GRAPH_PLUGIN_NAME}_obj PRIVATE ${OP_GRAPH_COMMON_SRCS})
endif()
