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

# 注意：此实验版算子与index/masked_scatter（稳定版）同名
# op_api源文件已创建在 experimental/index/masked_scatter/op_api/ 目录中
# 当前仅编译kernel（op_kernel）部分

file(GLOB CURRENT_DIRS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/*)
if(NOT ENABLE_TEST AND NOT BENCHMARK)
    list(REMOVE_ITEM CURRENT_DIRS tests)
endif()
foreach(SUB_DIR ${CURRENT_DIRS})
    if(SUB_DIR STREQUAL "op_host" OR SUB_DIR STREQUAL "op_kernel" OR SUB_DIR STREQUAL "tests")
        continue()
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${SUB_DIR}/CMakeLists.txt")
        add_subdirectory(${SUB_DIR})
    endif()
endforeach()

# 在 aclnn_exclude 模式下，add_opapi_modules() 不创建 ophost_nn_opapi_obj 目标，
# 因此无法通过 target_sources 添加 hand-written op_api 源码。
# 改为直接往 opapi_nn 共享库目标添加源文件，绕过 opapi_obj 机制。

# 将 op_api 源文件直接加到最终共享库
file(GLOB __MASKED_SCATTER_OPAPI_SRCS
    "${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_masked_scatter.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_api/masked_scatter.cpp"
)
target_sources(opapi_nn PRIVATE ${__MASKED_SCATTER_OPAPI_SRCS})
target_include_directories(opapi_nn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/op_api)

# 安装头文件
if(DEFINED ACLNN_INC_INSTALL_DIR)
    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_masked_scatter.h
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/masked_scatter.h
        DESTINATION ${ACLNN_INC_INSTALL_DIR}
        OPTIONAL
    )
endif()
if(DEFINED ACLNN_OP_INC_INSTALL_DIR)
    install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_masked_scatter.h
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/masked_scatter.h
        DESTINATION ${ACLNN_OP_INC_INSTALL_DIR}
        OPTIONAL
    )
endif()
