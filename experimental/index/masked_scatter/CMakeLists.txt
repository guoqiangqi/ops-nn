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

# 在 --experimental 模式下，add_category_subdirectory 不会处理稳定版算子目录，
# 因此 ophost_nn_opapi_obj 目标不会被稳定版的 add_modules_sources 创建。
# 这里手动创建该目标，然后将 op_api 源文件添加进去。

# 先确保 opapi_obj 目标存在
add_opapi_modules()

# 添加源文件
if(TARGET ${OPHOST_NAME}_opapi_obj)
    target_sources(${OPHOST_NAME}_opapi_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/aclnn_masked_scatter.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api/masked_scatter.cpp
    )
    target_include_directories(${OPHOST_NAME}_opapi_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/op_api
        ${PLATFORM_INC_DIRS}
    )
endif()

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
