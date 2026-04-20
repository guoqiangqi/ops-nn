# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.index.masked_scatter.op_host.CMakeLists.txt")

# Tiling文件位于 op_host/ 根目录，不在 arch35/ 子目录
# 因此 COMPUTE_UNIT 和 TILING_DIR 均传空字符串，让 find_value_by_key 返回空，
# add_tiling_sources 则在根目录找 *_tiling*.cpp 文件
add_modules_sources(
    HOSTNAME ${OPHOST_NAME}
    MODE PRIVATE
    DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE masked_scatter
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ""
    TILING_DIR ""
)

# op_api subdirectory
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/op_api/CMakeLists.txt")
    add_subdirectory(op_api)
endif()
