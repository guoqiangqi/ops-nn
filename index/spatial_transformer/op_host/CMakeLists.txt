# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in root of software repository for full text of the License.
# ----------------------------------------------------------------------------

message(STATUS "=== Debug: start ops.index.spatial_transformer_op_host!!!!!!!!.op_host.CMakeLists.txt ")

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE spatial_transformer ACLNNTYPE aclnn_exclude)

message(STATUS "=== end: start ops.index.spatial_transformer_op_host!!!!!!!!.op_host.CMakeLists.txt ")