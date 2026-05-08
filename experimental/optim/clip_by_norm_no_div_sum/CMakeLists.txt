# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------
# NOTE: Portions of this code were AI-generated and have been
# technically reviewed for functional accuracy and security

# Target chips (both 950 sim and 910b真机 are exercised in CI & cannsim).
# func.cmake's find_value_by_key requires SUPPORT_COMPUTE_UNIT and
# SUPPORT_TILING_DIR to have matching list lengths -- enumerate the tiling
# directory once per soc.
set(SUPPORT_COMPUTE_UNIT "ascend950" "ascend910b")
set(SUPPORT_TILING_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_host")

add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR} OPTYPE clip_by_norm_no_div_sum ACLNNTYPE aclnn COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR} DISABLE_IN_OPP TRUE)
