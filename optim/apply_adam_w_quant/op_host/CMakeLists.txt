# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
set(SUPPORT_COMPUTE_UNIT "ascend910b" "ascend910_93" "ascend950")
# 910b/910_93 走 arch22 通用 tiling，950 走 arch35 regbase tiling。
set(SUPPORT_TILING_DIR "arch22" "arch22" "arch35")
add_modules_sources(HOSTNAME ${OPHOST_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR}
    OPTYPE apply_adam_w_quant ACLNNTYPE aclnn
    COMPUTE_UNIT ${SUPPORT_COMPUTE_UNIT} TILING_DIR ${SUPPORT_TILING_DIR})

if("${ASCEND_COMPUTE_UNIT}" STREQUAL "ascend950" AND TARGET ${OPHOST_NAME}_tiling_obj)
    get_target_property(APPLY_ADAM_W_QUANT_TILING_SRCS ${OPHOST_NAME}_tiling_obj SOURCES)
    list(REMOVE_ITEM APPLY_ADAM_W_QUANT_TILING_SRCS
         "${CMAKE_CURRENT_SOURCE_DIR}/apply_adam_w_quant_tiling.cpp")
    set_property(TARGET ${OPHOST_NAME}_tiling_obj PROPERTY SOURCES ${APPLY_ADAM_W_QUANT_TILING_SRCS})
endif()
