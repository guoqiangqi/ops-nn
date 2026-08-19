# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

add_all_modules_sources(
    # CANN libopapi.so already provides the aclnnApplyCamePart3 ABI. Reuse it
    # for Ascend 950 dispatch instead of generating a duplicate ACLNN symbol.
    ACLNNTYPE aclnn_exclude
    COMPUTE_UNIT ascend950
    TILING_DIR arch35
    DISABLE_IN_OPP TRUE
)

# DISABLE_IN_OPP skips the arch35 tiling object in a scoped host-UT build. Keep
# the registration in the test executable in both installed-OPP and UT modes.
if(OP_HOST_UT AND TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
    if(TARGET ${OPHOST_NAME}_tiling_obj)
        target_sources(${OP_TILING_MODULE_NAME}_static_lib PRIVATE $<TARGET_OBJECTS:${OPHOST_NAME}_tiling_obj>)
    else()
        target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/op_host/arch35/apply_came_part3_tiling.cpp)
    endif()
endif()
