# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if(UT_TEST_ALL OR OP_HOST_UT)
    add_modules_ut_sources(HOSTNAME ${OP_TILING_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})
    # The ophost UT is configured without ASCEND_COMPUTE_UNIT, so the arch35 tiling
    # implementation (which carries IMPL_OP_OPTILING(GroupNorm)) is not pulled into
    # ophost_nn_tiling_obj. Compile it into the tiling cases object explicitly so the
    # tiling registry is populated and the tiling test can exercise Tiling4GroupNorm.
    if(TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/../../../../op_host/arch35/group_norm_tiling_arch35.cpp)
    endif()
endif()
