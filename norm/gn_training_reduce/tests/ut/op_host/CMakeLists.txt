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
    add_modules_ut_sources(HOSTNAME ${OP_INFERSHAPE_MODULE_NAME} MODE PRIVATE DIR ${CMAKE_CURRENT_SOURCE_DIR})

    # Tiling UT on arch35 lives in tests/ut/op_host/arch35/ and uses the *_tiling_arch35.cpp suffix,
    # which add_modules_ut_sources' "test_*_tiling.cpp" glob does not match. Wire it in explicitly so
    # it runs inside the shared ${PKG_NAME}_op_host_ut executable.
    if(NOT TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        add_optiling_ut_modules(${OP_TILING_MODULE_NAME})
    endif()
    target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/arch35/test_gn_training_reduce_tiling_arch35.cpp)
endif()
