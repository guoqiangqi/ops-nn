# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if(UT_TEST_ALL OR OP_HOST_UT)
    if(NOT TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        add_optiling_ut_modules(${OP_TILING_MODULE_NAME})
    endif()
    target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/rnn_tuning_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test_op_hash_unittest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test_file_utils.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test_op_runtime_bank_unittest.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/test_aoe_runtime_kb.cpp
    )
endif()
