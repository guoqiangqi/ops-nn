# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

# The op host aggregate owns the gtest executable, so attach the bank manager cases to its object library.
if(UT_TEST_ALL OR OP_HOST_UT)
    if(NOT TARGET ${OP_TILING_MODULE_NAME}_cases_obj)
        add_optiling_ut_modules(${OP_TILING_MODULE_NAME})
    endif()
    target_sources(${OP_TILING_MODULE_NAME}_cases_obj PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/test_op_runtime_bank.cpp)
endif()
