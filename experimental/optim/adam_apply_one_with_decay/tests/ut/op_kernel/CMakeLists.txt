# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file that in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(adam_apply_one_with_decay_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/adam_apply_one_with_decay_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/adam_apply_one_with_decay_infershape.cpp
        )
    AddOpTestCase(adam_apply_one_with_decay "ascend910B1" "-DDTYPE_INPUT0=float" "${adam_apply_one_with_decay_tiling_files}")
endif()
