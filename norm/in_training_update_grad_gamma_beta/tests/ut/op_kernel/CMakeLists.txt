# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# arch35-only CPU kernel UT (deep_norm arch35 先例)：MULTI_KERNEL_TARGET 模式下用例文件直接
# include 内核入口 cpp（__CCE_KT_TEST__ 分支），每个用例文件独立 object lib。
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(in_training_update_grad_gamma_beta "ascend950pr_9599" "" MULTI_KERNEL_TARGET)
    if(TARGET opkernel_test_in_training_update_grad_gamma_beta)
        target_compile_definitions(opkernel_test_in_training_update_grad_gamma_beta PRIVATE
            UT_KERNEL_SRC_DIR="${ASCEND_KERNEL_SRC_DST}/in_training_update_grad_gamma_beta")
    endif()
endif()
