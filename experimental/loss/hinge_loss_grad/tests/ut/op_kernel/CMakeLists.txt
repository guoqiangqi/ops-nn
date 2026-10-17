# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    set(hinge_loss_grad_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/hinge_loss_grad_tiling.cpp
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/hinge_loss_grad_infershape.cpp
    )
    # UT_TEST_DTYPE_ID 选择测试用例的 dtype（0=float32, 1=float16, 2=bfloat16），
    # 须与 DTYPE_PREDICT 的 kernel 实例化类型一致；同算子多 dtype 通过切换此编译选项分轮执行
    AddOpTestCase(hinge_loss_grad "ascend910B1" "-DDTYPE_PREDICT=float -DUT_TEST_DTYPE_ID=0" "${hinge_loss_grad_tiling_files}")
endif()
