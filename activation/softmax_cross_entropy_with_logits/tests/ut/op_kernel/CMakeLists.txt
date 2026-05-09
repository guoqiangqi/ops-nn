# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if (UT_TEST_ALL OR OP_KERNEL_UT)
    # 算子tiling文件路径
    set(softmax_cross_entropy_with_logits_tiling_files
        ${CMAKE_CURRENT_SOURCE_DIR}/../../../op_host/arch35/softmax_cross_entropy_with_logits_tiling.cpp
        )
    
    # AddOpTestCase
    # param1：算子名称
    # param2：soc版本，Ascend950PR_9599
    # param3：自定义编译选项，测试数据类型
    # param4：依赖的tiling源码文件
    AddOpTestCase(softmax_cross_entropy_with_logits "ascend950" "-DDTYPE_FEATURES=float16" "${softmax_cross_entropy_with_logits_tiling_files}")
endif()