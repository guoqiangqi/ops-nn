# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend950pr_9599" IN_LIST ASCEND_COMPUTE_UNIT)
        # arch35 kernel (op_kernel/arch35/deep_norm.cpp); test lives in arch35/.
        # ascend950pr_9599 maps to target_dir arch35; -DDTYPE_X selects the templated dtype variant;
        # norm_common is staged so the kernel's ../../norm_common/reduce_common_regbase.h resolves.
        AddOpTestCase(deep_norm "ascend950pr_9599" "-DDTYPE_X=half" norm_common)
    else()
        # arch22 kernel (op_kernel/deep_norm.cpp); test lives in arch22/
        AddOpTestCase(deep_norm "ascend910B1" "" )
    endif()
endif()