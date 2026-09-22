# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    if("ascend950" IN_LIST ASCEND_COMPUTE_UNIT OR "ascend950pr_9599" IN_LIST ASCEND_COMPUTE_UNIT)
        # ascend950 (arch35 / RegBase) kernel UT. Single soc+op case, default
        # DTYPE_X=float (multiple dtypes would collide on CMake target names,
        # so keep one line).
        AddOpTestCase(silu_mul "ascend950pr_9599" "-DDTYPE_X=float")
    else()
        AddOpTestCase(silu_mul "ascend910B1" "")
    endif()
endif()
