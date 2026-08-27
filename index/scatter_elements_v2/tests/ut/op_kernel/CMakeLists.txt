# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ============================================================================


if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # sort_lib 依赖必须写在首次调用上：AddOpTestCase 内的 kernel_src_copy 以
    # ascendc_kernel_ut_src_copy_${opName} 为 target 名做 NOT TARGET 判重，同一算子的
    # 第二次调用会整体跳过拷贝，依赖列表不再生效，导致 build/tbe/ascendc/sort_lib 缺失。
    AddOpTestCase(scatter_elements_v2 "ascend910B1" "-DDTYPE_VAR=float -DDTYPE_INDICES=int32_t" sort_lib)
    AddOpTestCase(scatter_elements_v2 "ascend950pr_9599" "-DDTYPE_VAR=float -DDTYPE_INDICES=int32_t" sort_lib)
endif()
