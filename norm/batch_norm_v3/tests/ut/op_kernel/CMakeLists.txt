# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License")
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(batch_norm_v3 "ascend910B1" "" norm_common)
    # 950 apt 空模板用例: arch35 下直接 include 生产 apt 入口
    AddOpTestCase(batch_norm_v3 "ascend950pr_9599" "-DDTYPE_X=float -DDTYPE_WEIGHT=float -DDTYPE_RUNNING_MEAN=float" MULTI_KERNEL_TARGET norm_common)
endif()
