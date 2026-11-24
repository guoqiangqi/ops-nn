# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    # __CCE_AICORE_SUPPORT_SIMT__：CCE 在 dav_3510 目标上定义；UT CPU 仿真(__NPU_ARCH__=3510)
    # 不带该宏会令入口的 fast 分支被预处理剔除，须补齐以覆盖 tilingKey 300 派发路径
    AddOpTestCase(scatter_nd_update "ascend950pr_9599"
        "-DDTYPE_UPDATES=float -DDTYPE_INDICES=int64_t -D__CCE_AICORE_SUPPORT_SIMT__")
endif()
