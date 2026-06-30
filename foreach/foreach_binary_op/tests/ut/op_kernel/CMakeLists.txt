#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#/

# 使用AddOpTestCase
# param1：算子名称，以kernel方式命名
# param2：soc版本（arch35/ascend950 SIMT kernel）
# param3：自定义编译选项，本算子kernel不依赖dtype宏，传空字符串
# param4+：该算子依赖的tiling源码（本算子kernel UT自行构造tiling，无外部依赖）
if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(foreach_binary_op "ascend950pr_9599" "" MULTI_KERNEL_TARGET)
endif()
