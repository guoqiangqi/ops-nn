# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

 if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
 AddOpTestCase(inplace_scatter_add "ascend910B1" "-DDTYPE_VAR=float -DDTYPE_INDICES=int")
 # ascend950(arch35) kernel UT: UT_SRC_DIR 独立源目录，避免根目录 arch22 tiling def 被注入 950 用例编译单元
 AddOpTestCase(inplace_scatter_add "ascend950pr_9599" "-DDTYPE_VAR=float -DDTYPE_INDICES=int" UT_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/ascend950 MULTI_KERNEL_TARGET)
endif()
