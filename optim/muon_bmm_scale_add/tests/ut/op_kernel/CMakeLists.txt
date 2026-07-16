# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

if((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(muon_bmm_scale_add "ascend950pr_9599" "-DDTYPE_X1=bfloat16_t -DORIG_DTYPE_X1=DT_BF16 -DFORMAT_X1=FORMAT_ND \
        -DDTYPE_X2=bfloat16_t -DORIG_DTYPE_X2=DT_BF16 -DFORMAT_X2=FORMAT_ND \
        -DDTYPE_BIAS=bfloat16_t -DORIG_DTYPE_BIAS=DT_BF16 -DFORMAT_BIAS=FORMAT_ND \
        -DDTYPE_Y=bfloat16_t -DORIG_DTYPE_Y=DT_BF16 -DFORMAT_Y=FORMAT_ND \
        -D__CCE_AICORE__=310")
endif()
