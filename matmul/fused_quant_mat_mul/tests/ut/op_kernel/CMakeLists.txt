# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

if ((UT_TEST_ALL OR OP_KERNEL_UT) AND NOT UT_DONE)
    AddOpTestCase(fused_quant_mat_mul "ascend910B1" "-DDTYPE_X1=int8_t -DDTYPE_X2=int8_t -DORIG_DTYPE_X1=DT_INT8 -DORIG_DTYPE_X2=DT_INT8 -DFORMAT_X1=2 -DFORMAT_X2=2 -DDTYPE_Y=bfloat16_t -DORIG_DTYPE_Y=DT_BF16 -DDTYPE_X2_SCALE=float -DORIG_DTYPE_X2_SCALE=DT_FLOAT -DDTYPE_BIAS=float -DORIG_DTYPE_BIAS=DT_FLOAT -DDTYPE_X1_SCALE=float -DORIG_DTYPE_X1_SCALE=DT_FLOAT -D__CCE_AICORE__=220" quant_batch_matmul_v3)
    AddOpTestCase(fused_quant_mat_mul "mc62cm12aa" "-DDTYPE_X1=int8_t -DORIG_DTYPE_X1=DT_INT8 -DFORMAT_X1=FORMAT_ND -DDTYPE_X2=int4b_t  -DORIG_DTYPE_X2=DT_INT4 -DFORMAT_X2=FORMAT_FRACTAL_NZ -DDTYPE_X2_SCALE=uint64_t -DORIG_DTYPE_X2_SCALE=DT_UINT64 -DFORMAT_X2_SCALE=FORMAT_ND -DDTYPE_X3=float -DORIG_DTYPE_X3=DT_FLOAT -DFORMAT_X3=FORMAT_ND -DDTYPE_Y=int8_t -DORIG_DTYPE_Y=DT_INT8  -DFORMAT_Y=FORMAT_ND -D__NPU_ARCH__=5102")
endif()
