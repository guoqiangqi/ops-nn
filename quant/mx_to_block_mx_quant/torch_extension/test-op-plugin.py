# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
import torch_npu
import cann_ops_nn

x_tmp = torch.randn((64, 64), dtype=torch.bfloat16).npu()
x, mxscale = torch_npu.npu_dynamic_mx_quant(
    x_tmp,
    axis=-1,
    round_mode="rint",
    dst_type=torch_npu.float4_e2m1fn_x2,
    block_size=32,
    scale_alg=0,
)
print("npu_dynamic_mx_quant:============")
print(x)

y, scale1, scale2 = cann_ops_nn.mx_to_block_mx_quant(
    x, mxscale, dst_type=torch_npu.float8_e5m2, x_type=torch_npu.float4_e1m2fn_x2
)
print("npu_mx_to_block_mx_quant:============")
print("x:============", x.shape, x.cpu())
print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))
print("y:============", y.shape, y.cpu())
print("scale1:============", scale1.shape, scale1.cpu().view(torch.uint8))
print("scale2:============", scale2.shape, scale2.cpu().view(torch.uint8))
