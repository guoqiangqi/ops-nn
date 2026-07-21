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
import torchair
import cann_ops_nn

npu_backend = "npu"


class NetModel(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        x,
        mxscale,
        dst_type=torch_npu.float8_e4m3fn,
        x_type=torch_npu.float4_e2m1fn_x2,
    ):
        return cann_ops_nn.mx_to_block_mx_quant(
            x, mxscale, dst_type=dst_type, x_type=x_type
        )


def mx_to_block_mx_quant_test(x_dtype, dst_type, x_type):
    x = torch.randn((64, 32), dtype=torch.float32).to(dtype=x_dtype)
    x = x.npu()
    mxscale = (
        torch.randn((64, 1, 2), dtype=torch.float32)
        .to(dtype=torch.float8_e8m0fnu)
        .npu()
    )
    model = NetModel()
    config = torchair.CompilerConfig()
    npu_backend = torchair.get_npu_backend(compiler_config=config)
    model = torch.compile(model, backend=npu_backend, dynamic=True, fullgraph=True)
    y, scale1, scale2 = model(x, mxscale, dst_type=dst_type, x_type=x_type)
    print("x:============", x.shape, x.cpu())
    print("mxscale:============", mxscale.shape, mxscale.cpu().view(torch.uint8))
    print("y:============", y.shape, y.cpu())
    print("scale1:============", scale1.shape, scale1.cpu().view(torch.uint8))
    print("scale2:============", scale2.shape, scale2.cpu().view(torch.uint8))


if __name__ == "__main__":
    mx_to_block_mx_quant_test(
        torch.uint8, torch_npu.float8_e4m3fn, torch_npu.float4_e2m1fn_x2
    )
