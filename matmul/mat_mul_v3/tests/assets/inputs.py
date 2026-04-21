#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
__input__ = {
        "kernel": {
            "mat_mul_v3": "mat_mul_v3_inputs"
        },
        "e2e": {
            "torch.matmul": "torch_mat_mul_inputs"
        }
}

import numpy as np
import torch

def mat_mul_v3_inputs(x1, x2, bias=None, offset_w=None, *, transpose_x1: bool = False,
                      transpose_x2: bool = False, offset_x: int = 0, **kwargs):
    return x1, x2, bias, offset_w

def torch_mat_mul_inputs(x1, x2, **kwargs):
    start = params.get("start")
    end = params.get("end")
    AscendOps = params.get("ascendops")
    # mm 支持slice非连续操作
    if start is not None and end is not None:
        x1 = x1[:,start:end,:]
    import torch_npu
    if AscendOps ==  1:
        # 支持直接调用kernel
        import ascend_ops
        output_data = ascend_ops.ops.matmul(torch_tensor_list[0], torch_tensor_list[1], transpose_x1, transpose_x2)
        return output_data
    torch_npu.npu.matmul.allow_hf32 = False
    if params.get("cubemathtype") == 3:
        torch_npu.npu.matmul.allow_hf32 = True
    if bias is not None and len(x1.shape)  == 2 and len(x1.shape)==len(x2.shape ):
        output_data = torch.addmm(bias, x1, x2)
    else:
        output_data = torch.matmul(x1, x2)
    return output_data

