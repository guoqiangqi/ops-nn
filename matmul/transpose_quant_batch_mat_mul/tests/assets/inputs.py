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
        "e2e": {
            "torch_npu.npu_transpose_quant_batchmatmul": "torch_npu_npu_transpose_quant_batchmatmul_inputs"
        }
}

import torch
import torch_npu
import numpy

def torch_npu_npu_transpose_quant_batchmatmul_inputs(x1, x2, dtype, bias = None, x1_scale =None,
                                                    x2_scale = None, group_sizes = None, perm_x1 = None,
                                                    perm_x2 = None, perm_y = None, batch_split_factor = None, **kwargs):
    group_size_m, group_size_n, group_size_k = unpack_groupsize(group_sizes)
    x1_dtype = x1.dtype
    x1_scale_dtype = x1_scale.dtype
    pertoken_flag = x1_scale is not None and x1_dtype in ("int8", "float8_e4m3fn", "float8_e5m2", "hifloat8") and x1_scale_dtype in ("float32", "fp32")
    dtype = get_torch_dtype(dtype)
    return x1, x2, dtype, bias, x1_scale, x2_scale, [group_size_m, group_size_n, group_size_k], perm_x1, perm_x2, perm_y, batch_split_factor

def get_torch_dtype(type):
    type_dict = {
        0: torch.float32, 1:torch.float16, 2:torch.int8, 3:torch.int32, 27:torch.bfloat16, 34: torch_npu.hifloat8,
        36:torch.float8_e4m3fn, "hifloat8":torch_npu.hifloat8, "float4_e2m1":torch_npu.float4_e2m1fn_x2,
        "float4_e1m2":torch_npu.float4_e1m2fn_x2
    }
    if isinstance(type, str):
        return type_dict.get(type.lower())
    else:
        return type_dict.get(type)

def unpack_groupsize(group_size):
    if group_size == -1:
        return 0,0,0
    group_size_M = (group_size >> 32) & 0xFFFF
    group_size_N = (group_size >> 16) & 0xFFFF
    group_size_K = group_size & 0xFFFF

    return group_size_M, group_size_N, group_size_K