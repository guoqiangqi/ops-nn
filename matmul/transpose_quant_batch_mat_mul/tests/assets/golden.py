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
            "torch_npu.npu_transpose_quant_batchmatmul": "torch_npu_npu_transpose_quant_batchmatmul_golden"
        }
}

import numpy as np
import torch

def torch_npu_npu_transpose_quant_batchmatmul_golden(x1, x2, dtype, bias = None, x1_scale =None,
                                                    x2_scale = None, group_sizes = None, perm_x1 = None,
                                                    perm_x2 = None, perm_y = None, batch_split_factor = None, **kwargs):
    x1_dtype = x1.dtype
    x2_dtype = x2.dtype
    x1_scale_dtype = x1_scale.dtype
    pertoken_flag = x1_scale is not None and x1_dtype in ("int8", "float8_e4m3fn", "float8_e5m2", "hifloat8") and x1_scale_dtype in ("float32", "fp32")

    x1 = transpose_(x1, perm_x1)
    x2 = transpose_(x2, perm_x2)

    x1 = x_dtype_cope(x1, x1_dtype)
    x2 = x_dtype_cope(x2, x2_dtype)

    if pertoken_flag:
        out = pertoken_calculation(x1, x2, x1_scale, x2_scale, bias, is_bias_epilogue=False, output_dtype= dtype)
    out = transpose_(out, perm_y)
    out = out_dtype_cope(out, dtype)

def pertoken_calculation(x1, x2, x1_scale, x2_scale, bias, is_bias_epilogue=False, output_dtype=2):
    x1 = torch.from_numpy(x1)
    x2 = torch.from_numpy(x2)
    out = torch.matmul(x1, x2)
    bias = torch.from_numpy(bias)
    if bias is not None and (bias.dtype == "int32" or (bias.dtype == "float32" and not is_bias_epilogue)):
        out = torch.add(out, bias)
    out = (out * x2_scale.float().numpy().astype(np.float32)).numpy()

    pertoken_scale_slice = torch.unsqueeze(x1_scale, dim = 1).to(torch.float32)
    out = out * pertoken_scale_slice.numpy()
    if bias is not None and is_bias_epilogue:
        out = torch.tensor(out, dtype=torch.float)
        bias = torch.tensor(bias, dtype=torch.float)
        out=torch.add(out, bias)
    return out.numpy()

def x_dtype_cope(x, x_dtype):
    if x_dtype in ("float8_e4m3fn", "float8_e5m2", "float4_e2m1", "float4_e1m2", "hifloat8"):
        x = torch.tensor(x, dtype = torch.float32)
    else:
        x = torch.tensor(x, dtype = torch.int32)
    return x.numpy()

def transpose_(x, array_trans_x):
    if isinstance(x, torch.Tensor):
        x = torch.permute(x, array_trans_x)
    elif isinstance(x, np.ndarray):
        x = np.transpose(x, array_trans_x)
    else:
        return "This is not a tensor or an array can be transposed"
    return x

def out_dtype_cope(out, output_dtype):
    from ml_dtypes import bfloat16, float8_e4m3fn
    if output_dtype == 0:
        out = out.astype(np.float32)
    elif output_dtype == 1:
        out = out.astype(np.float16)
    elif output_dtype == 2:
        out = np.clip(out, -128, 127)
        out = out.astype(np.int8)
    elif output_dtype == 27:
        out = out.astype(bfloat16)
    elif output_dtype == 34:
        out = trans_np_float_tensor_to_hifuint8(out)
    elif output_dtype == 36:
        out = out.astype(float8_e4m3fn)
    elif output_dtype == 3:
        out = out.astype(np.int32)
    else:
        print("invalid output dtype")

def trans_np_float_tensor_to_hifuint8(in_tensor, round_mode="round", over_mode=True):
    shape_tensor = in_tensor.shape
    multi_shape = np.prod(shape_tensor)
    if multi_shape == 1.0:
        multi_shape = int(multi_shape)
    out_tensor = np.zeros(multi_shape)
    in_tensor = in_tensor.reshape(multi_shape)
    if in_tensor.dtype == np.float32:
        for i in range(multi_shape):
            out_tensor[i] = cvt_float32_to_hifuint8(in_tensor[i], round_mode, over_mode)
    else:
        for i in range(multi_shape):
            out_tensor[i] = cvt_float16_to_hifuint8(in_tensor[i], round_mode, over_mode)
    out_tensor = out_tensor.astyoe(np.uint8)
    out_tensor = out_tensor.reshape(shape_tensor)
    return out_tensor

def cvt_float32_to_hifuint8(x, round_mode="round", over_mode=True):
    pass

def cvt_float16_to_hifuint8():
    pass