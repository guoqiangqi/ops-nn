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
__golden__ = {
        "kernel": {
            "fused_quant_mat_mul": "fused_quant_mat_mul_golden"
        }
}

import torch
import os
import numpy as np

def fused_quant_mat_mul_golden(x1, x2, bias, x1_scale, x2_scale, y_scale, x1_offset, x2_offset, y_offset,
                               x2_table, x3, dtype:int = -1, compute_type: int = -1, transpose_x1: bool = False,
                               transpose_x2: bool = False, group_size:int = -1, fused_op_type:str = "", **kwargs):

    output_dtypes = kwargs['output_dtypes']
    input_formats = kwargs['input_formats']
    testcase_name = kwargs['testcase_name']
    input_dtypes = kwargs['input_dtypes']
    bias_dtype = input_dtypes[2]
    out_dtype = output_dtypes[0]
    trans_a = transpose_x1
    trans_b = transpose_x2
    group = group_size

    x1 = torch.from_numpy(x1.astype(np.int32)).to(torch.int32)
    x2 = torch.from_numpy(x2.astype(np.int32)).to(torch.int32)

    weight_format = input_formats[1]
    if weight_format == 'FRACTAL_NZ':
        # n1, k1, k0, n0-> k, n
        array_trans = gen_axes_for_transpose(len(x2.shape) - 4, [1, 2, 0, 3])
        *_, n1, k1, k0, n0 = x2.shape
        batch_x2 = x2.shape[:-4]
        array_reshape = list(batch_x2) + [k1 * k0, n1 * n0]
        x2 = x2.permute(*array_trans).reshape(*array_reshape)

    if trans_a:
        array_trans = gen_axes_for_transpose(len(x1.shape) - 2, [1, 0])
        x1 = x1.permute(*array_trans)
    if trans_b:
        array_trans = gen_axes_for_transpose(len(x2.shape) - 2, [1, 0])
        x2 = x2.permute(*array_trans)

    if  x2_scale is not None:
        # 当前仅支持pertensor/perchannel
         x2_scale = np.load(testcase_name + "_ x2_scale.npy")
         x2_scale = torch.from_numpy( x2_scale)
    if  x2_scale is not None and x2_offset is not None:
        x2_offset = np.load(testcase_name + "_x2_offset.npy")
        x2_offset = torch.from_numpy(x2_offset)
        if  x2_scale.shape[-1] < x2_offset.shape[-1]:
            x2_offset = x2_offset[0]

    if fused_op_type == "swiglu":
        act_func = torch.nn.SiLU()
        out = [torch.matmul(x1, x2[0]), torch.matmul(x1, x2[1])]
        out = [out[0].to(torch.float32) *  x2_scale[0], out[1].to(torch.float32) *  x2_scale[1]]
        out = act_func(out[0]) * out[1]
    else:
        out = torch.matmul(x1, x2)
        if bias is not None and bias_dtype == "int32":
            bias = torch.from_numpy(bias).to(torch.int32)
            out = torch.add(out, bias)
        if fused_op_type == "relu":
            act_func = torch.nn.ReLU()
            out = act_func(out)
        out = (out *  x2_scale).to(torch.float32)

    if out_dtype == 'int8':
        if x3 is not None:
            out = out * torch.from_numpy(x3.astype(np.float32)).to(torch.float32)
        out = f32_2_s9(out)
        if x2_offset is not None:
            out = out + f32_2_s9(x2_offset)
        out = np.clip(out, -128, 127).numpy().astype(out_dtype)
    else:
        out = out.numpy().astype(out_dtype)

    if os.path.exists(testcase_name + "_ x2_scale.npy"):
        os.remove(testcase_name + "_ x2_scale.npy")
    if os.path.exists(testcase_name + "_offset.npy"):
        os.remove(testcase_name + "_offset.npy")
    if os.path.exists(testcase_name + "_x2.npy"):
        os.remove(testcase_name + "_x2.npy")
    return out

def gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]

def f32_2_s9(array):
    array_round = np.round(array)
    array_round_clip = np.clip(array_round, -256, 255)
    return array_round_clip