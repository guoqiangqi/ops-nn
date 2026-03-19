#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import torch
import torch.nn.functional as F

__golden__ = {
    "kernel": {
        "deformable_conv2d": "deformable_conv2d_golden"
    }
}

try:
    from ml_dtypes import bfloat16
    BFLOAT16 = np.dtype(bfloat16)
except ImportError:
    BFLOAT16 = np.float32
    print("Warning: ml_dtypes not installed, bfloat16 will use float32 instead")


def due_fp16_overflow(data):
    """Overflow interception for float16"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def deformable_conv2d_golden(x, weight, offset, bias=None,
                              kernel_size=None, stride=None, padding=None, dilation=None,
                              groups=1, deformable_groups=1, modulated=True,
                              **kwargs):
    '''
    Kernel golden for deformable_conv2d.
    All parameters follow @deformable_conv2d_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    
    Formula:
        outH = (inH + padding[0] + padding[1] - ((K_H - 1) * dilation[2] + 1)) // stride[2] + 1
        outW = (inW + padding[2] + padding[3] - ((K_W - 1) * dilation[3] + 1)) // stride[3] + 1
        
        deform_out shape: [N, inC, outH*K_H, outW*K_W]
        out shape: [N, outC, outH, outW]
    
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    x_dtype = x.dtype
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    
    x_calc = x.astype(calc_dtype)
    weight_calc = weight.astype(calc_dtype)
    offset_calc = offset.astype(calc_dtype)
    
    if bias is not None:
        bias_calc = bias.astype(calc_dtype)
    else:
        bias_calc = None
    
    if kernel_size is None:
        kernel_size = [3, 3]
    if stride is None:
        stride = [1, 1, 1, 1]
    if padding is None:
        padding = [0, 0, 0, 0]
    if dilation is None:
        dilation = [1, 1, 1, 1]
    
    kernel_h, kernel_w = kernel_size[0], kernel_size[1]
    stride_h, stride_w = stride[2], stride[3]
    pad_t, pad_b, pad_l, pad_r = padding[0], padding[1], padding[2], padding[3]
    dilation_h, dilation_w = dilation[2], dilation[3]
    
    n, in_c, in_h, in_w = x_calc.shape
    out_c = weight_calc.shape[0]
    
    out_h = (in_h + pad_t + pad_b - ((kernel_h - 1) * dilation_h + 1)) // stride_h + 1
    out_w = (in_w + pad_l + pad_r - ((kernel_w - 1) * dilation_w + 1)) // stride_w + 1
    
    x_torch = torch.from_numpy(x_calc).float()
    weight_torch = torch.from_numpy(weight_calc).float()
    offset_torch = torch.from_numpy(offset_calc).float()
    bias_torch = torch.from_numpy(bias_calc).float() if bias_calc is not None else None
    
    offset_for_grid = offset_torch[:, 0:2*deformable_groups*kernel_h*kernel_w, :, :]
    
    deform_feat = deformable_sample_pytorch(
        x_torch, offset_for_grid,
        kernel_h, kernel_w, stride_h, stride_w,
        pad_t, pad_l, dilation_h, dilation_w,
        deformable_groups, out_h, out_w
    )
    
    out = apply_conv_on_deform_feat(
        deform_feat, weight_torch,
        n, in_c, out_c, kernel_h, kernel_w, out_h, out_w,
        groups, deformable_groups
    )
    
    if bias_torch is not None:
        out = out + bias_torch.view(1, -1, 1, 1)
    
    out_np = due_fp16_overflow(out.numpy()) if x_dtype.name == 'float16' else out.numpy()
    deform_out_np = due_fp16_overflow(deform_feat.numpy()) if x_dtype.name == 'float16' else deform_feat.numpy()
    
    if x_dtype.name == 'float16':
        out_np = out_np.astype(np.float16)
        deform_out_np = deform_out_np.astype(np.float16)
    elif x_dtype.name == 'bfloat16':
        out_np = out_np.astype(BFLOAT16)
        deform_out_np = deform_out_np.astype(BFLOAT16)
    elif x_dtype.name == 'float32':
        out_np = out_np.astype(np.float32)
        deform_out_np = deform_out_np.astype(np.float32)
    
    return out_np, deform_out_np


def deformable_sample_pytorch(x, offset,
                               kernel_h, kernel_w, stride_h, stride_w,
                               pad_t, pad_l, dilation_h, dilation_w,
                               deformable_groups, out_h, out_w):
    """Deformable sampling using grid_sample for reference implementation."""
    n, c, h, w = x.shape
    c_per_group = c // deformable_groups
    
    x_padded = F.pad(x, (pad_l, pad_l, pad_t, pad_t), mode='constant', value=0)
    hp, wp = x_padded.shape[2], x_padded.shape[3]
    
    offset = offset.reshape(n, deformable_groups, 2, kernel_h, kernel_w, out_h, out_w)
    offset = offset.permute(0, 1, 3, 4, 5, 6, 2)
    
    offset_x = offset[:, :, :, :, :, :, 0]
    offset_y = offset[:, :, :, :, :, :, 1]
    
    grid_y = offset_y.float()
    grid_x = offset_x.float()
    
    max_y = hp - 1
    max_x = wp - 1
    
    grid_y = torch.clamp(grid_y, 0, max_y)
    grid_x = torch.clamp(grid_x, 0, max_x)
    
    y_0 = torch.floor(grid_y).long()
    x_0 = torch.floor(grid_x).long()
    y_1 = torch.clamp(y_0 + 1, 0, max_y)
    x_1 = torch.clamp(x_0 + 1, 0, max_x)
    
    y_0_f = grid_y.float()
    x_0_f = grid_x.float()
    
    w00 = (x_1.float() - grid_x) * (y_1.float() - grid_y)
    w01 = (x_1.float() - grid_x) * (grid_y - y_0_f)
    w10 = (grid_x - x_0_f) * (y_1.float() - grid_y)
    w11 = (grid_x - x_0_f) * (grid_y - y_0_f)
    
    deform_feat = torch.zeros(n, c, out_h * kernel_h, out_w * kernel_w, dtype=x.dtype, device=x.device)
    
    for gi in range(deformable_groups):
        c_start = gi * c_per_group
        
        for ki in range(kernel_h):
            for kj in range(kernel_w):
                y0_gi = y_0[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                x0_gi = x_0[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                y1_gi = y_1[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                x1_gi = x_1[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                
                w00_gi = w00[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                w01_gi = w01[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                w10_gi = w10[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                w11_gi = w11[:, gi, ki, kj, :, :].reshape(n, out_h, out_w)
                
                for ci in range(c_per_group):
                    c_idx = c_start + ci
                    
                    for bn in range(n):
                        v00 = x_padded[bn, c_idx, y0_gi[bn], x0_gi[bn]]
                        v01 = x_padded[bn, c_idx, y0_gi[bn], x1_gi[bn]]
                        v10 = x_padded[bn, c_idx, y1_gi[bn], x0_gi[bn]]
                        v11 = x_padded[bn, c_idx, y1_gi[bn], x1_gi[bn]]
                        
                        val = w00_gi[bn] * v00 + w01_gi[bn] * v01 + w10_gi[bn] * v10 + w11_gi[bn] * v11
                        
                        ky = ki * out_h
                        kx = kj * out_w
                        deform_feat[bn, c_idx, ky:ky+out_h, kx:kx+out_w] = val
    
    return deform_feat


def apply_conv_on_deform_feat(deform_feat, weight,
                               n, in_c, out_c, kernel_h, kernel_w, out_h, out_w,
                               groups, deformable_groups):
    """Apply convolution on deformable features.
    
    deform_feat shape: [N, inC, outH*kh, outW*kw]
    weight shape: [outC, inC/groups, kh, kw]
    output shape: [N, outC, outH, outW]
    """
    deform_feat = deform_feat.reshape(n, in_c, out_h, kernel_h, out_w, kernel_w)
    deform_feat = deform_feat.permute(0, 2, 4, 1, 3, 5)
    deform_feat = deform_feat.reshape(n * out_h * out_w, kernel_h, kernel_w, in_c)
    deform_feat = deform_feat.permute(0, 3, 1, 2)
    
    if deformable_groups > 1:
        in_c_per_deform_group = in_c // deformable_groups
        out_c_per_deform_group = out_c // deformable_groups
        
        deform_feat_reshaped = deform_feat.reshape(n * out_h * out_w, deformable_groups, 
                                                   in_c_per_deform_group, kernel_h, kernel_w)
        
        weight_reshaped = weight.reshape(deformable_groups, out_c_per_deform_group, 
                                         in_c_per_deform_group, kernel_h, kernel_w)
        
        out = torch.zeros(n * out_h * out_w, out_c, 1, 1, dtype=deform_feat.dtype, device=deform_feat.device)
        
        for dg in range(deformable_groups):
            deform_g = deform_feat_reshaped[:, dg, :, :, :]
            weight_g = weight_reshaped[dg]
            out_g = F.conv2d(deform_g, weight_g, bias=None, stride=1, padding=0, groups=1)
            out[:, dg * out_c_per_deform_group:(dg + 1) * out_c_per_deform_group, :, :] = out_g
        
        out = out.reshape(n, out_h, out_w, out_c)
    else:
        out = F.conv2d(deform_feat, weight, bias=None, stride=1, padding=0, groups=groups)
        out = out.reshape(n, out_h, out_w, out_c)
    
    out = out.permute(0, 3, 1, 2)
    
    return out
