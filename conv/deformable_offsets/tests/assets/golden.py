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

__golden__ = {
    "kernel": {
        "deformable_offsets": "deformable_offsets_golden"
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


def helper_gen(x_shape, offsets_shape, kernel_sizes, strides, pads, dilation):
    """Helper function to generate offset indices"""
    H_OUT, W_OUT = offsets_shape[1], offsets_shape[2]
    K_H, K_W = kernel_sizes
    STRIDED_H, STRIDED_W = strides[1], strides[2]
    dilation_h, dilation_w = dilation[1], dilation[2]
    group = offsets_shape[3] // 3 // kernel_sizes[0] // kernel_sizes[1]
    group = int(group)
    
    pad_top, pad_left = pads[0], pads[2]
    
    helper_tensor = np.zeros((H_OUT, W_OUT, 3 * group * K_H * K_W), np.float32)
    
    for k_h in range(K_H):
        for k_w in range(K_W):
            for g in range(group):
                hidx = 1 * group * K_H * K_W + g * K_H * K_W + k_h * K_W + k_w
                for h in range(H_OUT):
                    helper_tensor[h, :, hidx] = h * STRIDED_H - pad_top + k_h * dilation_h
                widx = 0 * group * K_H * K_W + g * K_H * K_W + k_h * K_W + k_w
                for w in range(W_OUT):
                    helper_tensor[:, w, widx] = w * STRIDED_W - pad_left + k_w * dilation_w
    
    return helper_tensor


def deformable_offsets_golden(x, offsets,  # inputs
                               *,  # keyword-only separator
                               strides, pads, ksize,  # required attributes (no defaults)
                               dilations=None, data_format="NHWC",  # optional attributes
                               deformable_groups=1, modulated=True,  # optional attributes
                               **kwargs):
    '''
    Kernel golden for deformable_offsets.
    All parameters follow @deformable_offsets_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    
    Args:
        x: Input feature map tensor (NHWC format)
        offsets: Offset tensor for deformable convolution
        strides: Stride values [n, h, w, c] - REQUIRED
        pads: Padding values [top, bottom, left, right] - REQUIRED
        ksize: Kernel size [kh, kw] - REQUIRED
        dilations: Dilation values [n, h, w, c], default [1, 1, 1, 1]
        data_format: Data format, default "NHWC"
        deformable_groups: Number of deformable groups, default 1
        modulated: Whether to use modulated deformable convolution, default True
        **kwargs: Extended context including short_soc_version, input_dtypes, output_dtypes, etc.
    '''
    soc_version = kwargs.get('short_soc_version', None)
    
    dtype = x.dtype
    
    if 'float16' in dtype.name:
        x = x.astype(np.float32)
        offsets = offsets.astype(np.float32)
    elif 'bfloat16' in dtype.name:
        x = x.astype(np.float32)
        offsets = offsets.astype(np.float32)
    
    if dilations is None:
        dilations = [1, 1, 1, 1]
    
    N, H_OUT, W_OUT, _ = offsets.shape
    H_IN, W_IN, C = x.shape[1], x.shape[2], x.shape[-1]
    
    K_H, K_W = ksize
    GROUP = offsets.shape[-1] // K_H // K_W // 3
    GROUP_C = C // GROUP
    
    helper = helper_gen(x.shape, offsets.shape, ksize, strides, pads, dilations)
    
    x = x.reshape((N, H_IN, W_IN, GROUP, GROUP_C))
    offsets = offsets.reshape((N, H_OUT, W_OUT, 3, GROUP, K_H, K_W))
    helper = helper.reshape((H_OUT, W_OUT, 3, GROUP, K_H, K_W))
    
    index_offsets = offsets + helper
    
    floor_index = np.floor(index_offsets)
    ceil_index = floor_index + 1
    
    int32_ceil_index = ceil_index.astype(np.int32)
    int32_floor_index = floor_index.astype(np.int32)
    
    l_t_tensor = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    l_b_tensor = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_t_tensor = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_b_tensor = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    
    for n in range(N):
        for h_out in range(H_OUT):
            for k_h in range(K_H):
                for w_out in range(W_OUT):
                    for k_w in range(K_W):
                        for g in range(GROUP):
                            l_t_t = int32_floor_index[n][h_out][w_out][1][g][k_h][k_w]
                            l_t_w = int32_floor_index[n][h_out][w_out][0][g][k_h][k_w]
                            
                            if 0 <= l_t_t < H_IN and 0 <= l_t_w < W_IN:
                                l_t_tensor[n][h_out][k_h][w_out][k_w][g] = x[n][l_t_t][l_t_w][g]
                            
                            l_b_t = int32_ceil_index[n][h_out][w_out][1][g][k_h][k_w]
                            l_b_w = int32_floor_index[n][h_out][w_out][0][g][k_h][k_w]
                            
                            if 0 <= l_b_t < H_IN and 0 <= l_b_w < W_IN:
                                l_b_tensor[n][h_out][k_h][w_out][k_w][g] = x[n][l_b_t][l_b_w][g]
                            
                            r_t_t = int32_floor_index[n][h_out][w_out][1][g][k_h][k_w]
                            r_t_w = int32_ceil_index[n][h_out][w_out][0][g][k_h][k_w]
                            
                            if 0 <= r_t_t < H_IN and 0 <= r_t_w < W_IN:
                                r_t_tensor[n][h_out][k_h][w_out][k_w][g] = x[n][r_t_t][r_t_w][g]
                            
                            r_b_t = int32_ceil_index[n][h_out][w_out][1][g][k_h][k_w]
                            r_b_w = int32_ceil_index[n][h_out][w_out][0][g][k_h][k_w]
                            
                            if 0 <= r_b_t < H_IN and 0 <= r_b_w < W_IN:
                                r_b_tensor[n][h_out][k_h][w_out][k_w][g] = x[n][r_b_t][r_b_w][g]
    
    ceil_sub_value = ceil_index - index_offsets
    ceil_sub_value = 1 - ceil_sub_value
    sub_floor_value = index_offsets - floor_index
    sub_floor_value = 1 - sub_floor_value
    
    l_t_weight = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    l_b_weight = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_t_weight = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    r_b_weight = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    scale_weight = np.zeros((N, H_OUT, K_H, W_OUT, K_W, GROUP, GROUP_C), np.float32)
    
    for k_h in range(K_H):
        for w_out in range(W_OUT):
            for k_w in range(K_W):
                for g in range(GROUP):
                    l_t_h = sub_floor_value[:, :, w_out, 1, g, k_h, k_w]
                    l_t_w = sub_floor_value[:, :, w_out, 0, g, k_h, k_w]
                    l_t_weight[:, :, k_h, w_out, k_w, g, :] = (l_t_h * l_t_w).reshape([N, H_OUT, 1])
                    
                    l_b_h = ceil_sub_value[:, :, w_out, 1, g, k_h, k_w]
                    l_b_w = sub_floor_value[:, :, w_out, 0, g, k_h, k_w]
                    l_b_weight[:, :, k_h, w_out, k_w, g, :] = (l_b_h * l_b_w).reshape([N, H_OUT, 1])
                    
                    r_t_h = sub_floor_value[:, :, w_out, 1, g, k_h, k_w]
                    r_t_w = ceil_sub_value[:, :, w_out, 0, g, k_h, k_w]
                    r_t_weight[:, :, k_h, w_out, k_w, g, :] = (r_t_h * r_t_w).reshape([N, H_OUT, 1])
                    
                    r_b_h = ceil_sub_value[:, :, w_out, 1, g, k_h, k_w]
                    r_b_w = ceil_sub_value[:, :, w_out, 0, g, k_h, k_w]
                    r_b_weight[:, :, k_h, w_out, k_w, g, :] = (r_b_h * r_b_w).reshape([N, H_OUT, 1])
                    
                    scale_weight[:, :, k_h, w_out, k_w, g, :] = offsets[:, :, w_out, 2, g, k_h, k_w].reshape([N, H_OUT, 1])
    
    out_tensor = l_t_tensor * l_t_weight + l_b_tensor * l_b_weight + r_t_tensor * r_t_weight + r_b_tensor * r_b_weight
    out_tensor = out_tensor * scale_weight
    
    # Reshape to (N, H_OUT * K_H, W_OUT * K_W, C)
    out_tensor = out_tensor.reshape((N, H_OUT * K_H, W_OUT * K_W, C))
    
    output_dtype = kwargs.get('output_dtypes', [None])[0]
    
    if output_dtype == 'float16':
        out_tensor = due_fp16_overflow(out_tensor).astype(np.float16)
    elif output_dtype == 'float32':
        out_tensor = out_tensor.astype(np.float32)
    elif output_dtype == 'bfloat16':
        out_tensor = due_fp16_overflow(out_tensor).astype(BFLOAT16)
    else:
        out_tensor = out_tensor.astype(np.float32)
    
    return out_tensor
