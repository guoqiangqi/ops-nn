#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "deformable_offsets": "deformable_offsets_golden"
    }
}


BFLOAT16 = np.dtype('bfloat16')


def is_ascend950(soc_version=None):
    """Check if the platform is Ascend 950PR/950DT"""
    if soc_version is None:
        return False
    return soc_version in ['Ascend950A', 'Ascend950B', 'Ascend950PR', 'Ascend950DT']


def is_atlas_a2_a3(soc_version=None):
    """Check if the platform is Atlas A2/A3"""
    if soc_version is None:
        return False
    return soc_version in ['Atlas200I2A1', 'Atlas200I2D1', 'Atlas200I2A2', 'Atlas200I2D2',
                          'Atlas300I1', 'Atlas300I2', 'Atlas300I3', 'Atlas300V1', 'Atlas300V2',
                          'Atlas300V3', 'Atlas300V5', 'Atlas300V6', 'Atlas300V7', 'Atlas300V8',
                          'Atlas300V9', 'Atlas300V10', 'Atlas300V11', 'Atlas300V12', 'Atlas300V13',
                          'Atlas300V14', 'Atlas300V15', 'Atlas300V16', 'Atlas300V17', 'Atlas300V18',
                          'Atlas300V19', 'Atlas300V20', 'Atlas300V21', 'Atlas300V22', 'Atlas300V23',
                          'Atlas300V24', 'Atlas300V25', 'Atlas300V26', 'Atlas300V27', 'Atlas300V28',
                          'Atlas300V29', 'Atlas300V30', 'Atlas300V31', 'Atlas300V32', 'Atlas300V33',
                          'Atlas300V34', 'Atlas300V35', 'Atlas300V36', 'Atlas300V37', 'Atlas300V38',
                          'Atlas300V39', 'Atlas300V40', 'Atlas300V41', 'Atlas300V42', 'AtlasA2',
                          'AtlasA3', 'AtlasA2Train', 'AtlasA2Inference', 'AtlasA3Train', 'AtlasA3Inference']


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
                              strides=None, pads=None, ksize=None, dilations=None,  # attributes
                              data_format="NHWC", deformable_groups=1, modulated=True,  # optional attributes
                              **kwargs):
    '''
    Kernel golden for deformable_offsets.
    All parameters follow @deformable_offsets_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    soc_version = kwargs.get('short_soc_version', None)
    
    dtype = x.dtype
    
    if 'float16' in dtype.name:
        x = x.astype(np.float32)
        offsets = offsets.astype(np.float32)
    elif 'bfloat16' in dtype.name:
        x = x.astype(np.float32)
        offsets = offsets.astype(np.float32)
    
    N, H_OUT, W_OUT, _ = offsets.shape
    H_IN, W_IN, C = x.shape[1], x.shape[2], x.shape[-1]
    
    if ksize is None:
        raise ValueError("ksize is required")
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
    
    output = offsets.reshape((N, H_OUT, W_OUT, 3, GROUP, K_H, K_W))
    
    output_dtype = kwargs.get('output_dtypes', [None])[0]
    
    if output_dtype == 'float16':
        output = due_fp16_overflow(output).astype(np.float16)
    elif output_dtype == 'float32':
        output = output.astype(np.float32)
    elif output_dtype == 'bfloat16':
        output = due_fp16_overflow(output).astype(BFLOAT16)
    else:
        raise ValueError(
                f"Unsupported output dtype: {output_dtype}. "
                "Supported dtypes: float16, float32, bfloat16"
                )
    
    return output
