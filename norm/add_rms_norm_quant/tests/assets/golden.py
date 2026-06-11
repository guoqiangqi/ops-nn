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

import numpy as np


__golden__ = {
    "kernel": {
        "add_rms_norm_quant": "add_rms_norm_quant_golden"
    }
}


def add_rms_norm_quant_golden(x1, x2, gamma, scales1,  # required inputs
                               scales2=None, zero_points1=None, zero_points2=None, beta=None,  # optional inputs
                               axis=-1, epsilon=1e-6, div_mode=True, dst_type=0,  # attributes
                               **kwargs):
    '''
    Golden function for add_rms_norm_quant.
    Converted from tbetoolkits format to TTK format.
    '''
    # Get output dtypes from kwargs
    output_dtypes = kwargs.get('output_dtypes', ('int8', 'int8', str(x1.dtype)))
    y1_dtype = output_dtypes[0]
    y2_dtype = output_dtypes[1]
    
    # Reshape gamma and scales to 1D
    gamma_flat = gamma.reshape(np.multiply.reduce(gamma.shape))
    scales1_flat = scales1.reshape(np.multiply.reduce(scales1.shape))
    if scales2 is not None:
        scales2_flat = scales2.reshape(np.multiply.reduce(scales2.shape))
    else:
        scales2_flat = None
    if zero_points1 is not None:
        zero_points1_flat = zero_points1.reshape(np.multiply.reduce(zero_points1.shape))
    else:
        zero_points1_flat = None
    if zero_points2 is not None:
        zero_points2_flat = zero_points2.reshape(np.multiply.reduce(zero_points2.shape))
    else:
        zero_points2_flat = None
    
    # Calculate reshape dimensions
    n = len(x1.shape) - len(gamma.shape)
    x_shape = x1.shape[0:n] + gamma_flat.shape
    
    # Reshape inputs
    x1_reshaped = x1.reshape(x_shape)
    x2_reshaped = x2.reshape(x_shape)
    
    len_shape_x = len(x1_reshaped.shape)
    len_shape_gamma = len(gamma_flat.shape)
    axis = len_shape_x - len_shape_gamma
    
    # Step 1: Add
    input_x_dtype = x1.dtype
    if input_x_dtype == np.float32:
        add_x = x1_reshaped + x2_reshaped
    else:
        add_x = (x1_reshaped.astype(np.float32) + x2_reshaped.astype(np.float32))
    
    # Convert scales to float32 if needed
    scales1_fp32 = scales1_flat.astype(np.float32) if scales1_flat.dtype != np.float32 else scales1_flat
    if scales2_flat is not None:
        scales2_fp32 = scales2_flat.astype(np.float32) if scales2_flat.dtype != np.float32 else scales2_flat
    else:
        scales2_fp32 = None
    
    if zero_points1_flat is not None:
        if zero_points1_flat.dtype == np.int32 or scales1_flat.dtype != np.float32:
            zero_points1_fp32 = zero_points1_flat.astype(np.float32)
        else:
            zero_points1_fp32 = zero_points1_flat
    else:
        zero_points1_fp32 = None
    
    if zero_points2_flat is not None:
        if zero_points2_flat.dtype == np.int32 or (scales2_flat is not None and scales2_flat.dtype != np.float32):
            zero_points2_fp32 = zero_points2_flat.astype(np.float32)
        else:
            zero_points2_fp32 = zero_points2_flat
    else:
        zero_points2_fp32 = None
    
    # Step 2: RMS Norm
    x_fp32 = add_x.astype(np.float32)
    variance = np.mean(np.power(x_fp32, 2), axis=axis, keepdims=True)
    std = np.sqrt(variance + epsilon)
    rstd = 1 / std
    result_mid = x_fp32.astype(np.float16).astype(np.float32) * rstd
    
    # Apply gamma
    if input_x_dtype == np.float32:
        y_array = result_mid * gamma_flat
    else:
        gamma_fp32 = gamma_flat.astype(np.float32)
        y_array = result_mid * gamma_fp32
    
    # Add beta if provided
    if beta is not None:
        beta_reshaped = beta.reshape(gamma_flat.shape)
        y_array = y_array + beta_reshaped.astype(np.float32)
    
    # Step 3: Quantization
    def quant_process(y_array, scales, zero_points, dtype):
        if div_mode:
            y_quant = y_array / scales
        else:
            y_quant = y_array * scales
        if zero_points is not None:
            y_quant = y_quant + zero_points
        
        if dtype in (np.int8, np.float32, np.float16, 'int8', 'float32', 'float16'):
            y_quant = np.round(y_quant, 0)
        
        if dtype == 'int8':
            y_quant = np.clip(y_quant, -128, 127)
            y_quant = y_quant.astype(np.int8, copy=False)
        elif dtype == 'hifloat8':
            # Simplified: treat as int8 for now
            y_quant = np.clip(y_quant, -128, 127)
            y_quant = y_quant.astype(np.int8, copy=False)
        elif dtype == 'float8_e5m2':
            y_quant = np.clip(y_quant, -128, 127)
            y_quant = y_quant.astype(np.int8, copy=False)
        elif dtype == 'float8_e4m3fn':
            y_quant = np.clip(y_quant, -128, 127)
            y_quant = y_quant.astype(np.int8, copy=False)
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
        
        return y_quant
    
    y1_np = quant_process(y_array, scales1_fp32, zero_points1_fp32, y1_dtype)
    
    if scales2_fp32 is None and zero_points2_fp32 is None:
        y2_np = None
    else:
        if scales2_fp32 is None:
            scales2_fp32 = np.ones(gamma_flat.shape, dtype=np.float32)
        y2_np = quant_process(y_array, scales2_fp32, zero_points2_fp32, y2_dtype)
    
    final_shape = x1_reshaped.shape
    
    # Reshape outputs
    y1_out = y1_np.reshape(final_shape)
    y2_out = y2_np.reshape(final_shape) if y2_np is not None else None
    x_out = add_x.astype(input_x_dtype).reshape(final_shape)
    
    return [y1_out, y2_out, x_out]
