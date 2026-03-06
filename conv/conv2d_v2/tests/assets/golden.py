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
        "conv2d_v2": "conv2d_v2_golden"
    }
}


def conv2d_v2_golden(x, filter, bias=None, offset_w=None,  # inputs
                     strides=None, pads=None, dilations=None, groups=1,  # attributes
                     data_format="NCHW", offset_x=0, pad_mode="SPECIFIC",
                     enable_hf32=False,  # optional attributes
                     **kwargs):
    '''
    Kernel golden for conv2d_v2.
    All parameters follow @conv2d_v2_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    '''
    import torch
    import torch.nn.functional as F

    x_dtype = x.dtype
    filter_dtype = filter.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if x_dtype.name == np.float32 else torch.float32

    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    filter = filter.astype(calc_dtype)
    
    # Convert to torch tensors
    x_torch = torch.from_numpy(x)
    filter_torch = torch.from_numpy(filter)
    
    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
    else:
        bias_torch = None
    
    # Parse attributes
    if strides is None:
        strides = [1, 1]
    if dilations is None:
        dilations = [1, 1]
    if pads is None:
        pads = [0, 0, 0, 0]
    
    # Parse strides and dilations
    if len(strides) == 4:
        stride_h, stride_w = strides[0], strides[1]
    elif len(strides) == 2:
        stride_h, stride_w = strides[0], strides[1]
    else:
        stride_h, stride_w = strides, strides
    
    if len(dilations) == 4:
        dilation_h, dilation_w = dilations[0], dilations[1]
    elif len(dilations) == 2:
        dilation_h, dilation_w = dilations[0], dilations[1]
    else:
        dilation_h, dilation_w = dilations, dilations
    
    # Parse padding
    if len(pads) == 4:
        pad_top, pad_bottom, pad_left, pad_right = pads[0], pads[1], pads[2], pads[3]
    elif len(pads) == 2:
        pad_top, pad_bottom, pad_left, pad_right = pads[0], pads[0], pads[1], pads[1]
    else:
        pad_top, pad_bottom, pad_left, pad_right = (pads, pads, pads, pads)
    
    # Handle different pad modes
    if pad_mode == "SPECIFIC":
        padding = [pad_top, pad_bottom, pad_left, pad_right]
    elif pad_mode == "SAME":
        padding = "same"
    elif pad_mode == "VALID":
        padding = "valid"
    elif pad_mode == "SAME_UPPER":
        # Pytorch doesn't have SAME_UPPER, approximate with SAME
        padding = "same"
    elif pad_mode == "SAME_LOWER":
        # Pytorch doesn't have SAME_LOWER, approximate with SAME
        padding = "same"
    else:
        padding = [pad_top, pad_bottom, pad_left, pad_right]
    
    # Handle data format
    if data_format == "NCHW":
        # Input is NCHW, filter is NCHW (out_channels, in_channels/groups, kernel_h, kernel_w)
        # PyTorch expects filter as (out_channels, in_channels/groups, kernel_h, kernel_w)
        # So filter format is already correct for PyTorch
        pass
    elif data_format == "NHWC":
        # Input is NHWC, need to permute to NCHW
        x_torch = x_torch.permute(0, 3, 1, 2)
        # Filter is HWCN (kernel_h, kernel_w, in_channels/groups, out_channels)
        # Need to permute to (out_channels, in_channels/groups, kernel_h, kernel_w)
        filter_torch = filter_torch.permute(3, 2, 0, 1)
    else:
        raise ValueError("Unsupported data_format: {}".format(data_format))
    
    # Perform convolution using PyTorch
    y_torch = F.conv2d(
        input=x_torch,
        weight=filter_torch,
        bias=bias_torch,
        stride=(stride_h, stride_w),
        padding=padding,
        dilation=(dilation_h, dilation_w),
        groups=groups
    )
    
    # Convert back to original data format if needed
    if data_format == "NHWC":
        # Output is NCHW, need to permute back to NHWC
        y_torch = y_torch.permute(0, 2, 3, 1)
    
    # Convert output to numpy with appropriate dtype
    y_out = y_torch.numpy().astype('float32' if x_dtype.name == 'float32' else x_dtype)
    
    return y_out
