#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to License for details. You may not use this file except in compliance with License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__golden__ = {
    "kernel": {
        "deformable_conv2d": "deformable_conv2d_golden"
    }
}


BFLOAT16 = np.dtype('bfloat16')


def is_atlas_a2_a3():
    """
    Check if current platform is Atlas A2 or A3.
    
    Returns:
        bool: True if platform is Atlas A2 or A3, False otherwise.
    """
    try:
        import torch
        import torch_npu
        device_name = torch.npu.get_device_name(0).lower()
        return 'ascend910b' in device_name or 'ascend910c' in device_name
    except Exception:
        return False


def due_fp16_overflow(data):
    """Overflow interception for float16"""
    data = np.maximum(data, -65504)
    data = np.minimum(data, 65504)
    return data


def deformable_conv2d_golden(x, weight, offset, bias=None,  # inputs
                              kernel_size=None, strides=None, padding=None, dilations=None, groups=1,  # attributes
                              deformable_groups=1, modulated=True, # optional attributes
                              **kwargs):
    '''
    Kernel golden for deformable_conv2d.
    All parameters follow @deformable_conv2d_def.cpp without outputs.
    All input Tensors are numpy.ndarray.
    kwargs may contain: short_soc_version, input_ori_shapes, output_ori_shapes,
        input_formats, output_formats, input_ori_formats, output_ori_formats,
        input_dtypes, output_dtypes.
    
    Constraints (Atlas A2/A3 only):
    - Supported dtypes: FLOAT32, FLOAT16, BFLOAT16
    - Supported formats: ND (no special format requirements)
    - groups: [1, 65535]
    - deformable_groups: [1, 65535]
    - modulated: true/false
    '''
    import torch
    import torchvision.ops as ops
    
    # Platform check
    if not is_atlas_a2_a3():
        raise RuntimeError("deformable_conv2d only supports Atlas A2/A3 platforms")
    
    # Validate dtypes
    supported_dtypes = ['float32', 'float16', 'bfloat16']
    for tensor, name in [(x, 'x'), (weight, 'weight'), (offset, 'offset')]:
        if tensor.dtype.name not in supported_dtypes:
            raise ValueError(
                f"Unsupported dtype for {name}: {tensor.dtype}. "
                f"Supported dtypes: {', '.join(supported_dtypes)}"
            )
    
    if bias is not None and bias.dtype.name not in supported_dtypes:
        raise ValueError(
            f"Unsupported dtype for bias: {bias.dtype}. "
            f"Supported dtypes: {', '.join(supported_dtypes)}"
        )
    
    # Validate groups range
    if not (1 <= groups <= 65535):
        raise ValueError(f"groups must be in range [1, 65535], got {groups}")
    
    # Validate deformable_groups range
    if not (1 <= deformable_groups <= 65535):
        raise ValueError(f"deformable_groups must be in range [1, 65535], got {deformable_groups}")
    
    x_dtype = x.dtype
    weight_dtype = weight.dtype
    
    # Determine calculation dtype for precision
    calc_dtype = np.float64 if x_dtype.name == 'float32' else np.float32
    calc_dtype_torch = torch.float64 if x_dtype.name == np.float32 else torch.float32
    
    # Convert to calculation dtype
    x = x.astype(calc_dtype)
    weight = weight.astype(calc_dtype)
    offset = offset.astype(calc_dtype)
    
    # Parse attributes
    if kernel_size is None:
        kernel_size = [3, 3]
    if strides is None:
        strides = [1, 1]
    if padding is None:
        padding = [0, 0, 0, 0]
    if dilations is None:
        dilations = [1, 1]
    
    # Parse kernel_size
    if isinstance(kernel_size, (list, tuple)) and len(kernel_size) == 2:
        kernel_h, kernel_w = kernel_size[0], kernel_size[1]
    else:
        kernel_h = kernel_w = int(kernel_size)
    
    # Parse strides
    if isinstance(strides, (list, tuple)):
        if len(strides) == 4:
            stride_h, stride_w = strides[2], strides[3]
        elif len(strides) == 2:
            stride_h, stride_w = strides[0], strides[1]
        else:
            stride_h = stride_w = int(strides[0])
    else:
        stride_h = stride_w = int(strides)
    
    # Parse dilations
    if isinstance(dilations, (list, tuple)):
        if len(dilations) == 4:
            dilation_h, dilation_w = dilations[2], dilations[3]
        elif len(dilations) == 2:
            dilation_h, dilation_w = dilations[0], dilations[1]
        else:
            dilation_h = dilation_w = int(dilations[0])
    else:
        dilation_h = dilation_w = int(dilations)
    
    # Parse padding
    if isinstance(padding, (list, tuple)):
        if len(padding) == 4:
            pad_top, pad_bottom, pad_left, pad_right = int(padding[0]), int(padding[1]), int(padding[2]), int(padding[3])
        elif len(padding) == 2:
            pad_top, pad_bottom, pad_left, pad_right = int(padding[0]), int(padding[0]), int(padding[1]), int(padding[1])
        else:
            pad_val = int(padding[0])
            pad_top = pad_bottom = pad_left = pad_right = pad_val
    else:
        pad_val = int(padding)
        pad_top = pad_bottom = pad_left = pad_right = pad_val
    
    # Convert to torch tensors
    x_torch = torch.from_numpy(x)
    weight_torch = torch.from_numpy(weight)
    offset_torch = torch.from_numpy(offset)
    
    # Handle bias
    if bias is not None:
        bias = bias.astype(calc_dtype)
        bias_torch = torch.from_numpy(bias)
    else:
        bias_torch = None
    
    # Split offset into offsetHW and mask based on modulated flag
    # offset shape: [N, H_out, W_out, 2 * deformable_groups * K_H * K_W] (modulated=False)
    # offset shape: [N, H_out, W_out, 3 * deformable_groups * K_H * K_W] (modulated=True)
    offset_channels = offset_torch.shape[-1]
    
    if modulated:
        # Modulated deformable convolution: offset contains 3 * deformable_groups * K_H * K_W
        # Last channel is mask
        offsetHW = offset_torch[:, :, :, 0:2*deformable_groups*kernel_h*kernel_w]
        mask = offset_torch[:, :, :, 2*deformable_groups*kernel_h*kernel_w:3*deformable_groups*kernel_h*kernel_w]
    else:
        # Non-modulated deformable convolution: offset contains 2 * deformable_groups * K_H * K_W
        offsetHW = offset_torch
        mask = None
    
    # Perform deformable convolution using torchvision
    # torchvision expects padding as (pad_left, pad_right)
    out = ops.deform_conv2d(
        x_torch,
        offsetHW,
        weight_torch,
        bias_torch,
        stride=(stride_h, stride_w),
        padding=(pad_left, pad_right),
        dilation=(dilation_h, dilation_w),
        mask=mask
    )
    
    # For deformable_conv2d, deform_out is the same as out in torchvision
    deform_out = out
    
    # Convert output to numpy with appropriate dtype
    output_dtype = kwargs.get('output_dtype', x_dtype)
    
    if output_dtype.name == 'float16':
        out = due_fp16_overflow(out.numpy()).astype(np.float16)
        deform_out = due_fp16_overflow(deform_out.numpy()).astype(np.float16)
    elif output_dtype.name == 'float32':
        out = out.numpy().astype(np.float32)
        deform_out = deform_out.numpy().astype(np.float32)
    elif output_dtype.name == 'bfloat16':
        out = due_fp16_overflow(out.numpy()).astype(BFLOAT16)
        deform_out = due_fp16_overflow(deform_out.numpy()).astype(BFLOAT16)
    else:
        raise ValueError(
                f"Unsupported output dtype: {output_dtype}. "
                "Supported dtypes: float16, float32, bfloat16"
                )
    
    return out, deform_out
