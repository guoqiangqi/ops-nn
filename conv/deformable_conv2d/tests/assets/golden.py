#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""
TTK plugin golden for aclnnDeformableConv2d.
Exact implementation from ops-nn-dev executor_aclnnDeformableConv2d.py.
Returns BOTH outputs: (out, deformOut)
"""

import numpy as np
import torch
from torchvision.ops import deform_conv2d

try:
    from ml_dtypes import bfloat16
    BFLOAT16 = np.dtype(bfloat16)
except ImportError:
    BFLOAT16 = np.float32

__golden__ = {
    "aclnn": {
        "aclnnDeformableConv2d": "deformable_conv2d_golden",
    }
}


def bilinear_interpolate(input_tensor, h, w, c, batch_offset, in_h, in_w):
    """
    Bilinear interpolation at (h, w) for channel c.
    Matches NPU kernel DeformableOffsetBilinear.
    """
    h_floor = int(np.floor(h))
    w_floor = int(np.floor(w))
    
    h_delta = h - h_floor
    w_delta = w - w_floor
    
    def get_value(hi, wi):
        if hi >= 0 and wi >= 0 and hi < in_h and wi < in_w:
            return input_tensor[batch_offset + hi * in_w + wi]
        return 0.0
    
    top_left = get_value(h_floor, w_floor)
    top_right = get_value(h_floor, w_floor + 1)
    bottom_left = get_value(h_floor + 1, w_floor)
    bottom_right = get_value(h_floor + 1, w_floor + 1)
    
    top = top_left * (1 - w_delta) + top_right * w_delta
    bottom = bottom_left * (1 - w_delta) + bottom_right * w_delta
    
    return top * (1 - h_delta) + bottom * h_delta


def compute_deform_out(x, offset, kernel_size, stride, padding, dilation, deformable_groups, modulated):
    """
    Compute deformOut - the bilinear-interpolated input at offset positions.
    Output shape: (N, inC, outH * kH, outW * kW) in NCHW.
    
    Matches NPU kernel ComputeDeformableOffset in deformable_offsets.h.
    """
    N, inC, inH, inW = x.shape
    kH, kW = kernel_size[0], kernel_size[1] if len(kernel_size) >= 2 else kernel_size
    stride_h, stride_w = stride[2], stride[3]
    pad_h, pad_w = padding[0], padding[2]
    dilation_h, dilation_w = dilation[2], dilation[3]
    
    outH = (inH + pad_h + pad_h - (kH - 1) * dilation_h - 1) // stride_h + 1
    outW = (inW + pad_w + pad_w - (kW - 1) * dilation_w - 1) // stride_w + 1
    
    out_shape = (N, inC, outH * kH, outW * kW)
    deformOut = np.zeros(out_shape, dtype=x.dtype)
    
    k_per_group = inC // deformable_groups
    offset_channels_per_group = offset.shape[1] // deformable_groups
    k_elems = kH * kW
    
    for n in range(N):
        for out_h_pos in range(outH):
            for out_w_pos in range(outW):
                base_h = out_h_pos * stride_h - pad_h
                base_w = out_w_pos * stride_w - pad_w
                
                for dg in range(deformable_groups):
                    offset_group_start = dg * offset_channels_per_group
                    
                    for c in range(k_per_group):
                        channel_idx = dg * k_per_group + c
                        
                        for ki in range(kH):
                            for kj in range(kW):
                                kernel_idx = ki * kW + kj
                                
                                offset_addr = offset_group_start + kernel_idx
                                height_offset_val = offset[n, offset_addr + k_elems, out_h_pos, out_w_pos]
                                width_offset_val = offset[n, offset_addr, out_h_pos, out_w_pos]
                                mask_val = offset[n, offset_addr + 2 * k_elems, out_h_pos, out_w_pos] if modulated else 1.0
                                
                                point_h = base_h + ki * dilation_h + height_offset_val
                                point_w = base_w + kj * dilation_w + width_offset_val
                                
                                batch_offset = n * inH * inW * inC + channel_idx
                                input_1d = x[n, channel_idx].flatten()
                                
                                bilinear_val = bilinear_interpolate(input_1d, point_h, point_w, channel_idx, 0, inH, inW)
                                
                                output_h = out_h_pos * kH + ki
                                output_w = out_w_pos * kW + kj
                                deformOut[n, channel_idx, output_h, output_w] = bilinear_val * mask_val
    
    return deformOut


def deformable_conv2d_golden(x, weight, offset, bias,
                              kernelSize=None, stride=None, padding=None, dilation=None,
                              groups=1, deformableGroups=1, modulated=True,
                              out_placeholder=None, deformOut_placeholder=None,
                              **kwargs):
    """
    Golden for aclnnDeformableConv2d - returns BOTH outputs.
    
    Args:
        x: (N, C, H, W) Tensor or ndarray - NCHW
        weight: (outC, inC/groups, kH, kW) Tensor or ndarray
        offset: (N, 3*deformable_groups*kH*kW, outH, outW) Tensor or ndarray
        bias: (outC,) Tensor or ndarray optional
    
    Returns:
        tuple: (out, deformOut) where
            out: (N, outC, outH, outW) Tensor
            deformOut: (N, inC, outH*kH, outW*kW) Tensor
    """
    # Handle both Tensor and ndarray inputs
    if isinstance(x, torch.Tensor):
        x_torch = x
        weight_torch = weight
        offset_torch = offset
        bias_torch = bias if bias is not None else None
    else:
        x_torch = torch.from_numpy(x)
        weight_torch = torch.from_numpy(weight)
        offset_torch = torch.from_numpy(offset)
        bias_torch = torch.from_numpy(bias) if bias is not None else None
    
    dtype = x_torch.dtype
    
    if dtype in [torch.float16, torch.bfloat16]:
        x_torch = x_torch.to(torch.float32)
        weight_torch = weight_torch.to(torch.float32)
        offset_torch = offset_torch.to(torch.float32)
        bias_torch = bias_torch.to(torch.float32) if bias_torch is not None else None
    
    # Convert parameters to lists
    if stride is None:
        stride = [1, 1, 1, 1]
    elif isinstance(stride, int):
        stride = [stride, stride, stride, stride]
    elif isinstance(stride, torch.Tensor):
        stride = stride.tolist() if stride.numel() > 1 else [stride.item()] * 4
    
    if padding is None:
        padding = [0, 0, 0, 0]
    elif isinstance(padding, int):
        padding = [padding, padding, padding, padding]
    elif isinstance(padding, torch.Tensor):
        padding = padding.tolist() if padding.numel() > 1 else [padding.item()] * 4
    
    if dilation is None:
        dilation = [1, 1, 1, 1]
    elif isinstance(dilation, int):
        dilation = [dilation, dilation, dilation, dilation]
    elif isinstance(dilation, torch.Tensor):
        dilation = dilation.tolist() if dilation.numel() > 1 else [dilation.item()] * 4
    
    if kernelSize is None:
        kernelSize = [weight_torch.shape[2], weight_torch.shape[3]]
    elif isinstance(kernelSize, int):
        kernelSize = [kernelSize, kernelSize]
    elif isinstance(kernelSize, torch.Tensor):
        kernelSize = kernelSize.tolist() if kernelSize.numel() > 1 else [kernelSize.item(), kernelSize.item()]
    
    # Convert groups/deformableGroups to int if they are Tensor
    if isinstance(groups, torch.Tensor):
        groups = int(groups[0].item()) if groups.numel() > 1 else int(groups.item())
    if isinstance(deformableGroups, torch.Tensor):
        deformableGroups = int(deformableGroups[0].item()) if deformableGroups.numel() > 1 else int(deformableGroups.item())
    
    # executor: stride=[stride[2], stride[3]], padding=[padding[0], padding[2]], dilation=[dilation[2], dilation[3]]
    stride_h, stride_w = stride[2], stride[3]
    pad_h, pad_w = padding[0], padding[2]
    dilation_h, dilation_w = dilation[2], dilation[3]
    
    # executor: split offset into 3 parts
    offset_tensors = torch.split(offset_torch, offset_torch.shape[1] // 3, dim=1)
    
    # executor: offsetHW = torch.cat([offset_tensors[1], offset_tensors[0]], dim=1)
    offset_hw = torch.cat([offset_tensors[1], offset_tensors[0]], dim=1)
    
    # executor: mask = offset_tensors[2]
    mask = offset_tensors[2]
    
    # Compute deformOut first (bilinear interpolation for entire input)
    deformOut_np = compute_deform_out(
        x_torch.numpy() if dtype not in [torch.float16, torch.bfloat16] else x_torch.to(torch.float32).numpy(),
        offset_torch.numpy() if dtype not in [torch.float16, torch.bfloat16] else offset_torch.to(torch.float32).numpy(),
        kernelSize, stride, padding, dilation,
        deformableGroups, modulated
    )
    deformOut_torch = torch.from_numpy(deformOut_np).to(x_torch.dtype if dtype not in [torch.float16, torch.bfloat16] else torch.float32)
    
    # Then perform grouped conv2d on deformOut
    # deformOut shape: (N, inC, outH*kH, outW*kW)
    # Use stride=kernelSize, padding=0, dilation=1 for the conv2d on deformOut
    out = torch.nn.functional.conv2d(
        deformOut_torch, weight_torch, bias_torch,
        stride=kernelSize,  # stride = kernel size
        padding=0,
        dilation=1,
        groups=groups
    )
    
    # Convert to original dtype
    if dtype in [torch.float16, torch.bfloat16]:
        out = out.to(dtype)
        deformOut_torch = deformOut_torch.to(dtype)
    
    # Convert deformOut to numpy for the return (will be converted back by caller if needed)
    deformOut = deformOut_torch
    
    return out, deformOut