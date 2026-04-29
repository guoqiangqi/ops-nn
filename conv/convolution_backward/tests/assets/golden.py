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

from typing import List, Optional, Union
import numpy as np
import torch

__golden__ = {
    "aclnn": {
        "aclnnConvolutionBackward": "aclnn_convolution_backward_golden",
        "aclnnConvTbcBackward": "aclnn_conv_tbc_backward_golden",
    },
    "torch_api": {
        "torch.ops.aten.convolution_backward": "aten_convolution_backward_golden",
    }
}


def get_conv_dim(input_shape, weight_shape):
    """
    Determine convolution dimension from tensor shapes.
    Returns: 1, 2, or 3
    """
    input_spatial_dims = len(input_shape) - 2
    weight_spatial_dims = len(weight_shape) - 2
    return max(input_spatial_dims, weight_spatial_dims)


def to_float32(t):
    """Convert torch tensor or numpy array to float32."""
    if t is None:
        return None
    if isinstance(t, torch.Tensor):
        dtype_str = str(t.dtype)
        if any(s in dtype_str for s in ['hifloat8', 'float8', 'float4', 'int4', 'bfloat16']):
            return t.float()
        return t.to(torch.float32)
    return t.astype(np.float32)


def ensure_list(param, num_dims):
    """Ensure parameter is a list with correct number of dimensions."""
    if isinstance(param, (list, tuple)):
        if len(param) == num_dims:
            return list(param)
        elif len(param) == 1:
            return [int(param[0])] * num_dims
        return list(param)
    return [int(param)] * num_dims


def _compute_conv_backward(gradOutput, input, weight, stride, padding,
                           dilation, groups, conv_dim, transposed=False, outputPadding=0,
                           outputMask=[True, True, False]):
    """
    Compute backward convolution gradients using PyTorch.
    """
    import torch.nn.functional as F
    
    stride = ensure_list(stride, conv_dim)
    padding = ensure_list(padding, conv_dim)
    dilation = ensure_list(dilation, conv_dim)
    outputPadding = ensure_list(outputPadding, conv_dim)
    
    if isinstance(gradOutput, np.ndarray):
        gradOutput = torch.from_numpy(gradOutput)
    if isinstance(input, np.ndarray):
        input = torch.from_numpy(input)
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight)
    
    gradOutput = gradOutput.float()
    input = input.float()
    weight = weight.float()
    
    gradInput = None
    gradWeight = None
    gradBias = None
    
    if outputMask[0]:
        if transposed:
            if conv_dim == 1:
                gradInput = F.conv_transpose1d(gradOutput, weight, None,
                                               stride=stride[0], padding=padding[0],
                                               dilation=dilation[0], output_padding=outputPadding[0],
                                               groups=groups)
            elif conv_dim == 2:
                gradInput = F.conv_transpose2d(gradOutput, weight, None,
                                               stride=stride, padding=padding,
                                               dilation=dilation, output_padding=outputPadding,
                                               groups=groups)
            elif conv_dim == 3:
                gradInput = F.conv_transpose3d(gradOutput, weight, None,
                                               stride=stride, padding=padding,
                                               dilation=dilation, output_padding=outputPadding,
                                               groups=groups)
        else:
            if conv_dim == 1:
                gradInput = F.conv1d(gradOutput, weight.transpose(0, 1), None,
                                     stride=stride[0], padding=padding[0],
                                     dilation=dilation[0], groups=groups)
            elif conv_dim == 2:
                weight_t = weight.transpose(0, 1).contiguous()
                gradInput = F.conv2d(gradOutput, weight_t, None,
                                     stride=stride, padding=padding,
                                     dilation=dilation, groups=groups)
            elif conv_dim == 3:
                weight_t = weight.transpose(0, 1).contiguous()
                gradInput = F.conv3d(gradOutput, weight_t, None,
                                     stride=stride, padding=padding,
                                     dilation=dilation, groups=groups)
    
    if outputMask[1]:
        if conv_dim == 1:
            gradWeight = torch.nn.grad.conv1d_weight(input, weight.shape, gradOutput,
                                                      stride=stride[0], padding=padding[0],
                                                      dilation=dilation[0], groups=groups)
        elif conv_dim == 2:
            gradWeight = torch.nn.grad.conv2d_weight(input, weight.shape, gradOutput,
                                                      stride=stride, padding=padding,
                                                      dilation=dilation, groups=groups)
        elif conv_dim == 3:
            gradWeight = torch.nn.grad.conv3d_weight(input, weight.shape, gradOutput,
                                                      stride=stride, padding=padding,
                                                      dilation=dilation, groups=groups)
    
    if outputMask[2] and gradOutput is not None:
        if conv_dim == 1:
            gradBias = torch.nn.grad.conv1d_bias(weight.shape[0], gradOutput)
        elif conv_dim == 2:
            gradBias = torch.nn.grad.conv2d_bias(weight.shape[0], gradOutput)
        elif conv_dim == 3:
            gradBias = torch.nn.grad.conv3d_bias(weight.shape[0], gradOutput)
    
    return gradInput, gradWeight, gradBias


def aclnn_convolution_backward_golden(
    gradOutput,
    input,
    weight,
    biasSizes: Optional[List[int]] = None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    transposed: bool = False,
    outputPadding: Union[int, List[int]] = 0,
    groups: int = 1,
    outputMask: List[bool] = [True, True, False],
    cubeMathType: int = 0,
    gradInput=None,
    gradWeight=None,
    gradBias=None,
    **kwargs
):
    """
    ACLNN API golden for aclnnConvolutionBackward.
    Parameter names and order follow aclnn_convolution_backward.h:
    aclnnConvolutionBackwardGetWorkspaceSize(gradOutput, input, weight, biasSizes,
                                              stride, padding, dilation, transposed,
                                              outputPadding, groups, outputMask, cubeMathType,
                                              gradInput, gradWeight, gradBias)
    
    Supports 1D, 2D, 3D convolution backward.
    """
    input_shape = input.shape if isinstance(input, torch.Tensor) else input.shape
    weight_shape = weight.shape if isinstance(weight, torch.Tensor) else weight.shape
    conv_dim = get_conv_dim(input_shape, weight_shape)
    
    grad_input, grad_weight, grad_bias = _compute_conv_backward(
        gradOutput, input, weight, stride, padding,
        dilation, groups, conv_dim, transposed, outputPadding, outputMask
    )
    
    return (grad_input, grad_weight, grad_bias)


def aclnn_conv_tbc_backward_golden(
    self,
    input,
    weight,
    bias=None,
    pad: int = 0,
    cubeMathType: int = 0,
    gradInput=None,
    gradWeight=None,
    gradBias=None,
    **kwargs
):
    """
    ACLNN API golden for aclnnConvTbcBackward.
    Parameter names and order follow aclnn_convolution_backward.h:
    aclnnConvTbcBackwardGetWorkspaceSize(self, input, weight, bias, pad, cubeMathType,
                                          gradInput, gradWeight, gradBias)
    
    TBC format: (T, B, C) where T is time/sequence, B is batch, C is channels.
    Equivalent to conv1d with input shape (B, C, T).
    """
    import torch.nn.functional as F
    
    if isinstance(self, np.ndarray):
        self = torch.from_numpy(self)
    if isinstance(input, np.ndarray):
        input = torch.from_numpy(input)
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(weight)
    if bias is not None and isinstance(bias, np.ndarray):
        bias = torch.from_numpy(bias)
    
    self = self.float()
    input = input.float()
    weight = weight.float()
    if bias is not None:
        bias = bias.float()
    
    gradInput = None
    gradWeight = None
    gradBias = None
    
    gradInput = F.conv_transpose1d(self, weight, None, stride=1, padding=pad)
    
    gradWeight = torch.nn.grad.conv1d_weight(input, weight.shape, self,
                                              stride=1, padding=pad)
    
    if bias is not None:
        gradBias = self.sum(dim=[0, 2])
    
    return (gradInput, gradWeight, gradBias)


def aten_convolution_backward_golden(
    grad_output,
    input,
    weight,
    bias_sizes: Optional[List[int]] = None,
    stride: Union[int, List[int]] = 1,
    padding: Union[int, List[int]] = 0,
    dilation: Union[int, List[int]] = 1,
    transposed: bool = False,
    output_padding: Union[int, List[int]] = 0,
    groups: int = 1,
    output_mask: List[bool] = [True, True, False],
    **kwargs
):
    """
    Golden for torch.ops.aten.convolution_backward.
    Supports 1D, 2D, 3D convolution backward.
    """
    input_shape = input.shape if isinstance(input, torch.Tensor) else input.shape
    weight_shape = weight.shape if isinstance(weight, torch.Tensor) else weight.shape
    conv_dim = get_conv_dim(input_shape, weight_shape)
    
    grad_input, grad_weight, grad_bias = _compute_conv_backward(
        grad_output, input, weight, stride, padding,
        dilation, groups, conv_dim, transposed, output_padding, output_mask
    )
    
    return (grad_input, grad_weight, grad_bias)