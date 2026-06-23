#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
    "kernel": {"upsample_linear1d": "upsample_linear1d_golden"},
    "aclnn": {"aclnnUpsampleLinear1d": "aclnn_upsample_linear1d_golden"}
}


def upsample_linear1d_golden(x, *, output_size=None, align_corners=False, scale=0.0, **kwargs):
    '''
    Golden function for upsample_linear1d.
    All the parameters (names and order) follow SE doc prototype definition without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: numpy.ndarray, shape [N, C, L], dtype float16/float32/bfloat16
        output_size: list of int, target output length (size=1, e.g. [20])
        align_corners: bool, alignment mode (True=corner-aligned, False=half-pixel offset)
        scale: float, scale factor (<=0 means use output_size, >0 means use scale)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor, shape [N, C, effective_output_size], dtype same as input
    '''
    import torch

    orig_dtype = x.dtype
    # bf16/fp16 compat: convert to float32 for computation
    if orig_dtype.name in ('bfloat16', 'float16'):
        x = x.astype(np.float32)

    x_torch = torch.from_numpy(x)
    if x_torch.dim() != 3:
        raise ValueError(f"Input must be 3D, got {x_torch.dim()}D")

    # Determine effective_output_size（与SE文档1.2节第4点一致）
    # alignCorners=False且scale>0时：effective_output_size=floor(L*scale)，覆盖outputSize
    # alignCorners=False且scale<=0时：effective_output_size=outputSize[0]
    # alignCorners=True时：effective_output_size=outputSize[0]，scale不参与决定输出长度
    if (not align_corners) and scale is not None and scale > 0:
        L = x_torch.shape[2]
        actual_output_size = int(np.floor(L * scale))
    elif output_size is not None and len(output_size) > 0:
        actual_output_size = output_size[0]
    else:
        raise ValueError("Either output_size or scale > 0 must be provided")

    # Use PyTorch interpolate as golden reference
    result = torch.nn.functional.interpolate(
        x_torch, size=actual_output_size, mode="linear", align_corners=align_corners
    )

    result_np = result.numpy()
    # Convert back to original dtype
    if orig_dtype.name in ('bfloat16', 'float16'):
        result_np = result_np.astype(orig_dtype, copy=False)

    return result_np


def _aclnn_upsample_linear1d_impl(self_tensor, outputSize, alignCorners, scales):
    """Internal implementation shared by aclnn golden functions."""
    import torch

    orig_dtype = None
    if isinstance(self_tensor, np.ndarray):
        orig_dtype = self_tensor.dtype
        if orig_dtype.name in ('bfloat16', 'float16'):
            self_tensor = self_tensor.astype(np.float32)
        self_tensor = torch.from_numpy(self_tensor)
    elif isinstance(self_tensor, torch.Tensor):
        orig_dtype = self_tensor.dtype

    # Determine output size
    if isinstance(outputSize, (list, tuple)):
        actual_size = outputSize[0]
    elif isinstance(outputSize, np.ndarray):
        actual_size = int(outputSize[0])
    else:
        actual_size = int(outputSize)

    # If scales > 0, compute output_size from scale
    scales_val = float(scales) if scales is not None else 0.0
    if scales_val > 0:
        L = self_tensor.shape[2]
        actual_size = int(np.floor(L * scales_val))

    result = torch.nn.functional.interpolate(
        self_tensor, size=actual_size, mode="linear",
        align_corners=bool(alignCorners)
    )

    if orig_dtype is not None and isinstance(result, torch.Tensor):
        result_np = result.numpy()
        if isinstance(orig_dtype, np.dtype) and orig_dtype.name in ('bfloat16', 'float16'):
            result_np = result_np.astype(orig_dtype, copy=False)
        return result_np

    return result.numpy()


def aclnn_upsample_linear1d_golden(self, outputSize, alignCorners, scales, out, **kwargs):
    '''
    Aclnn golden for aclnnUpsampleLinear1d.
    All the parameters (name & order) follow aclnnUpsampleLinear1dGetWorkspaceSize
    without workspaceSize & executor.
    When all dtypes are natively supported by torch, the Tensors in the parameters
    are all torch.Tensor. Otherwise, the Tensors in the parameters are all numpy.ndarray.

    Args:
        self: input tensor (3D [N,C,L])
        outputSize: target output length (aclIntArray, size=1)
        alignCorners: bool, alignment mode
        scales: double, scale factor
        out: output tensor (3D [N,C,outputSize[0]])
        **kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    '''
    return _aclnn_upsample_linear1d_impl(self, outputSize, alignCorners, scales)