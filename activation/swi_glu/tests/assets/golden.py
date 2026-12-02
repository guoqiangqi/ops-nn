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

__spec__ = {"swi_glu": "SwiGluKernelSpec", "aclnnSwiGlu": "SwiGluAclnnSpec"}

__golden__ = {
    "kernel": {"swi_glu": "swi_glu_golden"},
    "aclnn": {"aclnnSwiGlu": "aclnn_swi_glu_golden"},
}


def _split_shape(shape, dim, flat_half_shape):
    if shape[dim] % 2:
        return flat_half_shape
    output_shape = list(shape)
    output_shape[dim] //= 2
    return output_shape


def _swi_glu_reference(x, dim, output_shape):
    import torch
    import torch.nn.functional as F

    dtype = x.dtype
    if dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    left, right = x.flatten(start_dim=dim).chunk(2, dim=-1)
    if output_shape is None:
        output_shape = _split_shape(x.shape, dim, left.shape)
    return (F.silu(left) * right).reshape(output_shape).to(dtype)


def swi_glu_golden(x, *, dim=-1, **kwargs):
    """
    Golden function for swi_glu.
    All the parameters (names and order) follow @swi_glu_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    dtype = x.dtype
    if dtype.name == "bfloat16":
        x = x.astype(np.float32)
    result = _swi_glu_reference(torch.from_numpy(x), dim, None)
    return result.numpy().astype(dtype, copy=False)


def aclnn_swi_glu_golden(x, dim, out, **kwargs):
    """
    Aclnn golden for aclnnSwiGlu.
    All the parameters (name & order) follow
        function `aclnnSwiGluGetWorkspaceSize` in aclnn_swi_glu.h
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch,
        the Tensors in the parameters are all torch.Tensor.
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    if isinstance(x, np.ndarray):
        result = swi_glu_golden(x, dim=dim)
        return result.reshape(out.shape) if out is not None else result
    return _swi_glu_reference(x, dim, out.shape if out is not None else None)


class SwiGluTorchReference:
    """Third-party reference using an explicit sigmoid gate on the split halves."""

    def __call__(self, x, dim=-1, out=None, **kwargs):
        import torch

        dtype = x.dtype
        if dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        left, right = x.flatten(start_dim=dim).chunk(2, dim=-1)
        shape = out.shape if out is not None else _split_shape(x.shape, dim, left.shape)
        return [(left * torch.sigmoid(left) * right).reshape(shape).to(dtype)]


class SwiGluKernelSpec:
    @staticmethod
    def golden(x, *, dim=-1, **kwargs):
        return [swi_glu_golden(x, dim=dim, **kwargs)]

    third_party = {"torch": SwiGluTorchReference}


class SwiGluAclnnSpec:
    @staticmethod
    def golden(x, dim, out, **kwargs):
        return [aclnn_swi_glu_golden(x, dim, out, **kwargs)]

    third_party = {"torch": SwiGluTorchReference}
