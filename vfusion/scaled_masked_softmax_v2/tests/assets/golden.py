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
import torch

__golden__ = {
    "aclnn": {
        "aclnnScaledMaskedSoftmax": "aclnn_scaled_masked_softmax_golden",
    },
    "kernel": {"scaled_masked_softmax_v2": "scaled_masked_softmax_v2_golden"},
}

_SUPPORTED_X_DTYPES = ("float32", "float16", "bfloat16")
_INPUT_DIM_NUM = 4
_D_LIMIT = 4096
_D_LIMIT_REGBASE = 8192


def _dtype_name(dtype):
    return str(dtype).replace("torch.", "")


def _is_bfloat16(dtype):
    return "bfloat16" in _dtype_name(dtype)


def _is_float16(dtype):
    return _dtype_name(dtype) == "float16"


def _normalize_scale(scale):
    if scale is None:
        return 1.0
    if hasattr(scale, "item"):
        return float(scale.item())
    return float(scale)


def _normalize_fixed_triu_mask(fixed_triu_mask):
    if fixed_triu_mask is None:
        return False
    if hasattr(fixed_triu_mask, "item"):
        return bool(fixed_triu_mask.item())
    return bool(fixed_triu_mask)


def _check_inputs(x, mask, fixed_triu_mask):
    """
    Validate shapes / dtypes / attrs shared by kernel and aclnn golden.
    Raises ValueError once the input violates the operator constraint.
    """
    fixed_triu_mask = _normalize_fixed_triu_mask(fixed_triu_mask)
    if fixed_triu_mask:
        raise ValueError(
            "The attr fixed_triu_mask only supports False, "
            "otherwise aclnnScaledMaskedSoftmax returns ACLNN_ERR_PARAM_INVALID."
        )

    x_dtype_name = _dtype_name(x.dtype)
    if x_dtype_name not in _SUPPORTED_X_DTYPES:
        raise ValueError(
            f"x dtype should be one of {_SUPPORTED_X_DTYPES}, but got {x_dtype_name}."
        )

    if len(x.shape) != _INPUT_DIM_NUM:
        raise ValueError(
            f"x should be {_INPUT_DIM_NUM}-D, but got {len(x.shape)}-D with shape {tuple(x.shape)}."
        )

    # Normal chip accepts (0, 4096], regbase chip (A5/950 and so on) accepts (0, 8192].
    # The golden does not distinguish chips, so both limits are accepted here and the chip
    # specific check is left to the ATK/TTK task configuration.
    d_dim = int(x.shape[-1])
    if d_dim <= 0 or d_dim > _D_LIMIT_REGBASE:
        raise ValueError(
            f"Expected x last dim in range of (0, {_D_LIMIT}] for normal chip or "
            f"(0, {_D_LIMIT_REGBASE}] for regbase chip, but got {d_dim}."
        )

    if mask is None:
        return

    if _dtype_name(mask.dtype) != "bool":
        raise ValueError(
            f"mask dtype should be bool, but got {_dtype_name(mask.dtype)}."
        )
    if len(mask.shape) != _INPUT_DIM_NUM:
        raise ValueError(
            f"mask should be {_INPUT_DIM_NUM}-D, but got {len(mask.shape)}-D with shape {tuple(mask.shape)}."
        )
    if int(mask.shape[2]) != int(x.shape[2]) or int(mask.shape[3]) != int(x.shape[3]):
        raise ValueError(
            f"x{tuple(x.shape)} and mask{tuple(mask.shape)} should be same in dim3 and dim4."
        )
    for dim in (0, 1):
        if int(mask.shape[dim]) != int(x.shape[dim]) and int(mask.shape[dim]) != 1:
            raise ValueError(
                f"When x{tuple(x.shape)} and mask{tuple(mask.shape)} are different in dim{dim + 1}, "
                "the broadcast relation needs to be satisfied (mask dim should be equal to x dim or 1)."
            )


def _compute(x, mask, scale):
    """
    y = softmax(masked(x * scale), dim=-1).
    The mask position is filled with the min value of the compute dtype (not -inf).
      - float16 x: compute in float16, fill = float16 min.
      - float32 / bfloat16 x: compute in float32, fill = float32 min, cast back afterwards.
    All the inputs are torch.Tensor, the output dtype equals x dtype.
    """
    x_dtype = x.dtype
    if _is_float16(x_dtype):
        scaled_x = x * scale
        fill = torch.finfo(torch.float16).min
    else:
        scaled_x = x.to(torch.float32) * scale
        fill = torch.finfo(torch.float32).min

    if mask is not None:
        scaled_x = scaled_x.masked_fill(mask, fill)

    y = torch.softmax(scaled_x, dim=-1)
    if y.dtype != x_dtype:
        y = y.to(x_dtype)
    return y


def scaled_masked_softmax_v2_golden(
    x, mask=None, *, scale=1.0, fixed_triu_mask=False, **kwargs
):
    """
    Golden function for scaled_masked_softmax_v2.
    All the parameters (names and order) follow @scaled_masked_softmax_v2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: 4-D input tensor, support float32 / float16 / bfloat16.
        mask: optional 4-D bool tensor, only broadcast on dim1 and dim2 against x.
        scale: optional float attr, default 1.0.
        fixed_triu_mask: optional bool attr, only False is supported.
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (numpy.ndarray), dtype equals x dtype.
    """
    scale = _normalize_scale(scale)
    fixed_triu_mask = _normalize_fixed_triu_mask(fixed_triu_mask)
    _check_inputs(x, mask, fixed_triu_mask)

    x_dtype = x.dtype
    if _is_bfloat16(x_dtype):
        x_work = torch.from_numpy(np.asarray(x, dtype=np.float32))
    else:
        x_work = torch.from_numpy(x)
    mask_work = (
        None if mask is None else torch.from_numpy(np.asarray(mask, dtype=np.bool_))
    )

    y = _compute(x_work, mask_work, scale)
    res = y.numpy()
    if _is_bfloat16(x_dtype):
        res = res.astype(x_dtype, copy=False)
    return res


def aclnn_scaled_masked_softmax_golden(
    x, mask, scale, fixed_triu_mask, out=None, **kwargs
):
    """
    Aclnn golden for aclnnScaledMaskedSoftmax.
    Parameters follow @aclnnScaledMaskedSoftmaxGetWorkspaceSize without workspaceSize & executor.
    All the input Tensors are torch.Tensor.

    Args:
        x: 4-D input tensor, support float32 / float16 / bfloat16.
        mask: optional 4-D bool tensor, only broadcast on dim1 and dim2 against x.
        scale: float attr, may be a 0-D tensor / numpy scalar.
        fixed_triu_mask: bool attr, may be a 0-D tensor / numpy scalar, only False is supported.
        out: optional output tensor, written back when provided.
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (torch.Tensor), dtype equals x dtype.
    """
    scale = _normalize_scale(scale)
    fixed_triu_mask = _normalize_fixed_triu_mask(fixed_triu_mask)
    _check_inputs(x, mask, fixed_triu_mask)

    y = _compute(x, mask, scale)
    if out is not None:
        out.copy_(y)
        return out
    return y
