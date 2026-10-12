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

"""INTrainingReduceV2 multi-path golden in the TestSpec format.

The operator keeps N and C and reduces the spatial axes
(NHWC: H/W; NDHWC: D/H/W; otherwise dimension 2 onward):

    sum        = sum(x)
    square_sum = sum(x * x)

Only one registration key is needed: kernel and GEIR both resolve the snake-case
operator name and share :class:`INTrainingReduceV2KernelSpec`.  The legacy
``__golden__`` entry remains available and calls the same Torch computation core.

The reference math uses Torch competitor operators rather than a NumPy formula.
As an ``in_training`` large-reduction operator, its CPU true-value core computes
in FP64.  Promote mode also exposes FP64 outputs to cross-check; no promoted
FP64 input is ever cast downward.
"""

import numpy as np
import torch


__spec__ = {
    # kernel + GEIR share this snake-case key and this one Spec class.
    "in_training_reduce_v2": "INTrainingReduceV2KernelSpec",
}

__golden__ = {
    "kernel": {"in_training_reduce_v2": "in_training_reduce_v2_golden"},
}


_TOL = {
    # Both outputs are fixed FP32 according to in_training_reduce_v2_def.cpp.
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _kernel_compute_input(x):
    """Apply the operator precision contract without lowering a diagnostic FP64 input."""
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.to(torch.float32)
    return x


def _true_value_input(x):
    """Use the in_training-family FP64 true-value convention."""
    if x.dtype == torch.float64:
        return x
    return x.to(torch.float64)


def _input_format(kwargs, default="ND"):
    for key in ("input_ori_formats", "input_formats"):
        formats = kwargs.get(key)
        if formats:
            value = formats[0]
            while isinstance(value, (list, tuple)):
                value = value[0]
            return str(value).upper()
    return default


def _spatial_dims(rank, kwargs, default="ND"):
    layout = _input_format(kwargs, default)
    if layout in ("NHWC", "NDHWC"):
        expected_rank = 4 if layout == "NHWC" else 5
        if rank != expected_rank:
            raise ValueError(f"{layout} input must have rank {expected_rank}")
        return tuple(range(1, rank - 1))
    return tuple(range(2, rank))


def _compute(x, **kwargs):
    """Return ``[sum, square_sum]`` as Torch tensors in def.cpp output order.

    This is the sole true-value computation core used by both the TestSpec and
    the compatibility ``__golden__`` entry.  Long spatial reductions follow
    the instance/in_training family convention and accumulate in FP64.  This
    is an upward true-value choice, not an override that lowers Promote input.
    """
    x_compute = _true_value_input(x)
    reduce_dims = _spatial_dims(x_compute.ndim, kwargs)

    if not reduce_dims:
        # A rank-2 ND input has no spatial dimension, so each (N, C) row has R=1.
        sum_out = torch.clone(x_compute)
        square_sum_out = torch.square(x_compute)
    else:
        sum_out = torch.sum(x_compute, dim=reduce_dims, keepdim=True)
        square_sum_out = torch.sum(
            torch.square(x_compute), dim=reduce_dims, keepdim=True
        )
    return [sum_out, square_sum_out]


def _to_numpy_inputs(x):
    if isinstance(x, torch.Tensor):
        return x
    return torch.from_numpy(np.ascontiguousarray(x))


def _output_dtype_names(kwargs):
    output_dtypes = kwargs.get("output_dtypes") or []
    names = []
    for dtype in output_dtypes:
        if isinstance(dtype, (list, tuple)):
            dtype = dtype[0]
        names.append(str(dtype))
    return names


def _kernel_golden(x, **kwargs):
    """Kernel/GEIR container adapter: NumPy in, NumPy list out."""
    outputs = _compute(_to_numpy_inputs(x), **kwargs)
    output_dtypes = _output_dtype_names(kwargs)
    result = []
    for index, output in enumerate(outputs):
        array = output.detach().cpu().contiguous().numpy()
        if index < len(output_dtypes):
            array = array.astype(output_dtypes[index], copy=False)
        result.append(np.ascontiguousarray(array))
    return result


class _INTrainingReduceV2Compose:
    """Independent FP32 Torch sum and square-sum over the contract spatial axes."""

    def __init__(self, **kwargs):
        self.input_format = _input_format(kwargs)

    def __call__(self, x, **kwargs):
        x_compute = _kernel_compute_input(x)
        dims = _spatial_dims(x_compute.ndim, kwargs, self.input_format)
        if dims:
            sum_out = torch.sum(x_compute, dim=dims, keepdim=True)
            square_sum_out = torch.sum(
                torch.mul(x_compute, x_compute), dim=dims, keepdim=True
            )
        else:
            sum_out = torch.clone(x_compute)
            square_sum_out = torch.mul(x_compute, x_compute)
        return [sum_out.to(dtype=torch.float32), square_sum_out.to(dtype=torch.float32)]


class _INTrainingReduceV2TensorFlowCompose:
    """Independent TensorFlow reduction used by the remote TF endpoint."""

    def __init__(self, **kwargs):
        self.input_format = _input_format(kwargs)

    def __call__(self, x, **kwargs):
        # Resolve lazily; local CPU golden does not require TensorFlow.
        import importlib

        tf = importlib.import_module("tensorflow")

        x_compute = (
            tf.cast(x, tf.float32) if x.dtype in (tf.float16, tf.bfloat16) else x
        )
        rank = x_compute.shape.rank
        if rank is None:
            raise ValueError("INTrainingReduceV2 requires a statically known rank")
        reduce_axes = _spatial_dims(rank, kwargs, self.input_format)
        if reduce_axes:
            sum_out = tf.reduce_sum(x_compute, axis=reduce_axes, keepdims=True)
            square_sum_out = tf.reduce_sum(
                tf.square(x_compute), axis=reduce_axes, keepdims=True
            )
        else:
            sum_out = tf.identity(x_compute)
            square_sum_out = tf.square(x_compute)
        return [tf.cast(sum_out, tf.float32), tf.cast(square_sum_out, tf.float32)]


class INTrainingReduceV2KernelSpec:
    """Shared kernel/GEIR TestSpec; parameters follow def.cpp (``x`` only)."""

    def golden(x, **kwargs):
        return _kernel_golden(x, **kwargs)

    third_party = {
        "torch": _INTrainingReduceV2Compose,
        "tf": _INTrainingReduceV2TensorFlowCompose,
    }
    tolerance = _TOL


def in_training_reduce_v2_golden(x, *args, **kwargs):
    """Compatibility entry for the historical ``__golden__`` kernel loader."""
    del args
    legacy_kwargs = dict(kwargs)
    if not legacy_kwargs.get("output_dtypes"):
        # The old entry predates Promote/TestSpec and promises fixed FP32 outputs.
        legacy_kwargs["output_dtypes"] = [["float32"], ["float32"]]
    return tuple(_kernel_golden(x, **legacy_kwargs))


# 【不存在】ACLNN 通路：op_host/CMakeLists.txt declares ``ACLNNTYPE aclnn_exclude``;
# this operator has neither op_host/op_api nor an aclnn interface document.
# 【不存在】e2e 通路：the approved support surface is GE-only (README.md), and the
# repository contains neither a torch binding nor an ACLNN entry for this operator.
