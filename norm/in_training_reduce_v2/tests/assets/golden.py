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

The operator keeps N and C and reduces every spatial axis.  Channel-first
formats reduce dimension 2 onward; channel-last formats reduce dimensions
between N and the final C axis:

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

import hashlib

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
    """Match the kernel input arithmetic without lowering a diagnostic FP64 input."""
    if x.dtype in (torch.float16, torch.bfloat16):
        return x.to(torch.float32)
    return x


def _true_value_input(x):
    """Use the in_training-family FP64 true-value convention."""
    if x.dtype == torch.float64:
        return x
    return x.to(torch.float64)


def _input_format(kwargs, default="ND"):
    """Return the logical input format carried by TestSpec metadata."""
    for key in ("input_ori_formats", "input_formats"):
        formats = kwargs.get(key) or []
        if formats:
            value = formats[0]
            if isinstance(value, (list, tuple)):
                value = value[0]
            return str(value).upper()
    return default


def _spatial_dims(x, kwargs, default_format="ND"):
    fmt = _input_format(kwargs, default_format)
    if fmt in ("NHWC", "NDHWC"):
        return tuple(range(1, x.ndim - 1))
    return tuple(range(2, x.ndim))


def _compute(x, **kwargs):
    """Return ``[sum, square_sum]`` as Torch tensors in def.cpp output order.

    This is the sole true-value computation core used by both the TestSpec and
    the compatibility ``__golden__`` entry.  Long spatial reductions follow
    the instance/in_training family convention and accumulate in FP64.  This
    is an upward true-value choice, not an override that lowers Promote input.
    """
    x_compute = _true_value_input(x)
    reduce_dims = _spatial_dims(x_compute, kwargs)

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


def _customize_inputs(x, **kwargs):
    """Create deterministic normal-distribution inputs for tagged L1 cases.

    TTK's native ``input_data_ranges`` path generates uniform values.  The
    500-case generalization generator tags half of its rows with ``_normal_``;
    this hook replaces only those inputs and leaves all other suites unchanged.
    A SHA-256-derived seed makes each testcase stable across Python processes.
    """
    testcase_name = str(kwargs.get("testcase_name", ""))
    if "_normal_" not in testcase_name:
        return (x,)

    input_ranges = kwargs.get("input_ranges") or ()
    if not input_ranges or input_ranges[0][0] is None or input_ranges[0][1] is None:
        return (x,)
    lower, upper = input_ranges[0]
    if lower == upper:
        x.fill(lower)
        return (x,)

    digest = hashlib.sha256(testcase_name.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], byteorder="little", signed=False)
    generator = np.random.default_rng(seed)
    mean = (float(lower) + float(upper)) / 2.0
    standard_deviation = (float(upper) - float(lower)) / 6.0
    values = generator.normal(mean, standard_deviation, size=x.shape)
    values = np.clip(values, lower, upper).astype(x.dtype, copy=False)
    np.copyto(x, values, casting="unsafe")
    return (x,)


class _INTrainingReduceV2Compose:
    """Independent GPU competitor composition aligned with the arch35 kernel.

    Operation order follows the implementation, rather than replacing the two
    outputs with a variance/mean identity:

    1. ``LoadTensorForDtypeTIn`` promotes FP16 lanes to FP32;
    2. the sum path reduces the original values;
    3. the square-sum path performs ``Mul(x, x)`` first, then reduces it;
    4. both NPU outputs are stored as FP32.

    High-level Torch cannot prescribe the exact RegBase VL=64 lane-wise
    ``ReduceSum``/pairwise tree used by ``in_training_reduce_v2_ar_full_reduce.h``.
    This composition therefore matches the observable dtype and operation
    sequence, while the backend owns the internal reduction tree.
    """

    def __init__(self, **kwargs):
        self.input_format = _input_format(kwargs)

    def __call__(self, x, **kwargs):
        x_compute = _kernel_compute_input(x)
        reduce_dims = _spatial_dims(x_compute, kwargs, self.input_format)

        if reduce_dims:
            # Kernel sum path: reduce the original x lanes.
            sum_out = torch.sum(x_compute, dim=reduce_dims, keepdim=True)
            # Kernel square-sum path: Mul first, then an independent reduction.
            squared = torch.mul(x_compute, x_compute)
            square_sum_out = torch.sum(squared, dim=reduce_dims, keepdim=True)
        else:
            sum_out = torch.clone(x_compute)
            square_sum_out = torch.mul(x_compute, x_compute)

        # NPU T_SUM is always float.  This cast aligns the competitor outputs;
        # it does not alter the Promote-aware CPU true-value path in _compute().
        return [
            sum_out.to(dtype=torch.float32),
            square_sum_out.to(dtype=torch.float32),
        ]


class INTrainingReduceV2KernelSpec:
    """Shared kernel/GEIR TestSpec; parameters follow def.cpp (``x`` only)."""

    def golden(x, **kwargs):
        return _kernel_golden(x, **kwargs)

    customize_inputs = _customize_inputs
    third_party = {"torch": _INTrainingReduceV2Compose}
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
