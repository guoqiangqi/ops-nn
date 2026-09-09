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
"""Independent ND Mix reference and deterministic input hooks for TTK."""

from pathlib import Path
import sys
import numpy as np

# Reuse only dtype codecs, never the migrated kernel or its quantization reference.
sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "common/tests/st/arch35"))


def dtype_to_str(dtype):
    return str(dtype)


def cast_output_dtype(value, dtype):
    if dtype == "bfloat16":
        import ml_dtypes

        return value.astype(ml_dtypes.bfloat16)
    return value.astype(dtype)


def torch_to_numpy(value):
    from matmul_golden_util import torch_to_numpy as convert

    return convert(value)


def write_back(dst, src):
    if isinstance(dst, np.ndarray):
        np.copyto(dst, src)
    else:
        import torch

        # NumPy extension dtypes cannot be passed directly to torch.from_numpy.
        # They have already been rounded to the input dtype, so FP32 conversion
        # is lossless here; keep integer bias in its original integer dtype.
        if str(src.dtype) in ("bfloat16", "float8_e4m3fn", "float8_e5m2", "hifloat8"):
            src = src.astype(np.float32)
        dst.copy_(torch.from_numpy(src).to(dst.dtype))


def to_numpy(value):
    return (
        value
        if value is None or isinstance(value, np.ndarray)
        else torch_to_numpy(value)
    )


def reference(x1, x2, scale, bias, token, ta, tb, out_dtype):
    x1, x2, scale, bias, token = map(to_numpy, (x1, x2, scale, bias, token))
    a = np.swapaxes(x1, -1, -2) if ta else x1
    b = np.swapaxes(x2, -1, -2) if tb else x2
    integer = dtype_to_str(x1.dtype) == "int8"
    acc = np.matmul(
        a.astype(np.int64 if integer else np.float64),
        b.astype(np.int64 if integer else np.float64),
    )
    if bias is not None and bias.ndim == 3:
        bias = bias.reshape(acc.shape[:-2] + (1, acc.shape[-1]))
    integer_bias = bias is not None and dtype_to_str(bias.dtype) == "int32"
    if integer_bias:
        if not integer:
            raise ValueError("INT32 bias is outside the low-float Mix contract")
        acc = acc + bias.astype(np.int64)
    if integer and (
        np.any(acc > np.iinfo(np.int32).max) or np.any(acc < np.iinfo(np.int32).min)
    ):
        raise ValueError("Golden input exceeds the INT32 accumulation contract")
    out = acc.astype(np.float32) * scale.astype(np.float32)
    if token is not None:
        out = out * (
            token.astype(np.float32)
            if token.size == 1
            else token.astype(np.float32).reshape((-1, 1))
        )
    if bias is not None and not integer_bias:
        out = out + bias.astype(np.float32)
    return cast_output_dtype(out, out_dtype)


def inputs(x1, x2, scale, offset, bias, token, case_name):
    parts = case_name.split("_")
    if len(parts) != 4 or parts[0] != "mixnd":
        raise ValueError(
            "This plugin requires a generated mixnd case with an embedded seed"
        )
    rng = np.random.default_rng(int(parts[2], 16))
    index_id = int(parts[3])
    pattern = index_id % 4
    values = []
    for index, value in enumerate((x1, x2, scale, offset, bias, token)):
        if value is None:
            values.append(None)
            continue
        arr = to_numpy(value)
        if index_id in (900000, 900001):
            if index in (0, 1):
                data = np.full(arr.shape, 127)
            elif index == 4:
                # These cases explicitly use the fixed regression K=2048.
                data = np.full(arr.shape, -2048 * 127 * 127 + 1)
            else:
                data = np.ones(arr.shape)
        elif index in (2, 5):
            # Positive, nonuniform and exactly representable in BF16/FP32.
            data = rng.integers(1, 8, size=arr.shape) / 8
        elif index == 4 and dtype_to_str(arr.dtype) == "int32":
            data = rng.integers(-11, 12, size=arr.shape)
        elif pattern == 1:
            data = np.zeros(arr.shape)
        elif pattern == 2:
            data = (
                ((np.arange(arr.size).reshape(arr.shape) % 2) * 2 - 1) * (index + 1) / 4
            )
        else:
            data = rng.integers(-8, 9, size=arr.shape) / (
                1 if dtype_to_str(arr.dtype) == "int8" else 4
            )
        values.append(data.astype(arr.dtype))
    return tuple(values)


class MixNdKernelSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        bias=None,
        pertoken_scale=None,
        *,
        dtype,
        transpose_x1=False,
        transpose_x2=False,
        group_size=0,
        **kwargs,
    ):
        if offset is not None or group_size:
            raise ValueError("Only ordinary ND Mix without offset is in scope")
        return [
            reference(
                x1,
                x2,
                scale,
                bias,
                pertoken_scale,
                transpose_x1,
                transpose_x2,
                kwargs["output_dtypes"][0],
            )
        ]

    @staticmethod
    def customize_inputs(
        x1, x2, scale, offset=None, bias=None, pertoken_scale=None, **kwargs
    ):
        return inputs(
            x1, x2, scale, offset, bias, pertoken_scale, kwargs["testcase_name"]
        )


class MixNdAclnnSpec:
    @staticmethod
    def golden(
        x1,
        x2,
        scale,
        offset=None,
        pertokenScaleOptional=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        if offset is not None:
            raise ValueError("Offset is outside ordinary ND Mix")
        result = reference(
            x1,
            x2,
            scale,
            bias,
            pertokenScaleOptional,
            transposeX1,
            transposeX2,
            dtype_to_str(to_numpy(out).dtype),
        )
        if not isinstance(out, np.ndarray):
            import torch

            # TTK 3.0.0 cannot compare a Torch BF16 output with NumPy golden.
            # Keep the already-rounded reference values and use Torch comparison.
            return torch.from_numpy(result.astype(np.float32)).to(dtype=out.dtype)
        return result

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        scale,
        offset=None,
        pertokenScaleOptional=None,
        bias=None,
        transposeX1=False,
        transposeX2=False,
        out=None,
        **kwargs,
    ):
        original = (x1, x2, scale, offset, bias, pertokenScaleOptional)
        generated = inputs(*original, kwargs["testcase_name"])
        for dst, src in zip(original, generated):
            if dst is not None:
                write_back(dst, src)


__spec__ = {
    "quant_batch_matmul_v3": "MixNdKernelSpec",
    "aclnnQuantMatmulV4": "MixNdAclnnSpec",
}

# TTK 3.0.0 uses function registries; newer versions also accept TestSpec classes.
kernel_golden = MixNdKernelSpec.golden
kernel_inputs = MixNdKernelSpec.customize_inputs
aclnn_golden = MixNdAclnnSpec.golden
aclnn_inputs = MixNdAclnnSpec.customize_inputs
__golden__ = {
    "kernel": {"quant_batch_matmul_v3": "kernel_golden"},
    "aclnn": {"aclnnQuantMatmulV4": "aclnn_golden"},
}
__input__ = {
    "kernel": {"quant_batch_matmul_v3": "kernel_inputs"},
    "aclnn": {"aclnnQuantMatmulV4": "aclnn_inputs"},
}
