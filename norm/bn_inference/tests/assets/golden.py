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

"""BNInference kernel/GEIR golden in the TestSpec multi-path format.

Pathway support copied from the approved requirement baseline:

| pathway | support | evidence |
|---------|---------|----------|
| kernel  | yes | ``op_kernel/`` contains the arch35 implementation |
| GEIR    | yes | ``op_graph/`` contains the guarded ``REG_OP(BNInference)`` |
| ACLNN   | no  | no ``op_host/op_api`` implementation or ACLNN symbol |
| e2e     | no  | the installed torch_npu binary has no ``aclnnBNInference`` symbol |

The Torch reference preserves the device's observable operation sequence::

    Add(variance, epsilon) -> Sqrt -> Div(1, ·) -> Sub(x, mean)
    -> Mul(rstd) -> Mul(gamma) -> Add(beta)

Missing ``scale`` and ``offset`` inject one and zero respectively, but the final
Mul/Add operations remain present. TTK-promoted inputs retain their promoted
precision in the golden core; the independent competitor path emulates the
device's FP32 intermediates. ``momentum``, ``use_global_stats`` and ``mode`` are
ABI-compatible inputs/attributes and do not affect the result.
"""

import ast

import numpy as np
import torch


# Kernel and GEIR use the same snake-case registration key and Spec class.
__spec__ = {"bn_inference": "BNInferenceKernelSpec"}

# Compatibility entry for the repository's legacy kernel golden loader.  It
# delegates to the same computation core as the TestSpec entry below.
__golden__ = {"kernel": {"bn_inference": "bn_inference_golden"}}

_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _numpy_dtype(dtype):
    """Resolve NumPy dtypes, including the optional bfloat16 extension."""
    name = _normalize_dtype_name(dtype)
    if name == "bfloat16":
        try:
            from ml_dtypes import bfloat16
        except ImportError as exc:
            raise RuntimeError(
                "BNInference bfloat16 golden requires the ml-dtypes package"
            ) from exc
        return bfloat16
    return np.dtype(name)


def _normalize_dtype_name(dtype):
    if isinstance(dtype, (list, tuple)):
        dtype = dtype[0] if dtype else None
    if dtype is None:
        return None
    name = str(dtype).lower().replace("torch.", "").replace("numpy.", "")
    return {
        "fp16": "float16",
        "half": "float16",
        "fp32": "float32",
        "float": "float32",
        "bf16": "bfloat16",
    }.get(name, name)


def _as_torch_tensor(value):
    """Convert a NumPy/torch input without losing a BF16 payload."""
    if isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(np.asarray(value))
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _to_numpy(tensor):
    """Convert a torch output to contiguous NumPy, including BF16."""
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(_numpy_dtype("bfloat16"))
    return np.ascontiguousarray(tensor.numpy())


def _sequence_value(value):
    """Parse the CSV string representation used by older TTK versions."""
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped.upper().startswith("FORMAT_"):
        return value
    try:
        return ast.literal_eval(stripped)
    except (SyntaxError, ValueError):
        return value


def _format_name(kwargs):
    for key in ("input_ori_formats", "input_formats"):
        values = _sequence_value(kwargs.get(key))
        if values is None:
            continue
        if isinstance(values, (list, tuple)):
            if not values:
                continue
            value = values[0]
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
        else:
            value = values
        if value is not None:
            return str(value).upper().replace("FORMAT_", "")
    return None


def _channel_axis(x, channel_count, kwargs):
    """Resolve the public logical format; x itself is never treated as ND."""
    if x.ndim not in (4, 5):
        raise ValueError(f"x rank must be 4 or 5, got {x.ndim}")

    fmt = _format_name(kwargs)
    expected_rank = {
        "NCHW": 4,
        "NHWC": 4,
        "NCDHW": 5,
        "NDHWC": 5,
    }
    if fmt is not None:
        if fmt not in expected_rank or expected_rank[fmt] != x.ndim:
            raise ValueError(f"unsupported x format/rank pair: {fmt}/{x.ndim}")
        return -1 if fmt in ("NHWC", "NDHWC") else 1

    # The remote third-party runner forwards tensor inputs and attributes, but
    # not format metadata.  A unique shape/C match is therefore the only sound
    # fallback.  Never guess an ambiguous layout: doing so would create a false
    # cross-check result for shapes whose axis 1 and last axis both equal C.
    candidates = []
    if x.shape[1] == channel_count:
        candidates.append(1)
    if x.shape[-1] == channel_count:
        candidates.append(-1)
    if not candidates:
        raise ValueError("mean length does not match any public channel axis")
    if len(candidates) != 1:
        raise ValueError(
            "ambiguous channel axis without input format metadata; use a "
            "cross-check case whose axis 1 and last axis are not both C"
        )
    return candidates[0]


def _parameter_compute(
    value, channel_count, rank, channel_axis, name, reference, compute_dtype
):
    if value is None:
        return None
    tensor = _as_torch_tensor(value)
    if tensor.numel() != channel_count:
        raise ValueError(
            f"{name} must contain C={channel_count} elements, got {tensor.numel()}"
        )
    shape = [1] * rank
    shape[channel_axis] = channel_count
    return torch.reshape(tensor.to(device=reference.device, dtype=compute_dtype), shape)


def _golden_compute_dtype(*tensors):
    """Keep TTK Promote inputs; only raise CPU FP16/BF16 to FP32."""
    return (
        torch.float64
        if any(
            tensor is not None and tensor.dtype == torch.float64 for tensor in tensors
        )
        else torch.float32
    )


def _compute(
    x,
    mean,
    variance,
    momentum,
    scale=None,
    offset=None,
    epsilon=1e-5,
    **kwargs,
):
    """Single Torch golden core; outputs follow ``bn_inference_def.cpp``."""
    del momentum  # ABI-compatible input; intentionally outside the math DAG.
    x_tensor = _as_torch_tensor(x)
    mean_tensor = _as_torch_tensor(mean)
    variance_tensor = _as_torch_tensor(variance)
    scale_tensor = None if scale is None else _as_torch_tensor(scale)
    offset_tensor = None if offset is None else _as_torch_tensor(offset)
    if mean_tensor.numel() != variance_tensor.numel():
        raise ValueError("mean and variance must have the same C elements")

    channel_count = mean_tensor.numel()
    channel_axis = _channel_axis(x_tensor, channel_count, kwargs)
    compute_dtype = _golden_compute_dtype(
        x_tensor, mean_tensor, variance_tensor, scale_tensor, offset_tensor
    )
    x_compute = x_tensor.to(dtype=compute_dtype)
    mean_compute = _parameter_compute(
        mean_tensor,
        channel_count,
        x_tensor.ndim,
        channel_axis,
        "mean",
        x_compute,
        compute_dtype,
    )
    variance_compute = _parameter_compute(
        variance_tensor,
        channel_count,
        x_tensor.ndim,
        channel_axis,
        "variance",
        x_compute,
        compute_dtype,
    )
    gamma_compute = _parameter_compute(
        scale_tensor,
        channel_count,
        x_tensor.ndim,
        channel_axis,
        "scale",
        x_compute,
        compute_dtype,
    )
    beta_compute = _parameter_compute(
        offset_tensor,
        channel_count,
        x_tensor.ndim,
        channel_axis,
        "offset",
        x_compute,
        compute_dtype,
    )
    if gamma_compute is None:
        gamma_compute = torch.ones_like(mean_compute)
    if beta_compute is None:
        beta_compute = torch.zeros_like(mean_compute)

    # The attribute itself is Float, so preserve its FP32 value even when TTK
    # promotes tensor inputs to FP64 for the cross-check reference.
    epsilon_compute = variance_compute.new_tensor(np.float32(epsilon).item())
    radicand = torch.add(variance_compute, epsilon_compute)
    sqrt_radicand = torch.sqrt(radicand)
    one_compute = torch.ones_like(sqrt_radicand)
    rstd = torch.div(one_compute, sqrt_radicand)
    centered = torch.sub(x_compute, mean_compute)
    normalized = torch.mul(centered, rstd)
    scaled = torch.mul(normalized, gamma_compute)
    affine = torch.add(scaled, beta_compute)
    return [affine]


def _output_dtype_names(kwargs):
    return [
        _normalize_dtype_name(value) for value in (kwargs.get("output_dtypes") or ())
    ]


def _kernel_golden(
    x,
    mean,
    variance,
    momentum,
    scale=None,
    offset=None,
    epsilon=1e-5,
    use_global_stats=True,
    mode=1,
    **kwargs,
):
    """Kernel/GEIR adapter: NumPy inputs and a one-element NumPy list out."""
    nested_attributes = kwargs.get("attributes")
    epsilon_value = (
        nested_attributes.get("epsilon", epsilon)
        if isinstance(nested_attributes, dict)
        else epsilon
    )
    epsilon_value = float(epsilon_value)
    del use_global_stats, mode  # Compatibility attributes do not enter the DAG.
    outputs = _compute(
        x,
        mean,
        variance,
        momentum,
        scale,
        offset,
        epsilon=epsilon_value,
        **kwargs,
    )
    dtype_names = _output_dtype_names(kwargs)
    result = []
    for index, output in enumerate(outputs):
        array = _to_numpy(output)
        if index < len(dtype_names) and dtype_names[index] is not None:
            array = array.astype(_numpy_dtype(dtype_names[index]), copy=False)
        result.append(np.ascontiguousarray(array))
    return result


class _BNInferenceCompose:
    """Independent Torch competitor composition matching FP32 device order."""

    def __init__(
        self,
        epsilon=1e-5,
        use_global_stats=True,
        mode=1,
        **kwargs,
    ):
        nested_attributes = kwargs.get("attributes")
        epsilon_value = (
            nested_attributes.get("epsilon", epsilon)
            if isinstance(nested_attributes, dict)
            else epsilon
        )
        self.epsilon = float(
            torch.tensor(float(epsilon_value), dtype=torch.float32).item()
        )
        del use_global_stats, mode

    def __call__(
        self,
        x,
        mean,
        variance,
        momentum,
        scale=None,
        offset=None,
        **kwargs,
    ):
        del momentum
        channel_count = mean.numel()
        if variance.numel() != channel_count:
            raise ValueError("mean and variance must have the same C elements")
        # Use a channel-first [N, C, spatial] view here so this competitor
        # path is independent from the golden's arbitrary-rank broadcasting.
        channel_axis = _channel_axis(x, channel_count, kwargs)
        x_channel_first = x.movedim(channel_axis, 1) if channel_axis == -1 else x
        if x_channel_first.shape[1] != channel_count:
            raise ValueError("mean length does not match the public channel axis")
        if x.numel() == 0:
            return [x.clone()]
        original_cf_shape = x_channel_first.shape
        x_fp32 = x_channel_first.to(dtype=torch.float32).reshape(
            x_channel_first.shape[0], channel_count, -1
        )

        def parameter_fp32(value, name, default):
            if value is None:
                return torch.full(
                    (1, channel_count, 1),
                    default,
                    dtype=torch.float32,
                    device=x_fp32.device,
                )
            if value.numel() != channel_count:
                raise ValueError(
                    f"{name} must contain C={channel_count} elements, got {value.numel()}"
                )
            return value.to(device=x_fp32.device, dtype=torch.float32).reshape(
                1, channel_count, 1
            )

        mean_fp32 = parameter_fp32(mean, "mean", 0.0)
        variance_fp32 = parameter_fp32(variance, "variance", 0.0)
        gamma_fp32 = parameter_fp32(scale, "scale", 1.0)
        beta_fp32 = parameter_fp32(offset, "offset", 0.0)

        epsilon_fp32 = variance_fp32.new_tensor(self.epsilon)
        radicand = torch.add(variance_fp32, epsilon_fp32)
        sqrt_radicand = torch.sqrt(radicand)
        rstd = torch.div(torch.ones_like(sqrt_radicand), sqrt_radicand)
        centered = torch.sub(x_fp32, mean_fp32)
        normalized = torch.mul(centered, rstd)
        scaled = torch.mul(normalized, gamma_fp32)
        affine = torch.add(scaled, beta_fp32)
        output_cf = affine.reshape(original_cf_shape).to(dtype=x.dtype)
        output = output_cf.movedim(1, -1) if channel_axis == -1 else output_cf
        return [output]


class BNInferenceKernelSpec:
    """Shared TestSpec for the BNInference kernel and GEIR pathways."""

    golden = _kernel_golden
    third_party = {"torch": _BNInferenceCompose}
    tolerance = _TOL


def bn_inference_golden(
    x,
    mean,
    variance,
    momentum,
    scale=None,
    offset=None,
    epsilon=1e-5,
    use_global_stats=True,
    mode=1,
    **kwargs,
):
    """Compatibility entry whose parameter order follows ``REG_OP`` exactly."""
    legacy_kwargs = dict(kwargs)
    if not legacy_kwargs.get("output_dtypes"):
        legacy_kwargs["output_dtypes"] = [
            _normalize_dtype_name(_as_torch_tensor(x).dtype)
        ]
    return tuple(
        _kernel_golden(
            x,
            mean,
            variance,
            momentum,
            scale,
            offset,
            epsilon=epsilon,
            use_global_stats=use_global_stats,
            mode=mode,
            **legacy_kwargs,
        )
    )


# 【不存在】ACLNN通路：2026-08-23 对项目私有 CANN 9.2.0 的 libopapi.so
# 执行 strings，aclnnBNInference 命中 0；对照 aclnnBatchNorm 系列有命中。
# 本算子也没有 op_host/op_api 实现或 aclnn 接口文档。
# 【不存在】e2e通路：2026-08-23 对 torch_npu 2.7.1.post5 的
# libtorch_npu.so 执行 strings，aclnnBNInference 命中 0；对照
# aclnnBatchNorm/aclnnBatchNormBackward 均有命中。该二进制时间为
# 2026-07-30，晚于 BNInference 公共 REG_OP 的 2020-10-16 入库时间。
