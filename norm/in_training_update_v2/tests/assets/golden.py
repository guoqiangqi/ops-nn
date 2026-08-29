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

"""INTrainingUpdateV2 golden and correlated-input generator.

The seven parameters follow ``in_training_update_v2_def.cpp`` exactly.  The
customizer derives ``sum`` and ``square_sum`` from ``x`` so normal cases model
the preceding INTrainingReduceV2 node.  Tagged ``negvar`` cases deliberately
provide a negative raw variance to cover the public numerical guard.
"""

import numpy as np
import torch


__spec__ = {"in_training_update_v2": "INTrainingUpdateV2TestSpec"}
__golden__ = {
    "kernel": {"in_training_update_v2": "in_training_update_v2_golden"},
}


_TOL = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _attr(kwargs, name, default):
    value = kwargs.get(name)
    if value is None and isinstance(kwargs.get("attributes"), dict):
        value = kwargs["attributes"].get(name)
    if value is None:
        return default
    return float(value)


def _dtype_name(dtype):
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
        "fp64": "float64",
        "double": "float64",
    }.get(name, name)


def _as_tensor(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(np.ascontiguousarray(np.asarray(value)))


def _layout(kwargs):
    formats = kwargs.get("input_ori_formats") or kwargs.get("input_formats") or ()
    value = formats[0] if isinstance(formats, (list, tuple)) and formats else formats
    value = str(value).upper()
    if "NHWC" in value:
        return "NHWC"
    return "NCHW"


def _compute_dtype(*values):
    dtype = torch.float32
    for value in values:
        if value is not None and value.dtype.is_floating_point:
            dtype = torch.promote_types(dtype, value.dtype)
    return dtype


def _reshape_stat(value, n, c, name):
    if value.numel() != n * c:
        raise ValueError(f"{name} must contain N*C={n * c} elements")
    return value.reshape(n, c)


def _reshape_affine(value, n, c, name):
    if value.numel() not in (c, n * c):
        raise ValueError(f"{name} must contain C or N*C elements")
    rows = value.numel() // c
    matrix = value.reshape(rows, c)
    return matrix.expand(n, c) if rows == 1 else matrix


def _compute(
    x,
    sum_value,
    square_sum,
    gamma,
    beta,
    mean,
    variance,
    momentum,
    epsilon,
    layout,
    force_fp32=False,
):
    x_tensor = _as_tensor(x)
    sum_tensor = _as_tensor(sum_value)
    square_tensor = _as_tensor(square_sum)
    gamma_tensor = _as_tensor(gamma)
    beta_tensor = _as_tensor(beta)
    running_mean = _as_tensor(mean)
    running_variance = _as_tensor(variance)

    if x_tensor.ndim != 4:
        raise ValueError(f"x must be rank 4, got rank {x_tensor.ndim}")
    n = x_tensor.shape[0]
    c = x_tensor.shape[-1] if layout == "NHWC" else x_tensor.shape[1]
    r = (
        x_tensor.shape[1] * x_tensor.shape[2]
        if layout == "NHWC"
        else x_tensor.shape[2] * x_tensor.shape[3]
    )
    if r <= 0 and n != 0 and c != 0:
        raise ValueError("H and W must be positive for a non-empty N/C tensor")

    dtype = (
        torch.float32
        if force_fp32
        else _compute_dtype(
            x_tensor,
            sum_tensor,
            square_tensor,
            gamma_tensor,
            beta_tensor,
            running_mean,
            running_variance,
        )
    )
    x_compute = x_tensor.to(dtype=dtype)
    sum_matrix = _reshape_stat(sum_tensor.to(dtype=dtype), n, c, "sum")
    square_matrix = _reshape_stat(square_tensor.to(dtype=dtype), n, c, "square_sum")

    # Tiling stores all scalars as fp32.  Preserve that quantization and the
    # kernel's multiply/add operation order even under Golden Promote mode.
    scalar_device = x_compute.device

    def scalar(value):
        return torch.tensor(value, dtype=torch.float32, device=scalar_device).to(
            dtype=dtype
        )

    inv_r = scalar(0.0 if r == 0 else float(np.float32(1.0) / np.float32(r)))
    bessel = scalar(0.0 if r <= 1 else float(np.float32(r) / np.float32(r - 1)))
    momentum_value = scalar(momentum)
    one_minus_momentum = scalar(float(np.float32(1.0) - np.float32(momentum)))
    epsilon_value = scalar(epsilon)

    current_mean = torch.mul(sum_matrix, inv_r)
    raw_variance = torch.sub(
        torch.mul(square_matrix, inv_r), torch.mul(current_mean, current_mean)
    )
    biased_variance = torch.where(
        raw_variance < 0, torch.zeros_like(raw_variance), raw_variance
    )
    current_variance = torch.mul(biased_variance, bessel)
    std_value = torch.sqrt(torch.add(biased_variance, epsilon_value))

    broadcast_shape = (n, 1, 1, c) if layout == "NHWC" else (n, c, 1, 1)
    if gamma_tensor is not None and beta_tensor is not None:
        gamma_matrix = _reshape_affine(gamma_tensor.to(dtype=dtype), n, c, "gamma")
        beta_matrix = _reshape_affine(beta_tensor.to(dtype=dtype), n, c, "beta")
        scale = torch.div(gamma_matrix, std_value)
        bias = torch.sub(beta_matrix, torch.mul(scale, current_mean))
        y = torch.add(
            torch.mul(x_compute, scale.reshape(broadcast_shape)),
            bias.reshape(broadcast_shape),
        )
    else:
        y = torch.div(
            torch.sub(x_compute, current_mean.reshape(broadcast_shape)),
            std_value.reshape(broadcast_shape),
        )

    if running_mean is not None and running_variance is not None:
        running_mean_matrix = _reshape_stat(running_mean.to(dtype=dtype), n, c, "mean")
        running_var_matrix = _reshape_stat(
            running_variance.to(dtype=dtype), n, c, "variance"
        )
        batch_mean = torch.add(
            torch.mul(current_mean, momentum_value),
            torch.mul(running_mean_matrix, one_minus_momentum),
        )
        batch_variance = torch.add(
            torch.mul(current_variance, momentum_value),
            torch.mul(running_var_matrix, one_minus_momentum),
        )
    else:
        batch_mean = current_mean.clone()
        batch_variance = current_variance.clone()

    return [
        y.to(dtype=x_tensor.dtype),
        batch_mean.reshape(sum_tensor.shape).to(dtype=torch.float32),
        batch_variance.reshape(sum_tensor.shape).to(dtype=torch.float32),
    ]


def _kernel_golden(
    x,
    sum,
    square_sum,
    gamma=None,
    beta=None,
    mean=None,
    variance=None,
    momentum=0.1,
    epsilon=1e-5,
    **kwargs,
):
    momentum_value = _attr({**kwargs, "momentum": momentum}, "momentum", 0.1)
    epsilon_value = _attr({**kwargs, "epsilon": epsilon}, "epsilon", 1e-5)
    outputs = _compute(
        x,
        sum,
        square_sum,
        gamma,
        beta,
        mean,
        variance,
        momentum_value,
        epsilon_value,
        _layout(kwargs),
        force_fp32=False,
    )
    dtype_names = [_dtype_name(value) for value in (kwargs.get("output_dtypes") or ())]
    result = []
    for index, output in enumerate(outputs):
        array = output.detach().cpu().contiguous().numpy()
        if index < len(dtype_names) and dtype_names[index] is not None:
            array = array.astype(dtype_names[index], copy=False)
        result.append(np.ascontiguousarray(array))
    return result


def _customize_inputs(
    x,
    sum,
    square_sum,
    gamma=None,
    beta=None,
    mean=None,
    variance=None,
    testcase_name=None,
    **kwargs,
):
    del sum, square_sum
    layout = _layout(kwargs)
    x_f32 = np.asarray(x).astype(np.float32, copy=False)
    reduce_axes = (1, 2) if layout == "NHWC" else (2, 3)
    sum_value = np.sum(x_f32, axis=reduce_axes, keepdims=True, dtype=np.float32)
    square_value = np.sum(
        np.multiply(x_f32, x_f32, dtype=np.float32),
        axis=reduce_axes,
        keepdims=True,
        dtype=np.float32,
    )
    if "negvar" in (testcase_name or ""):
        sum_value = np.ones_like(sum_value, dtype=np.float32)
        square_value = np.zeros_like(square_value, dtype=np.float32)
    if variance is not None:
        variance = np.maximum(np.asarray(variance), np.float32(0.125)).astype(
            np.float32, copy=False
        )
    return (
        x,
        np.ascontiguousarray(sum_value),
        np.ascontiguousarray(square_value),
        gamma,
        beta,
        mean,
        variance,
    )


class _INTrainingUpdateV2Compose:
    """Independent Torch composition matching the arch35 fp32 arithmetic."""

    def __init__(self, momentum=0.1, epsilon=1e-5, **kwargs):
        self.momentum = _attr({**kwargs, "momentum": momentum}, "momentum", 0.1)
        self.epsilon = _attr({**kwargs, "epsilon": epsilon}, "epsilon", 1e-5)
        self.layout = _layout(kwargs)

    def __call__(
        self,
        x,
        sum,
        square_sum,
        gamma=None,
        beta=None,
        mean=None,
        variance=None,
        **kwargs,
    ):
        layout = _layout(kwargs) if kwargs.get("input_ori_formats") else self.layout
        return _compute(
            x,
            sum,
            square_sum,
            gamma,
            beta,
            mean,
            variance,
            self.momentum,
            self.epsilon,
            layout,
            force_fp32=True,
        )


class INTrainingUpdateV2TestSpec:
    golden = _kernel_golden
    customize_inputs = _customize_inputs
    third_party = {"torch": _INTrainingUpdateV2Compose}
    tolerance = _TOL


def in_training_update_v2_golden(
    x,
    sum,
    square_sum,
    gamma=None,
    beta=None,
    mean=None,
    variance=None,
    momentum=0.1,
    epsilon=1e-5,
    *args,
    **kwargs,
):
    del args
    return tuple(
        _kernel_golden(
            x,
            sum,
            square_sum,
            gamma,
            beta,
            mean,
            variance,
            momentum=momentum,
            epsilon=epsilon,
            **kwargs,
        )
    )


# 【不存在】ACLNN 通路：CMakeLists.txt 明确使用 aclnn_exclude，仓内不新增
# REG_OP 公共契约之外的 API。
# 【不存在】E2E 通路：该融合算子通过 GE 图模式使用，仓内无框架绑定。
