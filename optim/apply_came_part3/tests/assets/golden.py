# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK NumPy golden for ApplyCamePart3."""

import numpy as np


__golden__ = {"kernel": {"apply_came_part3": "apply_came_part3_golden"}}
__spec__ = {"apply_came_part3": "ApplyCamePart3TestSpec"}


def _fp32_scalar(value):
    return np.asarray(value, dtype=np.float32).reshape(-1)[0]


def apply_came_part3_golden(
    u,
    m,
    eps,
    beta1,
    clip_threshold,
    sum_square_u,
    global_shape=None,
    *,
    use_first_moment=False,
    **kwargs,
):
    """Return ``[m, sum_u_r, sum_u_c, sum_u_rc]`` for NumPy TTK inputs.

    The scalar clipping branch deliberately mirrors the A2 kernel: ``scale``
    replaces 1 only when ``scale > 1``. In particular, ``0/0`` leaves the
    clipping divisor at 1, while a positive value divided by zero produces an
    infinite divisor and therefore an inverse clipping factor of 0.
    """
    del kwargs
    u_array = np.asarray(u)
    m_array = np.asarray(m)
    if u_array.ndim != 2 or m_array.ndim != 2 or u_array.shape != m_array.shape:
        raise ValueError("u and m must have the same non-empty rank-2 shape")
    if u_array.size == 0:
        raise ValueError("empty tensors are not supported")

    u_fp32 = u_array.astype(np.float32)
    m_fp32 = m_array.astype(np.float32)
    if global_shape is None:
        global_n = np.float32(u_array.shape[0])
        global_m = np.float32(u_array.shape[1])
    else:
        shape_array = np.asarray(global_shape).reshape(-1)
        if shape_array.size != 2:
            raise ValueError("global_shape must contain exactly two elements")
        global_n = np.float32(shape_array[0])
        global_m = np.float32(shape_array[1])

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        scale = np.float32(_fp32_scalar(sum_square_u) / np.float32(global_n * global_m))
        scale = np.float32(scale / _fp32_scalar(clip_threshold))
    max_value = np.float32(1.0)
    if scale > np.float32(1.0):
        max_value = scale
    inverse_clip = np.float32(np.float32(1.0) / max_value)

    beta = _fp32_scalar(beta1)
    one_minus_beta = np.float32(np.float32(1.0) - beta)
    u_hat = np.multiply(u_fp32, inverse_clip, dtype=np.float32)
    updated_m = np.add(
        np.multiply(m_fp32, beta, dtype=np.float32),
        np.multiply(u_hat, one_minus_beta, dtype=np.float32),
        dtype=np.float32,
    )
    difference = np.subtract(u_hat, updated_m, dtype=np.float32)
    stat = np.add(
        np.multiply(difference, difference, dtype=np.float32),
        _fp32_scalar(eps),
        dtype=np.float32,
    )

    if bool(np.asarray(use_first_moment).reshape(-1)[0]):
        m_out = updated_m.astype(m_array.dtype)
    else:
        m_out = np.array(m_array, copy=True)
    sum_u_r = np.sum(stat, axis=1, dtype=np.float32)
    sum_u_c = np.sum(stat, axis=0, dtype=np.float32)
    sum_u_rc = np.asarray([np.sum(stat, dtype=np.float32)], dtype=np.float32)
    return [m_out, sum_u_r, sum_u_c, sum_u_rc]


class ApplyCamePart3TorchBenchmark:
    """PyTorch competitor implementation used for GPU cross-check and timing."""

    def __init__(self, use_first_moment=False, **kwargs):
        import torch

        del kwargs
        self.use_first_moment = bool(use_first_moment)
        self._compiled = torch.compile(self._compute)

    def _compute(self, u, m, eps, beta1, clip_threshold, sum_square_u, global_shape=None):
        import torch

        u_fp32 = u.to(torch.float32)
        m_fp32 = m.to(torch.float32)
        if global_shape is None:
            global_n = torch.tensor(u.shape[0], dtype=torch.float32, device=u.device)
            global_m = torch.tensor(u.shape[1], dtype=torch.float32, device=u.device)
        else:
            global_n = global_shape.reshape(-1)[0].to(torch.float32)
            global_m = global_shape.reshape(-1)[1].to(torch.float32)

        scale = sum_square_u.reshape(-1)[0] / (global_n * global_m)
        scale = scale / clip_threshold.reshape(-1)[0]
        divisor = torch.where(scale > 1.0, scale, torch.ones_like(scale))
        u_hat = u_fp32 / divisor
        beta = beta1.reshape(-1)[0]
        updated_m = m_fp32 * beta + u_hat * (1.0 - beta)
        difference = u_hat - updated_m
        stat = difference * difference + eps.reshape(-1)[0]
        m_out = updated_m.to(m.dtype) if self.use_first_moment else m.clone()
        return [m_out, stat.sum(dim=1), stat.sum(dim=0), stat.sum().reshape(1)]

    def __call__(self, u, m, eps, beta1, clip_threshold, sum_square_u, global_shape=None):
        return self._compiled(u, m, eps, beta1, clip_threshold, sum_square_u, global_shape)


class ApplyCamePart3TestSpec:
    golden = apply_came_part3_golden
    third_party = {"torch": ApplyCamePart3TorchBenchmark}
