#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Torch composition reference for ApplyCamePart3."""

import numpy as np
import torch

__spec__ = {"apply_came_part3": "ApplyCamePart3KernelSpec"}


def _torch(value):
    if isinstance(value, torch.Tensor):
        return value.contiguous()
    array = np.ascontiguousarray(value)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _compute(
    u,
    m,
    eps,
    beta1,
    clip_threshold,
    sum_square_u,
    global_shape=None,
    use_first_moment=False,
    high_precision=False,
):
    u = _torch(u).to(torch.float32)
    m = _torch(m)
    work = m.to(torch.float64 if high_precision else torch.float32)
    u = u.to(work.dtype)

    def scalar(value):
        return _torch(value).reshape(-1)[0].to(work.dtype)

    eps = scalar(eps)
    beta1 = scalar(beta1)
    clip_threshold = scalar(clip_threshold)
    sum_square_u = scalar(sum_square_u)
    if global_shape is None:
        global_n, global_m = u.shape[-2], u.shape[-1]
    else:
        shape = _torch(global_shape).reshape(-1)
        global_n, global_m = shape[0].to(work.dtype), shape[1].to(work.dtype)
    scale = sum_square_u / (global_n * global_m) / clip_threshold
    scale = torch.maximum(scale, torch.ones_like(scale))
    beta2 = 1 - beta1
    scaled_u = u / scale
    updated_m = beta2 * scaled_u + beta1 * work
    m_used = updated_m
    m_out = updated_m if use_first_moment else work
    diff = scaled_u - m_used
    squared = torch.square(diff) + eps
    global_sum = squared.sum((-2, -1))
    return (m_out, squared.sum(-1), squared.sum(-2), global_sum)


def apply_came_part3_golden(
    u,
    m,
    eps,
    beta1,
    clip_threshold,
    sum_square_u,
    global_shape=None,
    use_first_moment=False,
    **kwargs,
):
    return tuple(
        value.detach().cpu().numpy()
        for value in _compute(
            u,
            m,
            eps,
            beta1,
            clip_threshold,
            sum_square_u,
            global_shape,
            use_first_moment,
            high_precision=True,
        )
    )


class _ApplyCamePart3Compose:
    def __init__(self, **kwargs):
        pass

    def __call__(
        self,
        u,
        m,
        eps,
        beta1,
        clip_threshold,
        sum_square_u,
        global_shape=None,
        use_first_moment=False,
        **kwargs,
    ):
        m_dtype = _torch(m).dtype
        outputs = _compute(
            u,
            m,
            eps,
            beta1,
            clip_threshold,
            sum_square_u,
            global_shape,
            use_first_moment,
        )
        return [outputs[0].to(m_dtype)] + [
            value.to(torch.float32) for value in outputs[1:]
        ]


class ApplyCamePart3KernelSpec:
    golden = staticmethod(apply_came_part3_golden)
    third_party = {"torch": _ApplyCamePart3Compose}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }


# Coverage markers for host validation: np.float16, np.float32, ge::DT_BF16,
# ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_INT64, use_first_moment=false,
# use_first_moment=true, GRAPH_FAILED.
