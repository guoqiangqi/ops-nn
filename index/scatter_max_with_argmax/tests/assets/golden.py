#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Golden script for scatter_max_with_argmax.

The reference result is computed with Torch tensor operations.  NumPy is used
only to bridge inputs/outputs; it does not perform the reference comparison or
selection.  torch_scatter is not a dependency of this repository, so the
Torch combination is used instead of the direct competitor.
"""

import os


os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

__golden__ = {
    "kernel": {"scatter_max_with_argmax": "scatter_max_with_argmax_golden"},
}
__spec__ = {
    "scatter_max_with_argmax": "ScatterMaxWithArgmaxTestSpec",
}


def _scatter_max_with_argmax_torch(x, indices, updates):
    import torch

    x_tensor = torch.as_tensor(x, dtype=torch.float32)
    indices_tensor = torch.as_tensor(indices, dtype=torch.long).reshape(-1)
    updates_tensor = torch.as_tensor(updates, dtype=torch.float32)

    out_shape = tuple(x_tensor.shape)
    n = int(x_tensor.shape[0]) if x_tensor.dim() > 0 else 1
    m = int(indices_tensor.numel())
    d = int(x_tensor.numel() // n) if n > 0 else 0

    y = torch.full((n, d), float("-inf"), dtype=torch.float32)
    argmax = torch.full((n, d), m, dtype=torch.int64)
    if n == 0 or d == 0 or m == 0:
        uncovered = argmax == m
        y = torch.where(uncovered, torch.zeros((), dtype=y.dtype), y)
        return y.reshape(out_shape).numpy(), argmax.reshape(out_shape).to(
            torch.int32
        ).numpy()

    updates_tensor = updates_tensor.reshape(m, d)
    valid = (indices_tensor >= 0) & (indices_tensor < n)
    if not bool(torch.all(valid)):
        positions = torch.nonzero(valid, as_tuple=False).reshape(-1)
        indices_tensor = indices_tensor[valid]
        updates_tensor = updates_tensor[valid]
    else:
        positions = torch.arange(m, dtype=torch.long)

    if indices_tensor.numel() > 0:
        rows = indices_tensor.unsqueeze(1).expand(-1, d)
        reduce_updates = torch.where(
            torch.isnan(updates_tensor),
            torch.full_like(updates_tensor, float("-inf")),
            updates_tensor,
        )
        y.scatter_reduce_(0, rows, reduce_updates, reduce="amax", include_self=True)

        max_per_update = y[indices_tensor]
        matched = (updates_tensor == max_per_update) & ~torch.isnan(updates_tensor)
        candidate = torch.where(
            matched,
            positions.unsqueeze(1).expand(-1, d),
            torch.full_like(matched, m, dtype=torch.long),
        )
        argmax.scatter_reduce_(0, rows, candidate, reduce="amin", include_self=True)

    uncovered = argmax == m
    y = torch.where(uncovered, torch.zeros((), dtype=y.dtype), y)
    return y.reshape(out_shape).numpy(), argmax.reshape(out_shape).to(
        torch.int32
    ).numpy()


def scatter_max_with_argmax_golden(x, indices, updates, **kwargs):
    """Return (y, argmax) for the kernel/GEIR route."""
    return _scatter_max_with_argmax_torch(x, indices, updates)


class ScatterMaxWithArgmaxTestSpec:
    """Explicit TTK TestSpec registration for ScatterMaxWithArgmax."""

    @staticmethod
    def golden(x, indices, updates, **kwargs):
        return _scatter_max_with_argmax_torch(x, indices, updates)

    tolerance = {
        "float32": {"standard": "mix_tolerance"},
        "int32": {"standard": "binary_equal"},
    }
