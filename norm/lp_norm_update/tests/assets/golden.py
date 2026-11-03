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
"""LpNormUpdate golden reference.

y = max(x^(1/p), eps_eff)

The operator computes only the root step: x is the LpNormReduce output.
Kernel and GEIR share the same operator name, so one spec covers both.
"""

import importlib

import numpy as np

__spec__ = {
    "lp_norm_update": "LpNormUpdateTestSpec",
    "LpNormUpdate": "LpNormUpdateTestSpec",
}

P_POS_INF = 2147483647
P_NEG_INF = -2147483648
FP16_EPS_THRESHOLD = 1e-7


def _eps_eff(dtype, epsilon):
    if dtype == "float16" and float(epsilon) <= FP16_EPS_THRESHOLD:
        return 0.0 if float(epsilon) == 0.0 else FP16_EPS_THRESHOLD
    return float(epsilon)


def _torch_reference(x, p, epsilon, torch):
    """Independent torch composition of the README formula."""
    calc = x.to(torch.float32) if x.dtype in (torch.float16, torch.bfloat16) else x
    eps_eff = _eps_eff(str(x.dtype).replace("torch.", ""), epsilon)
    std_no = torch.tensor(eps_eff, dtype=calc.dtype, device=calc.device)

    if p in (0, 1, P_POS_INF, P_NEG_INF):
        return torch.max(calc, std_no)
    clamped = torch.clamp(calc, min=0.0)
    if p == 2:
        return torch.max(torch.sqrt(clamped), std_no)
    return torch.max(torch.pow(clamped, 1.0 / float(p)), std_no)


def lp_norm_update_golden(x, p, epsilon):
    """LpNormUpdate golden: y = max(x^(1/p), eps_eff).

    Args:
        x: input tensor (numpy array or torch tensor), theoretically non-negative
        p: norm order (int), any integer or +/-inf (INT_MAX/INT_MIN)
        epsilon: numerical stability constant (float >= 0)

    Returns:
        y: output tensor, same shape and dtype as x
    """
    torch = importlib.import_module("torch")
    if isinstance(x, np.ndarray):
        x_torch = torch.from_numpy(x)
    else:
        x_torch = x

    y = _torch_reference(x_torch, int(p), epsilon, torch).to(x_torch.dtype)
    return y.numpy() if isinstance(x, np.ndarray) else y


class TorchLpNormUpdate:
    """Native Torch reference used by cross_check/third_party."""

    def __init__(self, *, p=2, epsilon=1e-12, **kwargs):
        self.p = int(p)
        self.epsilon = float(epsilon)

    def __call__(self, x, **kwargs):
        # Dynamic import: a literal ``import torch`` here makes TTK's worker
        # preload import torch inside a forkserver child, which segfaults in
        # this environment. The remote third_party server imports torch itself.
        torch = importlib.import_module("torch")
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        return [_torch_reference(x, self.p, self.epsilon, torch).to(x.dtype)]


class LpNormUpdateTestSpec:
    """CPU NumPy/Torch reference for the operator README formula."""

    @staticmethod
    def golden(x, p=2, epsilon=1e-12, **kwargs):
        return [lp_norm_update_golden(x, p, epsilon)]

    third_party = {"torch": TorchLpNormUpdate}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
