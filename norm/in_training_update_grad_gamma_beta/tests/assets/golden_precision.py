#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Three-way precision TestSpec without performance-only compilation overhead."""

import numpy as np
import torch


def _as_tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    return torch.from_numpy(np.ascontiguousarray(value))


def _kernel_golden(res_gamma, res_beta, **kwargs):
    del kwargs
    gamma = torch.sum(
        _as_tensor(res_gamma).detach().cpu().to(torch.float64), dim=0, keepdim=True
    ).to(torch.float32)
    beta = torch.sum(
        _as_tensor(res_beta).detach().cpu().to(torch.float64), dim=0, keepdim=True
    ).to(torch.float32)
    return [
        np.ascontiguousarray(gamma.cpu().numpy()),
        np.ascontiguousarray(beta.cpu().numpy()),
    ]


def _torch_competitor(res_gamma, res_beta):
    return [
        torch.sum(res_gamma, dim=0, keepdim=True).to(torch.float32),
        torch.sum(res_beta, dim=0, keepdim=True).to(torch.float32),
    ]


class _TorchPrecision:
    """Public Torch composition used only as the numerical GPU reference."""

    def __init__(self, **kwargs):
        del kwargs

    def __call__(self, res_gamma, res_beta, **kwargs):
        del kwargs
        return _torch_competitor(res_gamma, res_beta)


class INTrainingUpdateGradGammaBetaPrecisionSpec:
    """CPU FP64 golden versus NPU and eager GPU public primitives."""

    def golden(res_gamma, res_beta, **kwargs):
        return _kernel_golden(res_gamma, res_beta, **kwargs)

    third_party = {"torch": _TorchPrecision}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
    }


class InTrainingUpdateGradGammaBetaTestSpec(INTrainingUpdateGradGammaBetaPrecisionSpec):
    """Direct-file entry point; directory loading is owned by golden.py."""
