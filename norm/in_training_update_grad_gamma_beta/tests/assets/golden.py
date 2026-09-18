#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK golden and third-party reference for INTrainingUpdateGradGammaBeta."""

import numpy as np
import torch


def _compute(res_gamma, res_beta):
    """Compute both axis-zero sums accurately, then apply float32 output semantics."""
    gamma = res_gamma.to(torch.float64)
    beta = res_beta.to(torch.float64)
    return [
        gamma.sum(dim=0, keepdim=True).to(torch.float32),
        beta.sum(dim=0, keepdim=True).to(torch.float32),
    ]


class _TorchReference:
    """Independent framework implementation using the public operator formula."""

    def __init__(self, **_):
        pass

    def __call__(self, res_gamma, res_beta, **_):
        # float64 accumulation keeps the reference numerically valid on the
        # adversarial domains from customize_inputs (exact +/-FLT_MAX
        # cancellation columns), where a float32 direct sum would produce
        # Inf/NaN instead of the true 0.0.
        return [
            res_gamma.to(torch.float64).sum(dim=0, keepdim=True).to(torch.float32),
            res_beta.to(torch.float64).sum(dim=0, keepdim=True).to(torch.float32),
        ]


class InTrainingUpdateGradGammaBetaSpec:
    @staticmethod
    def golden(res_gamma, res_beta, **_):
        outputs = _compute(
            torch.from_numpy(np.ascontiguousarray(res_gamma)),
            torch.from_numpy(np.ascontiguousarray(res_beta)),
        )
        return [output.numpy() for output in outputs]

    @staticmethod
    def customize_inputs(res_gamma, res_beta, **kwargs):
        testcase_name = kwargs.get("testcase_name", "")
        if testcase_name.endswith("extreme_cancellation"):
            max_value = np.finfo(np.float32).max
            gamma = np.empty_like(res_gamma)
            beta = np.empty_like(res_beta)
            gamma[0].fill(max_value)
            gamma[1].fill(-max_value)
            gamma[2].fill(1.0)
            gamma[3].fill(0.0)
            beta[0].fill(max_value)
            beta[1].fill(max_value)
            beta[2].fill(-max_value)
            beta[3].fill(-max_value)
            return gamma, beta
        if testcase_name.endswith("extreme_overflow"):
            max_value = np.finfo(np.float32).max
            gamma = np.full_like(res_gamma, max_value)
            beta = np.full_like(res_beta, -max_value)
            return gamma, beta
        if testcase_name.endswith("extreme_nonfinite"):
            max_value = np.finfo(np.float32).max
            gamma = np.zeros_like(res_gamma)
            beta = np.zeros_like(res_beta)
            gamma_rows = gamma.reshape(gamma.shape[0], -1)
            beta_rows = beta.reshape(beta.shape[0], -1)
            gamma_rows[:, 0] = [np.nan, 1.0, 2.0, 3.0]
            gamma_rows[:, 1] = [np.inf, 1.0, -2.0, 3.0]
            gamma_rows[:, 2] = [-np.inf, 1.0, -2.0, 3.0]
            gamma_rows[:, 3] = [np.inf, -np.inf, 0.0, 0.0]
            gamma_rows[:, 4] = [max_value, -max_value, 1.0, 0.0]
            gamma_rows[:, 5] = [max_value, max_value, 0.0, 0.0]
            gamma_rows[:, 6] = [-max_value, -max_value, 0.0, 0.0]
            gamma_rows[:, 7] = [1.0, -1.0, 0.0, 0.0]
            beta_rows[:, 0] = [np.inf, -np.inf, 1.0, 0.0]
            beta_rows[:, 1] = [np.nan, 0.0, 0.0, 0.0]
            beta_rows[:, 2] = [np.inf, 0.0, 0.0, 0.0]
            beta_rows[:, 3] = [-np.inf, 0.0, 0.0, 0.0]
            beta_rows[:, 4] = [max_value, -max_value, -1.0, 0.0]
            beta_rows[:, 5] = [max_value, max_value, -max_value, -max_value]
            beta_rows[:, 6] = [0.0, 0.0, 0.0, 0.0]
            beta_rows[:, 7] = [1.0, 2.0, 3.0, 4.0]
            return gamma, beta
        return res_gamma, res_beta

    third_party = {"torch": _TorchReference}
    tolerance = {
        "float32": {"standard": "stat_rel_err", "threshold": 1.0e-4},
    }


def in_training_update_grad_gamma_beta_golden(res_gamma, res_beta, **kwargs):
    return tuple(
        InTrainingUpdateGradGammaBetaSpec.golden(
            res_gamma,
            res_beta,
            **kwargs,
        )
    )


__spec__ = {
    "in_training_update_grad_gamma_beta": "InTrainingUpdateGradGammaBetaSpec",
}
__golden__ = {
    "kernel": {
        "in_training_update_grad_gamma_beta": "in_training_update_grad_gamma_beta_golden",
    }
}
