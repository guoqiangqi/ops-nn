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

"""Kernel/GEIR TestSpec using the frozen canndev TBE computation order.

The implementation mirrors LongTailInfo/8August requirment/
sigmoid_focal_loss_grad/golden/sigmoid_focal_loss_grad_golden.py
(source SHA256: c10e2a95a87e50702f73091e3f6c57d9919496975c839e6fb978907c35faf35b).
"""

import torch


__spec__ = {"sigmoid_focal_loss_grad": "SigmoidFocalLossGradTestSpec"}

_FLOAT32_MIN_NORMAL = 1.17549435e-38
_L0_TOLERANCE = {
    "float16": {"standard": "stat_rel_err", "level": "L0"},
    "float32": {"standard": "stat_rel_err", "level": "L0"},
}


def _compute(pred, target, dout, weight=None, alpha=0.25, gamma=2.0, reduction="mean"):
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"unsupported reduction: {reduction}")

    output_dtype = pred.dtype
    pred_f = pred.to(torch.float32)
    target_f = target.to(torch.float32)
    dout_f = dout.to(torch.float32)
    weight_f = weight.to(torch.float32) if weight is not None else None

    probs = torch.sigmoid(pred_f)
    probs_nadd = torch.sub(1.0, probs)
    probs_clamp = torch.clamp(probs, min=_FLOAT32_MIN_NORMAL)
    probs_nadd_clamp = torch.clamp(probs_nadd, min=_FLOAT32_MIN_NORMAL)
    probs_log = torch.log(probs_clamp)
    probs_nlog = torch.log(probs_nadd_clamp)

    pow_y = torch.exp((gamma + 1.0) * probs_nlog)
    dpos_front = torch.mul(-alpha, pow_y)
    pow_v = torch.exp(gamma * probs_nlog)
    dpos_back = torch.mul(pow_v, probs_log)
    dpos_back = torch.mul(dpos_back, probs)
    dpos_back = torch.mul(dpos_back, gamma * alpha)
    dpos = torch.add(dpos_front, dpos_back)

    pow_n = torch.exp(gamma * probs_log)
    dneg_front = torch.mul(pow_n, probs_nadd)
    dneg_front = torch.mul(dneg_front, probs_nlog)
    dneg_front = torch.mul(dneg_front, gamma * (alpha - 1.0))
    pow_q = torch.exp((gamma + 1.0) * probs_log)
    dneg_back = torch.mul(1.0 - alpha, pow_q)
    dneg = torch.add(dneg_front, dneg_back)

    target_nadd = torch.sub(1.0, target_f)
    grad_front = torch.mul(dpos, target_nadd)
    grad_back = torch.mul(dneg, target_f)
    result = torch.add(grad_front, grad_back)
    if weight_f is not None:
        result = torch.mul(result, weight_f)
    result = torch.mul(result, dout_f)
    if reduction == "mean":
        result = torch.mul(result, 1.0 / pred_f.numel())
    return result.to(output_dtype)


def sigmoid_focal_loss_grad_golden(
    pred,
    target,
    dout,
    weight=None,
    alpha=0.25,
    gamma=2.0,
    reduction="mean",
    **kwargs,
):
    del kwargs
    pred_t = torch.from_numpy(pred)
    target_t = torch.from_numpy(target)
    dout_t = torch.from_numpy(dout)
    weight_t = torch.from_numpy(weight) if weight is not None else None
    return [
        _compute(pred_t, target_t, dout_t, weight_t, alpha, gamma, reduction)
        .cpu()
        .numpy()
    ]


class SigmoidFocalLossGradTestSpec:
    golden = staticmethod(sigmoid_focal_loss_grad_golden)
    tolerance = _L0_TOLERANCE
