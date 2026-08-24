# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Independent TTK golden for SigmoidFocalLoss."""

import numpy as np


__spec__ = {"sigmoid_focal_loss": "SigmoidFocalLossTestSpec"}


def _as_numpy(value):
    """Convert tensor inputs without changing bfloat16 bit patterns."""
    try:
        import torch

        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().contiguous()
            if value.dtype == torch.bfloat16:
                import ml_dtypes

                return value.view(torch.int16).numpy().view(ml_dtypes.bfloat16)
            return value.numpy()
    except ImportError:
        pass
    return np.asarray(value)


def sigmoid_focal_loss_golden(
    pred,
    target,
    weight=None,
    gamma=2.0,
    alpha=0.25,
    reduction="mean",
    **kwargs,
):
    """Compute focal loss in fp32 and cast the sole output to pred dtype."""
    reduction = kwargs.get("reductionOptional", reduction)
    gamma = float(np.asarray(gamma).item())
    alpha = float(np.asarray(alpha).item())
    reduction = str(np.asarray(reduction).item())

    pred_input = _as_numpy(pred)
    pred_fp32 = pred_input.astype(np.float32)
    target_fp32 = _as_numpy(target).astype(np.float32)
    weight_fp32 = (
        np.ones_like(pred_fp32, dtype=np.float32)
        if weight is None
        else _as_numpy(weight).astype(np.float32)
    )

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        prob = np.empty_like(pred_fp32, dtype=np.float32)
        nonnegative = pred_fp32 >= 0
        prob[nonnegative] = 1.0 / (1.0 + np.exp(-pred_fp32[nonnegative]))
        exp_pred = np.exp(pred_fp32[~nonnegative])
        prob[~nonnegative] = exp_pred / (1.0 + exp_pred)

        fp32_min = np.float32(1.17549435e-38)
        prob_pos = np.maximum(prob, fp32_min)
        prob_neg = np.maximum(1.0 - prob, fp32_min)
        bce = -target_fp32 * np.log(prob_pos) - (1.0 - target_fp32) * np.log(prob_neg)
        pt = (1.0 - prob) * target_fp32 + prob * (1.0 - target_fp32)
        pt_safe = np.maximum(pt, fp32_min)
        alpha_factor = alpha * target_fp32 + (1.0 - alpha) * (1.0 - target_fp32)
        loss = bce * alpha_factor * np.power(pt_safe, gamma) * weight_fp32

    if reduction == "mean":
        result = np.mean(loss, dtype=np.float32)
    elif reduction == "sum":
        result = np.sum(loss, dtype=np.float32)
    elif reduction == "none":
        result = loss
    else:
        raise ValueError(f"unsupported reduction: {reduction}")
    return np.asarray(result, dtype=pred_input.dtype)


class SigmoidFocalLossTestSpec:
    """TTK kernel-path TestSpec."""

    @staticmethod
    def golden(
        pred, target, weight=None, gamma=2.0, alpha=0.25, reduction="mean", **kwargs
    ):
        return [
            sigmoid_focal_loss_golden(
                pred, target, weight, gamma, alpha, reduction, **kwargs
            )
        ]

    tolerance = {
        "float16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
    }
