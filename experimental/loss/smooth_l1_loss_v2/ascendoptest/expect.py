#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except Exception:
    _bf16 = None


def _to_float32(x):
    if _bf16 is not None and x.dtype == _bf16:
        return x.astype(np.float32)
    return x.astype(np.float32, copy=False)


def smooth_l1_loss_v2_expect(predict, label, sigma=1.0, reduction="mean"):
    predict_f = _to_float32(predict)
    label_f = _to_float32(label)

    diff = predict_f - label_f
    abs_diff = np.abs(diff)
    sigma_val = float(sigma)

    loss = np.where(
        abs_diff < sigma_val,
        0.5 * diff * diff / sigma_val,
        abs_diff - 0.5 * sigma_val,
    )

    reduction = str(reduction).lower()
    if reduction == "none":
        out = loss.astype(predict.dtype, copy=False)
        return [out]
    if reduction == "sum":
        out = np.array([np.sum(loss, dtype=np.float32)], dtype=np.float32)
        out = out.astype(predict.dtype, copy=False)
        return [out]
    if reduction == "mean":
        out = np.array([np.mean(loss, dtype=np.float32)], dtype=np.float32)
        out = out.astype(predict.dtype, copy=False)
        return [out]

    raise ValueError(f"Unsupported reduction: {reduction}")
