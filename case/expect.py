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


def _normalize_reduction(reduction):
    if isinstance(reduction, (int, np.integer)):
        reduction_map = {
            0: "none",
            1: "mean",
            2: "sum",
        }
        if int(reduction) not in reduction_map:
            raise ValueError(f"Unsupported reduction: {reduction}")
        return reduction_map[int(reduction)]

    reduction = str(reduction).lower()
    reduction_alias = {
        "n": "none",
        "m": "mean",
        "s": "sum",
    }
    return reduction_alias.get(reduction, reduction)


def smooth_l1_loss_v2_expect(predict, label, reduction=1, beta=1.0):
    predict_f = _to_float32(predict)
    label_f = _to_float32(label)

    # Backward compatible with the old positional order: (predict, label, sigma, reduction_str).
    if isinstance(beta, str):
        sigma_val = float(reduction)
        reduction = beta
    else:
        sigma_val = float(beta)

    diff = predict_f - label_f
    abs_diff = np.abs(diff)

    loss = np.where(
        abs_diff < sigma_val,
        0.5 * diff * diff / sigma_val,
        abs_diff - 0.5 * sigma_val,
    )

    reduction = _normalize_reduction(reduction)
    if reduction == "none":
        out = loss.astype(predict.dtype, copy=False)
        return [out]
    if reduction == "sum":
        # Keep reduction semantics aligned with kernel: sequential float32 accumulation.
        acc = np.float32(0.0)
        flat = loss.reshape(-1)
        for i in range(flat.size):
            acc = np.float32(acc + np.float32(flat[i]))
        out = np.array([acc], dtype=np.float32)
        out = out.astype(predict.dtype, copy=False)
        return [out]
    if reduction == "mean":
        acc = np.float32(0.0)
        flat = loss.reshape(-1)
        for i in range(flat.size):
            acc = np.float32(acc + np.float32(flat[i]))
        if flat.size == 0:
            mean_val = np.float32(np.nan)
        else:
            mean_val = np.float32(acc / np.float32(flat.size))
        out = np.array([mean_val], dtype=np.float32)
        out = out.astype(predict.dtype, copy=False)
        return [out]

    raise ValueError(f"Unsupported reduction: {reduction}")
