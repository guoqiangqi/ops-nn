#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None


def _to_float32(x):
    """Convert input to float32 for computation."""
    if _bf16 is not None and x.dtype == _bf16:
        return x.astype(np.float32)
    return x.astype(np.float32, copy=False)


def smooth_l1_loss_grad_v2_expect(predict, label, dout, sigma=1.0, reduction="mean"):
    """
    Expect function for SmoothL1LossGradV2.
    Computes the gradient of Smooth L1 Loss with respect to predict.

    Args:
        predict: numpy array, predictions
        label: numpy array, ground truth labels
        dout: numpy array, upstream gradient (shape depends on reduction)
        sigma: float, smoothing parameter
        reduction: str, "none", "sum", or "mean"

    Returns:
        list of numpy array(s): gradient with same shape as predict
    """
    # Convert all inputs to float32 for accurate computation
    predict_f = _to_float32(predict)
    label_f = _to_float32(label)
    dout_f = _to_float32(dout)

    sigma_val = float(sigma)

    diff = predict_f - label_f
    abs_diff = np.abs(diff)

    # Gradient of Smooth L1 Loss w.r.t predict (without dout)
    # formula: if |x| < sigma -> x / sigma, else sign(x)
    grad_base = np.where(abs_diff < sigma_val, diff / sigma_val, np.sign(diff))

    # Multiply by upstream gradient dout (broadcast if needed)
    grad = grad_base * dout_f

    # Apply reduction scaling (if any)
    if reduction == "mean":
        # For mean reduction, the forward loss is averaged over all elements,
        # so the gradient should be divided by N.
        N = predict_f.size
        grad = grad / N
    elif reduction == "sum":
        # For sum reduction, no extra scaling (dout already contains the scaling)
        pass
    elif reduction == "none":
        pass
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")

    # Convert back to original dtype (note: bfloat16 requires ml_dtypes)
    grad = grad.astype(predict.dtype, copy=False)
    return [grad]