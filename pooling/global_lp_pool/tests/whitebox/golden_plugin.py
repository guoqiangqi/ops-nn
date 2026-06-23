#!/usr/bin/env python3
"""Golden function for GlobalLpPool using __golden__ dict (standard TTK plugin format).

y = (sum(|x|^p along spatial dims))^(1/p), keepdims=True.
"""
import numpy as np


def global_lp_pool_golden(x, p=2.0, **kwargs):
    """
    Golden for GlobalLpPool: y = (sum(|x|^p))^(1/p) along spatial dims.

    Input:
      x — 4D (N,C,H,W) or 5D (N,C,D0,D1,D2), dtype float32/float16/bfloat16
    Attr:
      p — float, default 2.0
    Output:
      y — same dtype as x, 4D (N,C,1,1) or 5D (N,C,1,1,1)
    """
    rank = len(x.shape)
    if rank == 4:
        axes = (2, 3)
    elif rank == 5:
        axes = (2, 3, 4)
    else:
        raise ValueError(f"Expected 4D or 5D input, got {rank}D")

    # Handle empty spatial dims: sum over empty set = 0, skip power ops
    for a in axes:
        if x.shape[a] == 0:
            out_shape = list(x.shape)
            out_shape[2] = 1
            out_shape[3] = 1
            if rank == 5:
                out_shape[4] = 1
            return [np.zeros(tuple(out_shape), dtype=x.dtype)]

    # Internal fp32 computation: |x|^p
    x_fp32 = np.abs(x.astype(np.float32))

    if abs(p - 1.0) < 1e-6:
        powered = x_fp32
    elif abs(p - 2.0) < 1e-6:
        powered = x_fp32 * x_fp32
    elif abs(p - 3.0) < 1e-6:
        powered = x_fp32 * x_fp32 * x_fp32
    else:
        # General case: |x|^p = exp(p * log(max(|x|, epsilon)))
        powered = np.exp(p * np.log(np.maximum(x_fp32, 1e-38)))

    reduced = np.sum(powered, axis=axes, keepdims=True)

    # (1/p) root
    if abs(p - 1.0) < 1e-6:
        result_fp32 = reduced
    elif abs(p - 2.0) < 1e-6:
        result_fp32 = np.sqrt(reduced)
    elif abs(p - 3.0) < 1e-6:
        result_fp32 = np.cbrt(reduced)
    else:
        result_fp32 = np.power(reduced, 1.0 / p)

    return [result_fp32.astype(x.dtype)]


__golden__ = {
    "kernel": {"global_lp_pool": "global_lp_pool_golden"}
}
