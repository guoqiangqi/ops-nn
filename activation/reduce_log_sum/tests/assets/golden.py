#!/usr/bin/env python3
"""Golden function for ReduceLogSum using __golden__ dict (standard TTK plugin format)."""
import numpy as np

def reduce_log_sum_golden(x, axes_arr, *, keep_dims=False, **kwargs):
    """Golden: log(sum(x, axes))

    EMPTY_R: if any reduce axis has size 0, sum over empty set yields identity=0,
    skip vlog per DESIGN.md §11.2.
    """
    axes = [int(a) for a in axes_arr.flat]

    # Check for empty R axes
    has_empty_r = any(x.shape[a] == 0 for a in axes)
    if has_empty_r:
        # sum over empty set = 0 (identity), skip log
        out_shape = list(x.shape)
        if keep_dims:
            for a in axes:
                out_shape[a] = 1
        else:
            for a in sorted(axes, reverse=True):
                del out_shape[a]
        return [np.zeros(out_shape, dtype=x.dtype)]

    x64 = x.astype(np.float64)
    reduced = np.sum(x64, axis=tuple(axes), keepdims=keep_dims)
    result = np.log(np.maximum(reduced, 1e-30))
    return [result.astype(x.dtype)]

__golden__ = {
    "kernel": {"reduce_log_sum": "reduce_log_sum_golden"}
}
