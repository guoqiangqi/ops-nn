# -*- coding: utf-8 -*-
"""bn3d_training_update golden + custom input generator.

Input generator ensures consistency: sum/squqre_sum computed from x.
"""

import numpy as np

__golden__ = {"kernel": {"bn3_d_training_update": "bn3d_training_update_golden"}}
__input__ = {"kernel": {"bn3_d_training_update": "bn3_d_training_update_input_gen"}}

_FORMAT_CH_AXIS = {'NCHW': 1, 'NCDHW': 1, 'NHWC': 3, 'NDHWC': 4}


def _channel_axis(x_shape, C):
    hits = [d for d, s in enumerate(x_shape) if s == C]
    if not hits:
        raise ValueError("no channel axis: x.shape=%s C=%s" % (tuple(x_shape), C))
    if len(hits) == 1 or C == 1:
        return hits[0]
    if len(x_shape) in (4, 5):
        return 1
    raise ValueError("ambiguous channel axis: x.shape=%s C=%s hits=%s" % (tuple(x_shape), C, hits))


def _reduce_sum(x, C, ch):
    """Sum x over all axes except channel axis ch."""
    axes = tuple(i for i in range(x.ndim) if i != ch)
    return x.sum(axis=axes)


# ---- custom input generator (TTK kernel mode convention) ----
# TTK calls: generator(input_shapes, input_dtypes, **testcase_attrs)
# Must return list of numpy arrays in the same order as op inputs.

def bn3_d_training_update_input_gen(*input_arrays, **kwargs):
    """Replace sum and square_sum with values consistent with x."""
    if len(input_arrays) < 7:
        return list(input_arrays)

    x = np.asarray(input_arrays[0])
    C = input_arrays[1].shape[0]
    x_shape = x.shape

    # Channel axis from format
    fmt = kwargs.get('input_formats', None)
    if fmt is not None and len(fmt) > 0 and fmt[0] in _FORMAT_CH_AXIS:
        ch = _FORMAT_CH_AXIS[fmt[0]]
    else:
        ch = _channel_axis(x_shape, C)

    # Recompute sum and square_sum from x
    x_f32 = x.astype(np.float32)
    sum_arr = _reduce_sum(x_f32, C, ch).astype(np.float32)
    sq_arr = _reduce_sum(x_f32 * x_f32, C, ch).astype(np.float32)

    result = list(input_arrays)
    result[1] = sum_arr
    result[2] = sq_arr
    return result


# ---- golden ----
def _norm_attr(v):
    a = np.asarray(v)
    return float(a) if a.ndim == 0 else float(a.reshape(-1)[0])


def _to_f32(a):
    return np.asarray(a, dtype=np.float32)


def _cast_y(y_f32, x_dtype):
    if getattr(x_dtype, "name", "") == "bfloat16":
        import ml_dtypes
        return y_f32.astype(ml_dtypes.bfloat16)
    return y_f32.astype(x_dtype)


def bn3d_training_update_golden(x, sum, square_sum, scale, offset, mean, variance,
                                factor=0.1, epsilon=1.0e-5, **kwargs):
    x_arr = np.asarray(x)
    x_dtype = x_arr.dtype
    x_f32 = _to_f32(x_arr)
    sum_arr = _to_f32(sum)
    sq_arr = _to_f32(square_sum)
    scale_arr = _to_f32(scale)
    offset_arr = _to_f32(offset)
    mean_arr = _to_f32(mean)
    var_arr = _to_f32(variance)
    factor = _norm_attr(factor)
    epsilon = _norm_attr(epsilon)

    C = sum_arr.shape[0]
    num = x_arr.size // C
    num_rec = 1.0 / num

    batch_mean = sum_arr * num_rec
    save_variance = sq_arr * num_rec - batch_mean * batch_mean

    inv_std = 1.0 / np.sqrt(save_variance + epsilon)
    multiplier = scale_arr * inv_std
    addend = offset_arr - multiplier * batch_mean
    # Channel axis must come from the input format (same rule as the input
    # generator): the shape heuristic misdetects NHWC/NDHWC when a spatial dim
    # equals C (e.g. NHWC (2,64,64,64) C=64 → picks axis 1 instead of 3),
    # which broadcasts multiplier/addend along the wrong axis and breaks y.
    fmt = kwargs.get('input_formats', None)
    if fmt is not None and len(fmt) > 0 and fmt[0] in _FORMAT_CH_AXIS:
        ch = _FORMAT_CH_AXIS[fmt[0]]
    else:
        ch = _channel_axis(x_arr.shape, C)
    stat_shape = [1] * x_arr.ndim
    stat_shape[ch] = C
    y_f32 = x_f32 * multiplier.reshape(stat_shape) + addend.reshape(stat_shape)
    y = _cast_y(y_f32, x_dtype)

    safe_denom = float(num) - 1.0 + (1.0 if num == 1 else 0.0)
    batch_var_scaler = (0.0 if num == 1 else 1.0) * (float(num) / safe_denom)
    unbiased_batch_var = save_variance * batch_var_scaler

    mean_out = mean_arr * (1.0 - factor) + batch_mean * factor
    variance_out = var_arr * (1.0 - factor) + unbiased_batch_var * factor

    return [y, mean_out, variance_out, batch_mean, save_variance]
