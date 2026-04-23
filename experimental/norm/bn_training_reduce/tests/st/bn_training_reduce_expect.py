# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0

import numpy as np

_FORMAT_REDUCE_AXIS = {
    "NCHW": (0, 2, 3),
    "NHWC": (0, 1, 2),
    "NCDHW": (0, 2, 3, 4),
    "NC1HWC0": (0, 2, 3),
    "NDC1HWC0": (0, 1, 3, 4),
}

def _to_numpy(x):
    if hasattr(x, "asnumpy"):
        return x.asnumpy()
    if isinstance(x, dict):
        if "value" in x:
            return np.array(x["value"])
        if "data" in x:
            return np.array(x["data"])
        raise TypeError(f"Unsupported dict input keys: {list(x.keys())}")
    return np.array(x)

def _get_reduce_axis(shape, format_str):
    if format_str in _FORMAT_REDUCE_AXIS:
        return _FORMAT_REDUCE_AXIS[format_str]
    ndim = len(shape)
    if ndim <= 1:
        return ()
    return tuple(range(1, ndim))

def _bn_training_reduce_np(x_np, format_str="NCHW"):
    x_fp32 = x_np.astype(np.float32)
    axis = _get_reduce_axis(x_fp32.shape, format_str)

    if len(axis) == 0:
        sum_val = x_fp32.copy()
        square_sum_val = x_fp32 * x_fp32
    elif format_str == "ND":
        sum_val = np.sum(x_fp32, axis=axis, keepdims=False)
        square_sum_val = np.sum(x_fp32 * x_fp32, axis=axis, keepdims=False)
    else:
        sum_val = np.sum(x_fp32, axis=axis, keepdims=True)
        square_sum_val = np.sum(x_fp32 * x_fp32, axis=axis, keepdims=True)

    return sum_val.astype(np.float32), square_sum_val.astype(np.float32)

def calc_expect_func(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCHW")
    return [sum_val, square_sum_val]

def calc_expect_func_nchw(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCHW")
    return [sum_val, square_sum_val]

def calc_expect_func_nhwc(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NHWC")
    return [sum_val, square_sum_val]

def calc_expect_func_ncdhw(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCDHW")
    return [sum_val, square_sum_val]

def calc_expect_func_nc1hwc0(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NC1HWC0")
    return [sum_val, square_sum_val]

def calc_expect_func_ndc1hwc0(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NDC1HWC0")
    return [sum_val, square_sum_val]

def calc_expect_func_nd(x, sum, squareSum):
    x_np = _to_numpy(x)
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "ND")
    return [sum_val, square_sum_val]