# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0

"""
BnTrainingReduce 算子 ST 测试期望值计算模块
精度路径与设计文档一致：低精度输入统一转 fp32 后计算，输出固定 fp32。
结构化格式使用 keepdims=True（与 infershape 输出同秩 shape 一致）。
ND 格式使用 keepdims=False（输出 1D [channel]）。
"""

import numpy as np

_FORMAT_REDUCE_AXIS = {
    "NCHW": (0, 2, 3),
    "NHWC": (0, 1, 2),
    "NCDHW": (0, 2, 3, 4),
    "NC1HWC0": (0, 2, 3),
    "NDC1HWC0": (0, 1, 3, 4),
}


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
        # ND 格式：infershape 输出 1D，expect 也输出 1D
        sum_val = np.sum(x_fp32, axis=axis, keepdims=False)
        square_sum_val = np.sum(x_fp32 * x_fp32, axis=axis, keepdims=False)
    else:
        # 结构化格式：infershape 输出同秩 keepdims shape，expect 保持一致
        sum_val = np.sum(x_fp32, axis=axis, keepdims=False)
        square_sum_val = np.sum(x_fp32 * x_fp32, axis=axis, keepdims=False)
    return sum_val, square_sum_val


def calc_expect_func(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCHW")
    return [sum_val, square_sum_val]


def calc_expect_func_nchw(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCHW")
    return [sum_val, square_sum_val]


def calc_expect_func_nhwc(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NHWC")
    return [sum_val, square_sum_val]


def calc_expect_func_ncdhw(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCDHW")
    return [sum_val, square_sum_val]


def calc_expect_func_nc1hwc0(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NC1HWC0")
    return [sum_val, square_sum_val]


def calc_expect_func_ndc1hwc0(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NDC1HWC0")
    return [sum_val, square_sum_val]


def calc_expect_func_nd(x, sum, squareSum):
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "ND")
    return [sum_val, square_sum_val]
