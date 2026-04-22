# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0

"""
BnTrainingReduce 算子 ST 测试期望值计算模块

使用 numpy 实现 BnTrainingReduce 的参考计算逻辑，供 ST 测试框架调用，
与设备侧实际输出进行数值对比，验证精度是否满足要求。

用法:
    在 ST 测试用例中按 format 调用对应的 calc_expect_func_xxx：
    - NCHW      -> calc_expect_func_nchw
    - NHWC      -> calc_expect_func_nhwc
    - NCDHW     -> calc_expect_func_ncdhw
    - NC1HWC0   -> calc_expect_func_nc1hwc0
    - NDC1HWC0  -> calc_expect_func_ndc1hwc0
    - ND(兜底)  -> calc_expect_func_nd

    默认的 calc_expect_func 等价于 calc_expect_func_nchw。
"""

import numpy as np

# 各 format 对应的规约轴，与设计文档及 TBE 实现保持一致
_FORMAT_REDUCE_AXIS = {
    "NCHW":     (0, 2, 3),
    "NHWC":     (0, 1, 2),
    "NCDHW":    (0, 2, 3, 4),
    "NC1HWC0":  (0, 2, 3),
    "NDC1HWC0": (0, 1, 3, 4),
}


def _get_reduce_axis(shape, format_str):
    """
    根据 format 和 shape 确定规约轴。

    Args:
        shape: 输入张量的 numpy shape (tuple)
        format_str: 数据格式字符串，如 "NCHW", "NHWC" 等

    Returns:
        规约轴 tuple，用于 np.sum 的 axis 参数
    """
    if format_str in _FORMAT_REDUCE_AXIS:
        return _FORMAT_REDUCE_AXIS[format_str]

    # ND 兜底：沿除第一个维度（通道维）外的所有维度规约，
    # 保持与 tiling.cpp 中 ND 分支逻辑一致
    ndim = len(shape)
    if ndim <= 1:
        return ()
    return tuple(range(1, ndim))


def _bn_training_reduce_np(x_np, format_str="NCHW"):
    """
    使用 numpy 计算 BnTrainingReduce 的参考结果。

    精度路径与设计文档一致：
    - 低精度输入（fp16/bf16）统一转 fp32 后再计算
    - 输出固定 fp32

    Args:
        x_np: 输入数据的 numpy 数组（任意 float 类型）
        format_str: 数据格式字符串

    Returns:
        (sum_val, square_sum_val) 两个 numpy float32 数组
    """
    # 统一转 fp32 计算，与 TBE/Ascend C 精度路径一致
    x_fp32 = x_np.astype(np.float32)

    axis = _get_reduce_axis(x_fp32.shape, format_str)

    if len(axis) == 0:
        # 标量或无规约维度
        sum_val = x_fp32.copy()
        square_sum_val = x_fp32 * x_fp32
    else:
        # keepdims=True 保证输出与输入同秩，非通道维规约为 1
        sum_val = np.sum(x_fp32, axis=axis, keepdims=True)
        square_sum_val = np.sum(x_fp32 * x_fp32, axis=axis, keepdims=True)

    return sum_val, square_sum_val


# ==============================================================================
# 各 format 的期望值计算入口函数
# 签名约定：calc_expect_func(输入..., 输出...) -> [输出期望值...]
# 这是华为 ST 测试框架 (op_test_frame) 的标准接口
# ==============================================================================

def calc_expect_func(x, sum, squareSum):
    """
    默认期望值计算函数，按 NCHW 格式处理。

    Args:
        x: 输入张量
        sum: sum 输出占位张量
        squareSum: squareSum 输出占位张量

    Returns:
        [sum期望值, squareSum期望值]
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCHW")
    return [sum_val, square_sum_val]


def calc_expect_func_nchw(x, sum, squareSum):
    """
    NCHW 格式期望值计算。
    输入 shape: (N, C, H, W)，规约轴: [0, 2, 3]
    输出 shape: (1, C, 1, 1)
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCHW")
    return [sum_val, square_sum_val]


def calc_expect_func_nhwc(x, sum, squareSum):
    """
    NHWC 格式期望值计算。
    输入 shape: (N, H, W, C)，规约轴: [0, 1, 2]
    输出 shape: (1, 1, 1, C)
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NHWC")
    return [sum_val, square_sum_val]


def calc_expect_func_ncdhw(x, sum, squareSum):
    """
    NCDHW 格式期望值计算。
    输入 shape: (N, C, D, H, W)，规约轴: [0, 2, 3, 4]
    输出 shape: (1, C, 1, 1, 1)
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NCDHW")
    return [sum_val, square_sum_val]


def calc_expect_func_nc1hwc0(x, sum, squareSum):
    """
    NC1HWC0 格式期望值计算。
    输入 shape: (N, C1, H, W, C0)，规约轴: [0, 2, 3]
    输出 shape: (1, C1, 1, 1, C0)，逻辑上等价于 C1*C0 个通道的统计值
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NC1HWC0")
    return [sum_val, square_sum_val]


def calc_expect_func_ndc1hwc0(x, sum, squareSum):
    """
    NDC1HWC0 格式期望值计算。
    输入 shape: (N, D, C1, H, W, C0)，规约轴: [0, 1, 3, 4]
    输出 shape: (1, 1, C1, 1, 1, C0)，逻辑上等价于 C1*C0 个通道的统计值
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "NDC1HWC0")
    return [sum_val, square_sum_val]


def calc_expect_func_nd(x, sum, squareSum):
    """
    ND 格式期望值计算（兜底）。
    沿除 dim0（通道维）以外的所有维度规约。
    """
    x_np = x.asnumpy()
    sum_val, square_sum_val = _bn_training_reduce_np(x_np, "ND")
    return [sum_val, square_sum_val]
