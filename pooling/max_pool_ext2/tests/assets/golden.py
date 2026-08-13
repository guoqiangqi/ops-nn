#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the License).
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""max_pool_ext2 golden — 使用 TensorFlow tf.nn.max_pool2d 作为参考实现。

与 MDE 文档"精度对齐方案"章节一致：
  - 对比基准: TensorFlow CPU 实现（tf.nn.max_pool2d）
  - NaN 不传播: TF CPU 默认 propagate_nans=false，与 kernel C++ > 运算符行为一致
  - Inf 正常比较: C++ 比较运算符对 Inf 行为一致

dtype 中间类型转换（参考 max_pool_ext2 golden 修复记录）:
  - int8/int16/uint8/uint16 → int32: tf.nn.max_pool2d 对这些 dtype 在某些
    ksize 组合下支持不完整，使用更宽的中间类型不改变 max 结果
  - float16 → float32: 大 kernel 下计算更稳定
  - 计算完成后恢复原始 dtype

NCHW 格式处理:
  - TensorFlow CPU 不支持 data_format="NCHW"，需转置为 NHWC 计算
  - 同步调整 ksize/strides 维度顺序（NCHW→NHWC: [0,2,3,1] 重排）
  - 计算完成后将结果转回 NCHW

VALID 模式空输出处理:
  - ksize > 输入维度时 VALID 模式输出维度为 0
  - tf.nn.max_pool2d 在 CPU 上对空输出抛 InvalidArgumentError
  - 预计算输出 shape，若空间维度为 0 则直接返回 np.zeros
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

__golden__ = {
    "kernel": {"max_pool_ext2": "max_pool_ext2_golden"},
}

# ===== dtype mapping (numpy → tf) =====

# 直接支持的 dtype（无需中间类型转换）
_DIRECT_DTYPE_MAP = {
    np.dtype(np.float32): tf.float32,
    np.dtype(np.int32): tf.int32,
    np.dtype(np.int64): tf.int64,
}

# 需要中间类型转换的 dtype: (tf_dtype, np_intermediate_dtype)
_INTERMEDIATE_DTYPE_MAP = {
    np.dtype(np.float16): (tf.float32, np.float32),
    np.dtype(np.int8): (tf.int32, np.int32),
    np.dtype(np.int16): (tf.int32, np.int32),
    np.dtype(np.uint8): (tf.int32, np.int32),
    np.dtype(np.uint16): (tf.int32, np.int32),
}


# ===== helpers =====

def _to_tf_tensor(x_np):
    """将 numpy ndarray 转为 tf.constant，必要时做中间 dtype 转换。

    Returns:
        (tf.Tensor, np.dtype): 转换后的 tensor 和原始 numpy dtype
    """
    orig_dtype = x_np.dtype

    if orig_dtype in _INTERMEDIATE_DTYPE_MAP:
        tf_dtype, np_intermediate = _INTERMEDIATE_DTYPE_MAP[orig_dtype]
        return tf.constant(x_np.astype(np_intermediate), dtype=tf_dtype), orig_dtype

    tf_dtype = _DIRECT_DTYPE_MAP.get(orig_dtype, tf.float32)
    return tf.constant(x_np, dtype=tf_dtype), orig_dtype


def _compute_pool_output_dim(in_dim, ksize, stride, padding):
    """计算单个空间维度的输出大小。"""
    if padding == "VALID":
        effective = in_dim - ksize + 1
        if effective <= 0:
            return 0
        return (effective + stride - 1) // stride
    elif padding == "SAME":
        return (in_dim + stride - 1) // stride
    else:
        raise ValueError(f"Unsupported padding mode: {padding}")


def _compute_output_shape_nhwc(input_shape_nhwc, ksize_nhwc, strides_nhwc, padding):
    """计算 NHWC 格式的输出 shape。"""
    n, h, w, c = (int(d) for d in input_shape_nhwc)
    h_out = _compute_pool_output_dim(h, ksize_nhwc[1], strides_nhwc[1], padding)
    w_out = _compute_pool_output_dim(w, ksize_nhwc[2], strides_nhwc[2], padding)
    return (n, h_out, w_out, c)


# ===== golden function =====

def max_pool_ext2_golden(x, *, ksize, strides, padding, data_format="NHWC", **kwargs):
    '''Golden function for max_pool_ext2.

    使用 TensorFlow tf.nn.max_pool2d 作为参考实现（与 MDE 文档精度对齐方案一致）。

    All the parameters (names and order) follow @max_pool_ext2_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: numpy.ndarray, 4D input tensor (N, C, H, W) or (N, H, W, C)
        ksize: ListInt, length 4, pooling window size
        strides: ListInt, length 4, sliding stride
        padding: str, "SAME" or "VALID"
        data_format: str, "NHWC" or "NCHW", default "NHWC"
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (numpy.ndarray), same dtype as input
    '''
    if tf is None:
        raise ImportError("TensorFlow is required for max_pool_ext2 golden")

    # numpy 仅用于入参接收
    x_np = x if isinstance(x, np.ndarray) else np.array(x)
    assert x_np.ndim == 4, f"Input must be 4D, got {x_np.ndim}D"

    # 规范化参数为 list
    ksize_list = list(ksize) if not isinstance(ksize, list) else ksize
    strides_list = list(strides) if not isinstance(strides, list) else strides
    data_format = data_format or "NHWC"

    # numpy → tf tensor（含中间 dtype 转换）
    x_tensor, orig_dtype = _to_tf_tensor(x_np)

    # NCHW → NHWC（TF CPU 不支持 NCHW）
    orig_data_format = data_format
    if data_format == "NCHW":
        x_tensor = tf.transpose(x_tensor, [0, 2, 3, 1])
        ksize_list = [ksize_list[0], ksize_list[2], ksize_list[3], ksize_list[1]]
        strides_list = [strides_list[0], strides_list[2], strides_list[3], strides_list[1]]
        data_format = "NHWC"

    # 预检查空输出（VALID 模式 ksize > 输入时 TF 会抛异常）
    output_shape_nhwc = _compute_output_shape_nhwc(
        x_tensor.shape, ksize_list, strides_list, padding
    )
    if output_shape_nhwc[1] == 0 or output_shape_nhwc[2] == 0:
        if orig_data_format == "NCHW":
            output_shape = (
                output_shape_nhwc[0], output_shape_nhwc[3],
                output_shape_nhwc[1], output_shape_nhwc[2],
            )
        else:
            output_shape = output_shape_nhwc
        return np.zeros(output_shape, dtype=x_np.dtype)

    # 核心计算: tf.nn.max_pool2d（TF CPU 默认 NaN 不传播，与 kernel 行为一致）
    y_tensor = tf.nn.max_pool2d(
        input=x_tensor,
        ksize=ksize_list,
        strides=strides_list,
        padding=padding,
        data_format="NHWC",
    )

    # NHWC → NCHW（恢复原始格式）
    if orig_data_format == "NCHW":
        y_tensor = tf.transpose(y_tensor, [0, 3, 1, 2])

    # tf tensor → numpy，恢复原始 dtype
    y_np = y_tensor.numpy()
    return y_np.astype(orig_dtype, copy=False)
