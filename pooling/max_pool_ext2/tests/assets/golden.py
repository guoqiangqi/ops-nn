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
"""
Golden 脚本 for max_pool_ext2 算子。

使用 TensorFlow tf.nn.max_pool2d 作为参考实现（与 SE 文档第7章一致）。
兼容 TensorFlow MaxPoolV2，仅支持 SAME/VALID 两种 padding 模式。
NaN 处理采用 propagate_nans=true 语义（NaN 参与比较时被选为最大值）。
TensorFlow CPU 默认 propagate_nans=false（NaN 被忽略），需手动补全 NaN 传播逻辑。

修复记录（TTK 回调 v1）：
- P1: 修复 NCHW 格式不支持问题（18条 GOLDEN_FAILURE）
  TensorFlow CPU 版本 tf.nn.max_pool2d 不支持 data_format="NCHW"，
  修复方案：NCHW 输入先转置为 NHWC，调整 ksize/strides 维度顺序，
  以 NHWC 格式计算后再将结果转回 NCHW。
- P2: 修复部分 dtype 在特定 ksize/shape 组合下 golden 计算异常（9条 GOLDEN_FAILURE）
  int8/int16/uint8/uint16 转换为 int32 中间类型计算（tf.nn.max_pool2d 对这些 dtype
  在某些 ksize 组合下支持不完整），float16 转换为 float32 中间类型计算
  （大 kernel 下 NaN 传播逻辑更稳定），计算完成后恢复原始 dtype。
  max_pool 是取最大值操作，使用更宽的中间类型不会改变结果。

修复记录（TTK 回调 v2）：
- P1: 修复大 ksize NCHW 格式空输出场景（6条 GOLDEN_FAILURE）
  shape=(184,73,8,181), ksize=[1,1,15,17], strides=[1,1,2,3], NCHW, VALID：
  ksize[H]=15 > input_H=8，VALID 模式输出 H=0。
  tf.nn.max_pool2d 在 CPU 上对空输出抛出 InvalidArgumentError
  ("Computed output size would be negative")。
  修复方案：预计算输出 shape，若空间维度为 0 则直接返回 np.zeros，跳过 TensorFlow 调用。
- P2: 修复极小 shape + 大 strides 空输出场景（3条 GOLDEN_FAILURE）
  shape=(1,1,1,1), ksize=[1,1,5,1], strides=[1,1,1,63], NCHW, VALID：
  ksize[H]=5 > input_H=1，VALID 模式输出 H=0。同 P1 修复方案。
"""

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None

__golden__ = {
    "kernel": {"max_pool_ext2": "max_pool_ext2_golden"},
    "aclnn": {"aclnnMaxPoolExt2": "aclnn_max_pool_ext2_golden"},
}

# numpy dtype -> TensorFlow dtype 直接映射表
# 仅保留 tf.nn.max_pool2d 在 CPU 上稳定支持的 dtype
_DIRECT_DTYPE_MAP = {
    np.dtype(np.float32): tf.float32,
    np.dtype(np.int32): tf.int32,
    np.dtype(np.int64): tf.int64,
}

# 需要使用中间类型计算的 dtype 映射
# (orig numpy dtype) -> (intermediate tf dtype, intermediate numpy dtype)
# int8/int16/uint8/uint16 -> int32（值域完全在 int32 范围内，max_pool 取最大值不改变结果）
# float16 -> float32（无损转换，max_pool 取最大值不改变结果，且 NaN 传播更稳定）
_INTERMEDIATE_DTYPE_MAP = {
    np.dtype(np.float16): (tf.float32, np.float32),
    np.dtype(np.int8): (tf.int32, np.int32),
    np.dtype(np.int16): (tf.int32, np.int32),
    np.dtype(np.uint8): (tf.int32, np.int32),
    np.dtype(np.uint16): (tf.int32, np.int32),
}


def _to_tf_tensor(x_np):
    """
    将 numpy 数组转换为 TensorFlow tensor。

    对于 tf.nn.max_pool2d 在 CPU 上支持不完整的 dtype（int8/int16/uint8/uint16/float16），
    使用更宽的中间类型（int32/float32）进行计算，避免特定 ksize/shape 组合下的异常。
    """
    orig_dtype = x_np.dtype

    if orig_dtype in _INTERMEDIATE_DTYPE_MAP:
        tf_dtype, np_intermediate = _INTERMEDIATE_DTYPE_MAP[orig_dtype]
        return tf.constant(x_np.astype(np_intermediate), dtype=tf_dtype), orig_dtype

    tf_dtype = _DIRECT_DTYPE_MAP.get(orig_dtype, tf.float32)
    return tf.constant(x_np, dtype=tf_dtype), orig_dtype


def _restore_dtype(y_np, orig_dtype):
    """将结果恢复为原始 dtype。"""
    return y_np.astype(orig_dtype, copy=False)


def _apply_nan_propagation(x_tensor, y_tensor, ksize_list, strides_list, padding):
    """
    实现 propagate_nans=true 语义：如果池化窗口内存在 NaN，则输出为 NaN。

    TensorFlow CPU 默认 propagate_nans=false（忽略 NaN），需要手动补全：
    1. 对 isnan(x) 做 max_pool，得到窗口内是否含 NaN 的 mask
    2. 将含 NaN 的输出位置设为 NaN

    注意：调用方已将 data_format 统一为 NHWC，此函数始终以 NHWC 格式计算。
    x_tensor 的 dtype 可能为 float32（float16 转换而来或原始 float32）。
    """
    # 仅浮点类型需要处理 NaN
    if x_tensor.dtype not in (tf.float16, tf.float32, tf.float64):
        return y_tensor

    nan_mask = tf.cast(tf.math.is_nan(x_tensor), x_tensor.dtype)
    nan_pooled = tf.nn.max_pool2d(
        input=nan_mask,
        ksize=ksize_list,
        strides=strides_list,
        padding=padding,
        data_format="NHWC",
    )
    # nan_pooled > 0 表示窗口内存在 NaN
    nan_locations = nan_pooled > tf.constant(0.0, dtype=x_tensor.dtype)
    # 将含 NaN 的位置设为 NaN
    y_tensor = tf.where(
        nan_locations,
        tf.constant(float("nan"), dtype=x_tensor.dtype),
        y_tensor,
    )
    return y_tensor


def _compute_pool_output_dim(in_dim, ksize, stride, padding):
    """
    计算池化后的单一空间维度输出大小。

    Args:
        in_dim: 输入维度大小
        ksize: 池化窗口大小
        stride: 步长
        padding: "SAME" 或 "VALID"

    Returns:
        输出维度大小（>= 0），若 VALID 模式下 ksize > input 则返回 0
    """
    if padding == "VALID":
        # VALID: out = ceil((in_dim - ksize + 1) / stride)
        effective = in_dim - ksize + 1
        if effective <= 0:
            return 0
        return (effective + stride - 1) // stride
    elif padding == "SAME":
        # SAME: out = ceil(in_dim / stride)
        return (in_dim + stride - 1) // stride
    else:
        raise ValueError(f"Unsupported padding mode: {padding}")


def _compute_output_shape_nhwc(input_shape_nhwc, ksize_nhwc, strides_nhwc, padding):
    """
    计算 NHWC 格式的 max_pool2d 输出 shape。

    用于预检查输出是否为空（H_out=0 或 W_out=0），
    避免 tf.nn.max_pool2d 在 CPU 上对空输出抛出 InvalidArgumentError。

    Args:
        input_shape_nhwc: NHWC 格式输入 shape (N, H, W, C)
        ksize_nhwc: NHWC 格式 ksize [N, H, W, C]
        strides_nhwc: NHWC 格式 strides [N, H, W, C]
        padding: "SAME" 或 "VALID"

    Returns:
        NHWC 格式输出 shape tuple (N, H_out, W_out, C)
    """
    n, h, w, c = (int(d) for d in input_shape_nhwc)
    h_out = _compute_pool_output_dim(h, ksize_nhwc[1], strides_nhwc[1], padding)
    w_out = _compute_pool_output_dim(w, ksize_nhwc[2], strides_nhwc[2], padding)
    return (n, h_out, w_out, c)


def max_pool_ext2_golden(x, *, ksize, strides, padding, data_format="NHWC", **kwargs):
    """
    Golden function for max_pool_ext2.
    All the parameters (names and order) follow SE doc prototype definition without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        x: 输入张量, 4D (N, H, W, C) 或 (N, C, H, W)
        ksize: ListInt, 长度4, 池化窗口大小
        strides: ListInt, 长度4, 滑动步长
        padding: str, "SAME" 或 "VALID"
        data_format: str, "NHWC" 或 "NCHW", 默认 "NHWC"
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (numpy.ndarray), 与输入相同 dtype
    """
    if tf is None:
        raise ImportError("TensorFlow is required for max_pool_ext2 golden function")

    x_np = x if isinstance(x, np.ndarray) else np.array(x)

    # 确保 ksize/strides 为 list
    ksize_list = list(ksize) if not isinstance(ksize, list) else ksize
    strides_list = list(strides) if not isinstance(strides, list) else strides

    x_tensor, orig_dtype = _to_tf_tensor(x_np)

    # P1 修复：TensorFlow CPU 不支持 NCHW 格式的 max_pool2d
    # 当 data_format="NCHW" 时，转换为 NHWC 计算，最后转回 NCHW
    orig_data_format = data_format
    if data_format == "NCHW":
        # NCHW -> NHWC: (N, C, H, W) -> (N, H, W, C)
        x_tensor = tf.transpose(x_tensor, [0, 2, 3, 1])
        # ksize/strides: [N, C, H, W] -> [N, H, W, C]
        ksize_list = [ksize_list[0], ksize_list[2], ksize_list[3], ksize_list[1]]
        strides_list = [
            strides_list[0],
            strides_list[2],
            strides_list[3],
            strides_list[1],
        ]
        data_format = "NHWC"

    # P1/P2 修复（TTK 回调 v2）：预检查输出 shape，处理空输出场景
    # 当 ksize > input 且 VALID 模式时，输出空间维度（H/W）可能为 0
    # tf.nn.max_pool2d 在 CPU 上对空输出抛出 InvalidArgumentError
    # ("Computed output size would be negative")，需手动返回空数组
    output_shape_nhwc = _compute_output_shape_nhwc(
        x_tensor.shape, ksize_list, strides_list, padding
    )
    if output_shape_nhwc[1] == 0 or output_shape_nhwc[2] == 0:
        # 输出 H 或 W 维度为 0，直接返回空数组（max_pool 对空输入无实际计算）
        if orig_data_format == "NCHW":
            # NHWC -> NCHW: (N, H, W, C) -> (N, C, H, W)
            output_shape = (
                output_shape_nhwc[0],
                output_shape_nhwc[3],
                output_shape_nhwc[1],
                output_shape_nhwc[2],
            )
        else:
            output_shape = output_shape_nhwc
        return np.zeros(output_shape, dtype=x_np.dtype)

    # 调用 TensorFlow tf.nn.max_pool2d 计算 max pooling（统一以 NHWC 格式计算）
    y_tensor = tf.nn.max_pool2d(
        input=x_tensor,
        ksize=ksize_list,
        strides=strides_list,
        padding=padding,
        data_format="NHWC",
    )

    # 补全 propagate_nans=true 语义（SE 文档第5.4节要求 NaN 被选为最大值）
    y_tensor = _apply_nan_propagation(
        x_tensor, y_tensor, ksize_list, strides_list, padding
    )

    # 如果原始格式是 NCHW，将结果从 NHWC 转回 NCHW
    if orig_data_format == "NCHW":
        # NHWC -> NCHW: (N, H, W, C) -> (N, C, H, W)
        y_tensor = tf.transpose(y_tensor, [0, 3, 1, 2])

    y_np = y_tensor.numpy()
    return _restore_dtype(y_np, orig_dtype)


def aclnn_max_pool_ext2_golden(x, ksize, strides, padding, data_format, y, **kwargs):
    """
    Aclnn golden for aclnnMaxPoolExt2.
    All the parameters (name & order) follow aclnnMaxPoolExt2GetWorkspaceSize
    without workspaceSize & executor.
    When all dtypes are natively supported by torch, Tensors are torch.Tensor.
    Conversely, when not, Tensors are numpy.ndarray.

    Args:
        x: 输入张量
        ksize: 池化窗口大小
        strides: 滑动步长
        padding: 填充模式 "SAME"/"VALID"
        data_format: 数据格式 "NHWC"/"NCHW"
        y: 输出张量（仅用于 shape/dtype 信息，不参与计算）
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensor (numpy.ndarray)
    """
    ksize_list = list(ksize) if not isinstance(ksize, list) else ksize
    strides_list = list(strides) if not isinstance(strides, list) else strides

    return max_pool_ext2_golden(
        x,
        ksize=ksize_list,
        strides=strides_list,
        padding=padding,
        data_format=data_format if data_format else "NHWC",
    )
