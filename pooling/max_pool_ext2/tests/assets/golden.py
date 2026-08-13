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
"""max_pool_ext2 在 kernel/geir/aclnn/e2e 测试路径下的 golden 编写。

所有通路统一使用 TensorFlow tf.nn.max_pool2d 作为参考实现（与 SE 文档第7章一致）。
Kernel/GEIR 的 golden 收到 numpy.ndarray，转 tf tensor 后调 tf.nn.max_pool2d 计算，结果转回 numpy；
ACLNN/E2E 的 golden 收到 torch.Tensor 或 numpy.ndarray，先转 numpy 再转 tf tensor 计算，结果转回 numpy；
third_party 的 tf vendor 收到 tf.Tensor（框架按 vendor 自动转换），直接调 tf.nn.max_pool2d，无需转换。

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

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

__spec__ = {
    "max_pool_ext2": "MaxPoolExt2KernelSpec",
    "aclnnMaxPoolExt2": "AclnnMaxPoolExt2Spec",
    "tf.nn.max_pool2d": "TfMaxPoolExt2Spec",
}

import numpy as np

try:
    import tensorflow as tf
except ImportError:
    tf = None


# ===== TF dtype mapping (numpy → tf) =====

_DIRECT_DTYPE_MAP = {
    np.dtype(np.float32): tf.float32,
    np.dtype(np.int32): tf.int32,
    np.dtype(np.int64): tf.int64,
}

_INTERMEDIATE_DTYPE_MAP = {
    np.dtype(np.float16): (tf.float32, np.float32),
    np.dtype(np.int8): (tf.int32, np.int32),
    np.dtype(np.int16): (tf.int32, np.int32),
    np.dtype(np.uint8): (tf.int32, np.int32),
    np.dtype(np.uint16): (tf.int32, np.int32),
}

# tf dtype → intermediate tf dtype (for ThirdPartyImpl, input already tf.Tensor)
_TF_INTERMEDIATE_DTYPE_MAP = {
    tf.float16: tf.float32,
    tf.int8: tf.int32,
    tf.int16: tf.int32,
    tf.uint8: tf.int32,
    tf.uint16: tf.int32,
}


# ===== TF helpers =====

def _to_tf_tensor(x_np):
    orig_dtype = x_np.dtype

    if orig_dtype in _INTERMEDIATE_DTYPE_MAP:
        tf_dtype, np_intermediate = _INTERMEDIATE_DTYPE_MAP[orig_dtype]
        return tf.constant(x_np.astype(np_intermediate), dtype=tf_dtype), orig_dtype

    tf_dtype = _DIRECT_DTYPE_MAP.get(orig_dtype, tf.float32)
    return tf.constant(x_np, dtype=tf_dtype), orig_dtype


def _restore_dtype(y_np, orig_dtype):
    return y_np.astype(orig_dtype, copy=False)


def _apply_nan_propagation(x_tensor, y_tensor, ksize_list, strides_list, padding):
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
    nan_locations = nan_pooled > tf.constant(0.0, dtype=x_tensor.dtype)
    y_tensor = tf.where(
        nan_locations,
        tf.constant(float('nan'), dtype=x_tensor.dtype),
        y_tensor,
    )
    return y_tensor


def _compute_pool_output_dim(in_dim, ksize, stride, padding):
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
    n, h, w, c = (int(d) for d in input_shape_nhwc)
    h_out = _compute_pool_output_dim(h, ksize_nhwc[1], strides_nhwc[1], padding)
    w_out = _compute_pool_output_dim(w, ksize_nhwc[2], strides_nhwc[2], padding)
    return (n, h_out, w_out, c)


def _tf_max_pool_core(x_np, ksize, strides, padding, data_format="NHWC"):
    """Core tf-based max_pool2d computation. Takes numpy, returns numpy."""
    if tf is None:
        raise ImportError("TensorFlow is required for max_pool_ext2 golden")

    ksize_list = list(ksize) if not isinstance(ksize, list) else ksize
    strides_list = list(strides) if not isinstance(strides, list) else strides

    x_tensor, orig_dtype = _to_tf_tensor(x_np)

    orig_data_format = data_format
    if data_format == "NCHW":
        x_tensor = tf.transpose(x_tensor, [0, 2, 3, 1])
        ksize_list = [ksize_list[0], ksize_list[2], ksize_list[3], ksize_list[1]]
        strides_list = [strides_list[0], strides_list[2], strides_list[3], strides_list[1]]
        data_format = "NHWC"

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

    y_tensor = tf.nn.max_pool2d(
        input=x_tensor,
        ksize=ksize_list,
        strides=strides_list,
        padding=padding,
        data_format="NHWC",
    )

    y_tensor = _apply_nan_propagation(
        x_tensor, y_tensor, ksize_list, strides_list, padding
    )

    if orig_data_format == "NCHW":
        y_tensor = tf.transpose(y_tensor, [0, 3, 1, 2])

    y_np = y_tensor.numpy()
    return _restore_dtype(y_np, orig_dtype)


# ===== Tolerance (shared by all specs) =====

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "int8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "uint16": {"standard": "binary_equal"},
}


# ===== Spec classes =====


class MaxPoolExt2KernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray，转 tf tensor 后调 tf.nn.max_pool2d 计算。

    third_party 的 tf vendor 收到 tf.Tensor（框架按 vendor 自动转换），直接调 tf.nn.max_pool2d 做三方交叉校验。
    """

    def golden(x, *, ksize, strides, padding, data_format="NHWC", **kwargs):
        """Golden function for max_pool_ext2 (Kernel/GEIR path).

        Args:
            x: numpy.ndarray, 4D (N,H,W,C) 或 (N,C,H,W)
            ksize: ListInt, 长度4, 池化窗口大小
            strides: ListInt, 长度4, 滑动步长
            padding: str, "SAME" 或 "VALID"
            data_format: str, "NHWC" 或 "NCHW", 默认 "NHWC"
            **kwargs: 框架元信息

        Returns:
            [numpy.ndarray] — 与输入相同 dtype
        """
        x_np = x if isinstance(x, np.ndarray) else np.array(x)
        return [_tf_max_pool_core(x_np, ksize, strides, padding, data_format)]

    class ThirdPartyImpl:
        """tf vendor 三方标杆 — 收到 tf.Tensor，调 tf.nn.max_pool2d。

        __init__: dtype 决策、data_format 转换、ksize/strides 预处理、空输出检测、NaN 需求判定
        __call__: 纯计算（dtype cast → transpose → max_pool2d → NaN 传播 → 恢复）
        """

        def __init__(self, x, *, ksize, strides, padding, data_format="NHWC", **kwargs):
            data_format = data_format or "NHWC"
            self.orig_data_format = data_format
            self.padding = padding
            self.orig_dtype = x.dtype

            self.intermediate_dtype = _TF_INTERMEDIATE_DTYPE_MAP.get(x.dtype, x.dtype)
            self.need_dtype_restore = (self.intermediate_dtype != x.dtype)

            ksize_list = list(ksize) if not isinstance(ksize, list) else ksize
            strides_list = list(strides) if not isinstance(strides, list) else strides

            if data_format == "NCHW":
                ksize_list = [ksize_list[0], ksize_list[2], ksize_list[3], ksize_list[1]]
                strides_list = [strides_list[0], strides_list[2], strides_list[3], strides_list[1]]

            self.ksize_list = ksize_list
            self.strides_list = strides_list
            self.need_nan_propagation = self.intermediate_dtype in (tf.float16, tf.float32, tf.float64)

            if data_format == "NCHW":
                n, c, h, w = (int(d) for d in x.shape)
                input_shape_nhwc = (n, h, w, c)
            else:
                input_shape_nhwc = tuple(int(d) for d in x.shape)

            output_shape_nhwc = _compute_output_shape_nhwc(
                input_shape_nhwc, ksize_list, strides_list, padding
            )
            self.empty_output = (output_shape_nhwc[1] == 0 or output_shape_nhwc[2] == 0)
            if self.empty_output:
                if data_format == "NCHW":
                    self.empty_output_shape = (
                        output_shape_nhwc[0], output_shape_nhwc[3],
                        output_shape_nhwc[1], output_shape_nhwc[2],
                    )
                else:
                    self.empty_output_shape = output_shape_nhwc

        def __call__(self, x, **kwargs):
            if self.need_dtype_restore:
                x = tf.cast(x, self.intermediate_dtype)

            if self.orig_data_format == "NCHW":
                x = tf.transpose(x, [0, 2, 3, 1])

            if self.empty_output:
                result = tf.zeros(self.empty_output_shape, dtype=self.intermediate_dtype)
            else:
                y = tf.nn.max_pool2d(
                    input=x,
                    ksize=self.ksize_list,
                    strides=self.strides_list,
                    padding=self.padding,
                    data_format="NHWC",
                )
                if self.need_nan_propagation:
                    y = _apply_nan_propagation(x, y, self.ksize_list, self.strides_list, self.padding)
                result = y

            if self.need_dtype_restore:
                result = tf.cast(result, self.orig_dtype)

            if self.orig_data_format == "NCHW":
                result = tf.transpose(result, [0, 3, 1, 2])

            return [result]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = _TOLERANCE


class AclnnMaxPoolExt2Spec:
    """ACLNN 流程 — golden 收到 torch.Tensor 或 numpy.ndarray，转 numpy 后调 tf.nn.max_pool2d 计算。

    参数名与顺序遵循 aclnnMaxPoolExt2GetWorkspaceSize（不含 workspaceSize & executor）。
    """

    def golden(x, ksize, strides, padding, data_format, y, **kwargs):
        """Aclnn golden for aclnnMaxPoolExt2.

        Args:
            x: torch.Tensor 或 numpy.ndarray, 输入张量
            ksize: 池化窗口大小
            strides: 滑动步长
            padding: "SAME"/"VALID"
            data_format: "NHWC"/"NCHW"
            y: 输出张量（仅 shape/dtype 信息，不参与计算）
            **kwargs: 框架元信息

        Returns:
            [numpy.ndarray]
        """
        x_np = x if isinstance(x, np.ndarray) else np.array(x)
        ksize_list = list(ksize) if not isinstance(ksize, list) else ksize
        strides_list = list(strides) if not isinstance(strides, list) else strides
        data_format_val = data_format if data_format else "NHWC"

        return [_tf_max_pool_core(x_np, ksize_list, strides_list, padding, data_format_val)]

    third_party = {"tf": MaxPoolExt2KernelSpec.ThirdPartyImpl}
    tolerance = _TOLERANCE


class TfMaxPoolExt2Spec:
    """E2E 流程 — golden 收到 torch.Tensor 或 numpy.ndarray，转 numpy 后调 tf.nn.max_pool2d 计算。

    与 ACLNN 通路语义一致，仅函数签名不同（无 y 参数，属性用 keyword-only）。
    """

    def golden(x, *, ksize, strides, padding, data_format="NHWC", **kwargs):
        """E2E golden for tf.nn.max_pool2d.

        Args:
            x: torch.Tensor 或 numpy.ndarray, 输入张量
            ksize: ListInt, 长度4, 池化窗口大小
            strides: ListInt, 长度4, 滑动步长
            padding: str, "SAME" 或 "VALID"
            data_format: str, "NHWC" 或 "NCHW", 默认 "NHWC"
            **kwargs: 框架元信息

        Returns:
            [numpy.ndarray]
        """
        x_np = x if isinstance(x, np.ndarray) else np.array(x)

        return [_tf_max_pool_core(x_np, ksize, strides, padding, data_format)]

    third_party = {"tf": MaxPoolExt2KernelSpec.ThirdPartyImpl}
    tolerance = _TOLERANCE
