#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import numpy as np

__golden__ = {"kernel": {"softplus_grad": "softplus_grad_golden"}}

# 通路交付情况
# 已注册: kernel + GEIR(复用 kernel spec) + TensorFlow E2E（api_name 精确键
# tf.raw_ops.SoftplusGrad，见文件末尾 SoftplusGradTensorFlowSpec）。
# TensorFlow E2E: framework/softplus_grad_tf_plugin.cpp 已注册 OriginOpType "SoftplusGrad"，
# tf 通路三方腿取 _SoftplusGradTfCompose。
# 未在 __spec__ 中注册:
# aclnn: 未交付——op_host 以 aclnn_exclude 注册，仓内无 aclnnSoftplusGrad 实现。
# torch E2E / ONNX / 融合 pass: 均未交付。

_TOL_KERNEL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _to_numpy_array(value):
    """Convert a NumPy or framework tensor to an independent host array."""
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        import torch

        tensor = value.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            from ml_dtypes import bfloat16

            return tensor.view(torch.int16).numpy().view(dtype=bfloat16).copy()
        return np.array(tensor.numpy(), copy=True)
    if hasattr(value, "numpy"):
        return np.array(value.numpy(), copy=True)
    return np.array(value, copy=True)



def _broadcast_shape_compat(s1, s2):
    """NumPy 1.20+ broadcast_shapes 的兼容实现（支持 1.19 等旧版本）"""
    if hasattr(np, 'broadcast_shapes'):
        return np.broadcast_shapes(s1, s2)
    if s1 == s2:
        return s1
    nd1, nd2 = len(s1), len(s2)
    nd = max(nd1, nd2)
    s1_p = (1,) * (nd - nd1) + tuple(s1)
    s2_p = (1,) * (nd - nd2) + tuple(s2)
    return tuple(d1 if d1 != 1 else d2 for d1, d2 in zip(s1_p, s2_p))

def _promote_reference_array(array):
    """Promote floating inputs to float64 for the reference computation.

    float64 的指数域覆盖全部合法输入值域：exp(-features) 在 float32/bfloat16 下于
    features ∈ (-103.28, -88.73] 窗口溢出为 inf 使参考饱和为 0，而数学定义值是该
    dtype 可表示的 denormal；提升到 float64 后中间量不溢出，denormal 真值经最终
    cast 保留，设备实现的共同溢出可被测试区分。
    """
    return array.astype(np.float64) if array.dtype.kind == "f" else array


def softplus_grad_golden(gradients, features, **kwargs):
    """Golden function for softplus_grad (TensorFlow competitor, float64 promoted).

    All the parameters (names and order) follow @softplus_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Formula: backprops = gradients * sigmoid(features)

    参考由竞品 TensorFlow raw_ops.SoftplusGrad 计算：本算子声明的 NumPy 风格广播
    由参考侧先物化（broadcast_to 到输出 shape）再交给 TF，逐元素语义与广播后计算
    一致；计算精度提升到 float64 避免中间溢出（见 _promote_reference_array）。

    Args:
        gradients: Input gradient tensor (numpy.ndarray)
        features: Input features tensor (numpy.ndarray)
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (backprops)
    """
    import tensorflow as tf

    g_np = _to_numpy_array(gradients)
    x_np = _to_numpy_array(features)
    out_shape = _broadcast_shape_compat(g_np.shape, x_np.shape)
    g64 = _promote_reference_array(np.broadcast_to(g_np, out_shape))
    x64 = _promote_reference_array(np.broadcast_to(x_np, out_shape))
    out = tf.raw_ops.SoftplusGrad(gradients=g64, features=x64)
    # TF eager 张量经 np.asarray 得到只读视图；TTK 归一化（溢出语义）会原地写 golden，
    # 必须返回可写副本（astype copy=False 在 dtype 相同时会透传只读数组）
    result = np.array(out, copy=True)
    return result.astype(g_np.dtype, copy=False)


class _SoftplusGradTfCompose:
    """tf 通路三方腿：直接调用 TF 竞品算子（**kwargs 吞掉上下文参数）。

    TF raw_ops.SoftplusGrad 要求两输入同 shape；本算子声明的广播场景先物化再计算。
    """

    def __call__(self, gradients, features, **kwargs):
        import tensorflow as tf

        g = np.asarray(gradients)
        x = np.asarray(features)
        out_shape = _broadcast_shape_compat(g.shape, x.shape)
        return [
            tf.raw_ops.SoftplusGrad(
                gradients=np.broadcast_to(g, out_shape),
                features=np.broadcast_to(x, out_shape),
            )
        ]


class _SoftplusGradTorchCompose:
    """torch 通路三方腿：按公式用 torch 基础算子组合（torch.sigmoid 为数值稳定实现）。"""

    def __call__(self, gradients, features, **kwargs):
        import torch

        g = (
            gradients
            if isinstance(gradients, torch.Tensor)
            else torch.as_tensor(np.asarray(gradients))
        )
        x = (
            features
            if isinstance(features, torch.Tensor)
            else torch.as_tensor(np.asarray(features))
        )
        g = g.to(torch.float32)
        x = x.to(torch.float32)
        return [g * torch.sigmoid(x)]


class SoftplusGradKernelSpec:
    @staticmethod
    def golden(gradients, features, **kwargs):
        return [softplus_grad_golden(gradients, features, **kwargs)]

    # dict 顺序 = 优先级: 直接竞品 TF 优先（README 声明对齐 TensorFlow
    # raw_ops.SoftplusGrad；framework/softplus_grad_tf_plugin.cpp 注册
    # OriginOpType "SoftplusGrad"），torch 组合腿供无 TF 环境对标。
    third_party = {"tf": _SoftplusGradTfCompose, "torch": _SoftplusGradTorchCompose}
    tolerance = _TOL_KERNEL


class SoftplusGradTensorFlowSpec:
    """TensorFlow E2E spec：按 CSV api_name（tf.raw_ops.SoftplusGrad）精确键匹配注册。

    TF raw_ops.SoftplusGrad 要求两输入同 shape，广播 shape 用例在 TF 图构造阶段
    即被接口域拒绝；本 spec 仅在同 shape 域内提供 golden、third_party 与容差锚。
    """

    @staticmethod
    def golden(gradients, features, **kwargs):
        return [softplus_grad_golden(gradients, features, **kwargs)]

    third_party = {"tf": _SoftplusGradTfCompose}
    tolerance = _TOL_KERNEL


__spec__ = {
    "softplus_grad": "SoftplusGradKernelSpec",
    "tf.raw_ops.SoftplusGrad": "SoftplusGradTensorFlowSpec",
}
