#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""BNTrainingReduce Golden 候选：candidate pending_user_confirmation。

Kernel/GEIR 使用 numpy，ACLNN 使用 Torch；用户确认后方可供回归采用。

当前 *_def.cpp/Proto 没有 Attr，输出顺序为 sum、square_sum，shape 均为 [C]。
数学语义沿用 docs/aclnnBatchNormReduce.md：归约非通道轴的 x 与 x*x。
Golden 主计算真实调用 tf.nn.sufficient_statistics(..., shift=None,
keepdims=False)，取返回值的 sum/sumsq；TensorFlow 缺失时明确失败，不回退。
provider 独立使用真实 torch.sum/torch.mul，直接保留 provider Tensor 设备。
FP16/BF16 先提升 FP32，防止平方溢出；FP64 参考输入始终保持 FP64，不依赖模式标签。
"""

import numpy as np
import torch

__spec__ = {
    "bn_training_reduce": "BNTrainingReduceTestSpec",
    "aclnnBatchNormReduce": "AclnnBatchNormReduceTestSpec",
}


def _first(value):
    while isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    return value


def _input_format(metadata):
    # TTK 的 input_formats 对应当前实际数组；provider 已恢复逻辑布局。
    # format 保留既有脚本直调方式，不把它作为 OpDef Attr 注册。
    for key in ("input_formats", "format", "input_ori_formats"):
        value = _first(metadata.get(key))
        if value is not None:
            return str(value).upper().removeprefix("FORMAT_")
    return "NCHW"


def _reduce_axes(x, metadata, *, aclnn=False):
    fmt = _input_format(metadata)
    rank = x.ndim
    if aclnn:
        if fmt != "NCHW" or rank != 4:
            raise ValueError("aclnnBatchNormReduce requires NCHW rank 4")
        channel_axis = 1
    elif fmt == "NCHW" and 2 <= rank <= 4:
        channel_axis = 1
    elif fmt == "NHWC" and rank == 4:
        channel_axis = 3
    elif fmt == "NCDHW" and rank == 5:
        channel_axis = 1
    else:
        raise ValueError(
            f"unsupported format/rank: {fmt}/{rank}; expected NCHW rank 2-4, "
            "NHWC rank 4 or NCDHW rank 5"
        )
    return tuple(axis for axis in range(rank) if axis != channel_axis)


def _torch_compute(x, axes):
    """两个 Torch provider 共用核心，不越过 numpy/CPU 边界。"""
    # aclnnBatchNormReduce 的两个输出均为 FP32；低精度先加宽再平方。
    # 只提升低精度，不能抵消框架对 FP32 -> FP64 的 Promote。
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.to(torch.float32)
    return [torch.sum(x, dim=axes), torch.sum(torch.mul(x, x), dim=axes)]


def _tensorflow_compute(x, axes):
    """真实完整竞品 API；numpy 仅作容器和低精度边界转换。"""
    import tensorflow as tf

    if str(x.dtype) in ("float16", "bfloat16"):
        x = x.astype(np.float32)
    statistics = tf.nn.sufficient_statistics(
        tf.convert_to_tensor(np.ascontiguousarray(x)),
        axes=list(axes),
        shift=None,
        keepdims=False,
    )
    return [statistics[1].numpy(), statistics[2].numpy()]


def _check_dtype(dtype, *, reference=False):
    allowed = {"float16", "bfloat16", "float32"}
    # FP64 仅为高精度参考输入，不扩展实际设备/provider 的 dtype 支持。
    if reference:
        allowed.add("float64")
    name = str(dtype).removeprefix("torch.")
    if name not in allowed:
        raise TypeError(f"unsupported input dtype: {dtype}")


def bn_training_reduce_golden(x, **kwargs):
    """Kernel/GEIR：只绑定输入 x；布局取元信息，参考精度取实际输入 dtype。"""
    if not isinstance(x, np.ndarray):
        raise TypeError("Kernel/GEIR golden expects numpy.ndarray x")
    _check_dtype(x.dtype, reference=True)
    axes = _reduce_axes(x, kwargs)
    # output_dtypes 可能仍为设备 FP32；不能据此窄化已提升的参考计算。
    return _tensorflow_compute(x, axes)


class TorchBNTrainingReduce:
    """远端 provider 直接执行 Torch 核心，不调用 Golden wrapper。"""

    def __init__(self, **kwargs):
        self._metadata = kwargs

    def __call__(self, x, **kwargs):
        if not isinstance(x, torch.Tensor):
            raise TypeError("torch provider expects Tensor x")
        metadata = {**self._metadata, **kwargs}
        _check_dtype(x.dtype)
        return _torch_compute(x, _reduce_axes(x, metadata))


def _aclnn_compute(x, sum, squareSum, metadata, *, golden):
    if not isinstance(x, torch.Tensor):
        raise TypeError("ACLNN golden/provider expects Tensor x")
    _check_dtype(x.dtype, reference=golden)
    axes = _reduce_axes(x, metadata, aclnn=True)
    outputs = (sum, squareSum)
    for name, out in zip(("sum", "squareSum"), outputs):
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"ACLNN output {name} must be a Tensor")
        if tuple(out.shape) != (x.shape[1],) or out.device != x.device:
            raise ValueError(f"ACLNN output {name} must have shape [C] on x.device")
        allowed = (torch.float32, torch.float64) if golden else (torch.float32,)
        if out.dtype not in allowed:
            raise TypeError(f"ACLNN output {name} has unsupported dtype {out.dtype}")
    if golden:
        # ACLNN Golden 才做 Torch -> TF -> Torch 容器适配；provider 不经 CPU/numpy。
        reference_x = x.detach()
        if reference_x.dtype in (torch.float16, torch.bfloat16):
            reference_x = reference_x.to(torch.float32)
        arrays = _tensorflow_compute(reference_x.cpu().numpy(), axes)
        results = [
            torch.from_numpy(np.ascontiguousarray(array)).to(device=x.device)
            for array in arrays
        ]
    else:
        results = _torch_compute(x, axes)
    # 参考 dtype 与设备输出缓冲区可能不同；直接返回参考，避免 copy_ 隐式窄化。
    # 同 dtype 时仍按真实 ACLNN 的输出参数契约写回并返回原缓冲区。
    if golden and any(
        out.dtype != result.dtype for out, result in zip(outputs, results)
    ):
        return results
    for out, result in zip(outputs, results):
        out.copy_(result)
    return list(outputs)


class TorchAclnnBatchNormReduce:
    def __init__(self, **kwargs):
        self._metadata = kwargs

    def __call__(self, x, sum, squareSum, **kwargs):
        return _aclnn_compute(
            x, sum, squareSum, {**self._metadata, **kwargs}, golden=False
        )


class BNTrainingReduceTestSpec:
    @staticmethod
    def golden(x, **kwargs):
        return bn_training_reduce_golden(x, **kwargs)

    third_party = {"torch": TorchBNTrainingReduce}
    # 按输出 dtype 配置；两个输出都是 FP32，与输入 dtype 无关。
    tolerance = {"float32": {"standard": "cross_check", "level": "L1"}}


class AclnnBatchNormReduceTestSpec:
    @staticmethod
    def golden(x, sum, squareSum, **kwargs):
        # 与实际 GetWorkspaceSize 的 x,sum,squareSum 顺序和命名一致。
        return _aclnn_compute(x, sum, squareSum, kwargs, golden=True)

    third_party = {"torch": TorchAclnnBatchNormReduce}
    tolerance = {"float32": {"standard": "cross_check", "level": "L1"}}
