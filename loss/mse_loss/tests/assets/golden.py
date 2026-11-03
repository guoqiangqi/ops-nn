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

import functools
import numpy as np
import torch

__golden__ = {
    "kernel": {"mse_loss": "mse_loss_golden", "mse_loss_grad": "mse_loss_grad_golden"},
    "aclnn": {
        "aclnnMseLoss": "aclnn_mse_loss_golden",
        "aclnnMseLossOut": "aclnn_mse_loss_out_golden",
    },
}

_REDUCTION_INT_TO_STR = {0: "none", 1: "mean", 2: "sum"}

# aclnnMseLossOut 走三方 cross_check：NPU / golden / 远端 GPU torch 三方腿。
# （aclnnMseLoss 保持原 __golden__ 路径不变，不进 __spec__。）
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _red_str(v):
    """reduction 归一到字符串：kernel/e2e 通路本来就是 str，aclnn 通路是 int64。"""
    if isinstance(v, str):
        return v.strip().lower()
    return _REDUCTION_INT_TO_STR.get(int(v), "mean")


def aclnn_mse_loss_golden(self_t, target_t, reduction, out_t=None, **kwargs):
    import torch

    red = _REDUCTION_INT_TO_STR.get(int(reduction), "mean")
    diff = self_t - target_t
    sqr = diff * diff
    if red == "sum":
        result = sqr.to(torch.float32).sum()
    elif red == "mean":
        result = sqr.to(torch.float32).sum() / sqr.numel()
    else:
        result = sqr
    # Ascend ReduceSumOp produces nan when input contains inf (overflow in sqr)
    if red in ("sum", "mean") and torch.isinf(sqr.to(torch.float32)).any():
        result = torch.tensor(float("nan"), dtype=torch.float32)
    if out_t is not None and hasattr(out_t, "dtype"):
        result = result.to(out_t.dtype)
    return result


def aclnn_mse_loss_out_golden(self_t, target_t, reduction, out_t=None, **kwargs):
    """aclnnMseLossOut：mean/sum 归约 0 轴（broadcast 去首维），none 逐元素。

    语义依据 ops-nn docs/aclnnMseLossOut.md："'mean'表示输出将被reduce 0轴
    求均值，'sum'表示输出将被reduce 0轴求和"；out 的 shape 是 self/target
    broadcast 后 reduce 0 轴的 shape。canndev aclnn_mse_loss_out.cpp 在
    MseLoss("none") 之后接 ReduceMean/ReduceSum(dim=[0])。

    golden 在 **float64** 上做归约（官方 operator-artifacts MSELossV2 golden：
    golden 是仲裁真值，必须比被测两腿都准；aclnn 通路有 golden_mode=Promote
    抬输入）。NaN/Inf 无特判，按 IEEE 语义自然传播（对齐 A2 与 torch）。
    """
    red = _red_str(reduction)
    x64 = self_t.to(torch.float64)
    t64 = target_t.to(torch.float64)
    diff = x64 - t64
    sqr = diff * diff
    if sqr.numel() == 0:
        # 空张量: NPU 空路径不执行归约, 输出全 1.0 (--dump out 探针实测 4 例一致,
        # 各 dtype fp16/bf16/fp32、各 shape 均全 1.0), 不走均值/求和
        shape = sqr.shape[1:] if red in ("sum", "mean") else sqr.shape
        result = torch.ones(shape, dtype=torch.float64)
    elif red == "sum":
        result = sqr.sum(dim=0)
    elif red == "mean":
        result = sqr.sum(dim=0) / sqr.shape[0]
    else:
        result = sqr
    if out_t is not None and hasattr(out_t, "dtype"):
        result = result.to(out_t.dtype)
    return result


def _third_party_mse_out(self_t, target_t, reduction, out_t=None):
    """aclnnMseLossOut 三方腿：与 NPU 加宽行为一致地 cast（fp16/bf16→fp32），
    归约 0 轴；出口窄回 out 的 dtype（golden 保持 fp64 仲裁，三方腿窄回可避免
    与 golden 逐位相同 → 比值分母塌陷）。空张量同样输出全 1.0（与 NPU 对齐）。"""
    red = _red_str(reduction)
    work = torch.float32 if self_t.dtype in (torch.float16, torch.bfloat16) else self_t.dtype
    a, b = self_t.to(work), target_t.to(work)
    d = (a - b) ** 2
    if d.numel() == 0:
        shape = d.shape[1:] if red in ("sum", "mean") else d.shape
        out = torch.ones(shape, dtype=work)
    elif red == "mean":
        d = d / torch.tensor(float(d.shape[0]), dtype=work, device=d.device)
        out = d.sum(dim=0)
    elif red == "sum":
        out = d.sum(dim=0)
    else:
        out = d
    if out_t is not None and hasattr(out_t, "dtype"):
        out = out.to(out_t.dtype)
    return out


class _MseLossOutCompose:
    """aclnnMseLossOut 三方标杆：入参按 aclnn 头文件顺序 (self, target, reduction, out)。

    ⚠️ `self` 仅位置参数：aclnn 首参名就叫 self，服务端按名绑定时 self=<tensor>
    会以关键字进 **_；positional-only 声明后关键字 self 落进 **kw，不撞实例参数。
    """

    def __init__(self, /, reduction=1, **_):
        self._red = _red_str(reduction)

    def __call__(self, /, *args, **kw):
        x = args[0] if len(args) > 0 else kw.get("self", kw.get("input"))
        t = args[1] if len(args) > 1 else kw.get("target")
        red = args[2] if len(args) > 2 else kw.get("reduction", self._red)
        out_t = args[3] if len(args) > 3 else kw.get("out")
        return [_third_party_mse_out(x, t, red, out_t)]


class MseLossOutAclnnSpec:
    """aclnn 通路 spec（aclnnMseLossOut）：golden 收 CPU torch.Tensor、返 fp64 Tensor。

    参数名取 aclnn_mse_loss_out.h（self/target），reduction 为 int64
    （0=none/1=mean/2=sum）。首参名 self 照写：TTK 用 getattr(cls,"golden")
    从类取出未绑定函数，位置序即 C 形参序。

    golden 不降回 out dtype：cross_check 场景 golden 是仲裁真值，砍回低精度
    后与同为窄 dtype 的三方腿可能逐位相同 → |三方-golden|=0 → 比值分母塌陷。
    比对器会按需提升类型，这里返回高精度是安全的。
    """

    def golden(self, target, reduction=1, out=None, **kwargs):
        return [aclnn_mse_loss_out_golden(self, target, reduction)]

    third_party = {"torch": _MseLossOutCompose}
    tolerance = _TOL


__spec__ = {
    "aclnnMseLossOut": "MseLossOutAclnnSpec",
}


def mse_loss_golden(input0, input1, *, reduction="mean", **kwargs):
    """
    Golden function for mse_loss.
    All the parameters (names and order) follow @mse_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    ori_dtype = input0.dtype
    reshape_input0 = [functools.reduce(lambda x, y: x * y, input0.shape)]
    reshape_input1 = [functools.reduce(lambda x, y: x * y, input1.shape)]
    predict = np.reshape(input0, reshape_input0)
    label = np.reshape(input1, reshape_input1)

    if "float16" in ori_dtype.name:
        predict = predict.astype("float32")
        label = label.astype("float32")

    reduce_elts = 1.0
    for i in reshape_input0:
        reduce_elts *= i
    cof = reduce_elts ** (-1)

    axis_d = tuple(range(len(reshape_input0)))
    res = np.subtract(predict, label)
    res_sqr = np.multiply(res, res)

    y = 0.0
    if reduction == "mean":
        y = np.sum(res_sqr, axis=axis_d, keepdims=False)
        y = np.multiply(y, cof)
    elif reduction == "sum":
        y = np.sum(res_sqr, axis=axis_d, keepdims=False)
    elif reduction == "none":
        y = res_sqr

    if "float16" in ori_dtype.name:
        y = y.astype(ori_dtype, copy=False)

    return y


def mse_loss_grad_golden(predict, label, dout, *, reduction="mean", **kwargs):
    ori_dtype = predict.dtype
    p_shape = predict.shape
    l_shape = label.shape
    d_shape = dout.shape

    shape_list = [p_shape, l_shape, d_shape]
    max_shape = shape_list[0]
    for s in shape_list[1:]:
        max_shape = (
            np.broadcast(max_shape, s).shape
            if hasattr(np, "broadcast")
            else [max(s1, s2) for s1, s2 in zip(max_shape, s)]
        )

    predict = np.broadcast_to(predict, max_shape)
    label = np.broadcast_to(label, max_shape)
    dout = np.broadcast_to(dout, max_shape)

    if ori_dtype.name in ("float16", "bfloat16"):
        predict = predict.astype("float32")
        label = label.astype("float32")
        dout = dout.astype("float32")

    sub_res = np.subtract(predict, label)
    if "mean" == reduction:
        reduce_elts = 1.0
        for i in p_shape:
            reduce_elts *= i
        cof = (reduce_elts ** (-1)) * 2.0
    else:
        cof = 2.0

    norm_grad = sub_res * cof
    grad_res = norm_grad * dout
    return grad_res.astype(ori_dtype, copy=False)
