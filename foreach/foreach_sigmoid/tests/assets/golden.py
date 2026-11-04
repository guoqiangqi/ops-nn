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

"""TTK golden for foreach_sigmoid: 竞品 torch._foreach_sigmoid。

读法: 命名参数 x 为张量列表, 直接迭代(同 add_list/div/a_cos)。
bf16/fp16 升 fp32 计算、输出 cast 回原 dtype(与内核 ComputeSigmoid 的 float 中间精度一致)。
sigmoid 定义域为全体实数, 值域 (0, 1), 无非法输入分支。"""

import inspect as _kf_inspect

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _KF_BF16
except ImportError:
    _KF_BF16 = None

try:
    import ml_dtypes

    _BF16 = ml_dtypes.bfloat16
except ImportError:
    _BF16 = None


def _to_fp32(a):
    a = np.asarray(a)
    if a.dtype.kind == "V" and _BF16 is not None:
        a = a.view(_BF16)
    # dtype 已匹配时复用原缓冲: 大张量(单份 GB 级)无谓复制会把进程推向 OOM。
    # 下游 torch 算子均非原地, 不会改写输入, 故复用安全。
    # Promote 后的 float64 是高精度真值, **不能砍回 fp32**: 砍了就与三方腿(fp32)
    # 逐位相等, cross_check 三比值分母被夹到精度标准的 err, 有量纲的 RMSE 比值
    # 随输出量级放大而假红。
    if a.dtype == np.float64:
        return a
    if _BF16 is not None and a.dtype == _BF16:
        return a.astype(np.float32)
    return a.astype(np.float32, copy=False)


def _narrow(r, tgt):
    if tgt == "bfloat16":
        return r.astype(_BF16) if _BF16 is not None else r
    return r.astype(tgt)


def _flatten_dtypes(output_dtypes):
    if output_dtypes and isinstance(output_dtypes[0], (list, tuple)):
        return list(output_dtypes[0])
    return list(output_dtypes or [])


def _golden_foreach_sigmoid(x, **kwargs):
    output_dtypes = _flatten_dtypes(kwargs.get("output_dtypes"))
    tensors = [torch.from_numpy(_to_fp32(a)) for a in x]
    outs = torch._foreach_sigmoid(tensors)
    results = []
    for i, t in enumerate(outs):
        r = t.numpy()
        tgt = output_dtypes[i] if i < len(output_dtypes) else "float32"
        results.append(_narrow(r, tgt))
    return results


__golden__ = {
    "kernel": {"foreach_sigmoid": "_golden_foreach_sigmoid"},
    "aclnn": {"aclnnForeachSigmoid": "_aclnn_foreach_sigmoid_golden"},
}

# ----------------------------------------------------------------------------
# TTK spec 注册: golden + third_party(竞品在设备侧跑, 供 cross_check 比对)。
# ----------------------------------------------------------------------------
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _tp_bf16_carrier(a):
    """bf16 用 ml_dtypes 承载, torch 不认其 void 载体, 按位 view 回 bf16(同宽无损)。
    这是**载体还原**, 不是精度干预。"""
    a = np.asarray(a)
    if a.dtype.kind == "V" and _BF16 is not None:
        a = a.view(_BF16)
    if _BF16 is not None and a.dtype == _BF16:
        return torch.from_numpy(a.astype(np.float32)).to(torch.bfloat16)
    return torch.from_numpy(a)


def _tp_list(xs):
    """third_party 入参(TensorList): 只做**载体还原**, 不在此干预精度。

    ⚠️ 不能复用 golden 侧的 _to_fp32: 它会把 bf16/fp16 抬成 fp32, 使三方腿与走
    Promote 的 golden 逐位相等 —— 双标杆塌成单标杆, 三比值分母被夹到精度标准的
    err, 有量纲的 RMSE 比值随输出量级线性放大而假红。计算精度统一由下方
    _kf_widen/_kf_narrow 按内核算法处理。"""
    return [
        a if isinstance(a, torch.Tensor) else _tp_bf16_carrier(np.asarray(a))
        for a in xs
    ]


class _ForeachSigmoidCompose:
    def __call__(self, x, **kwargs):
        return torch._foreach_sigmoid(_tp_list(x))


# 三方(GPU)腿按内核算法转写: 入口把窄类型加宽到内核计算类型(fp32), 出口窄回算子
# 输出 dtype。两者**必须成对**: 缺入口加宽则三方在窄类型上逐步截断, 与融合内核
# (中间量全程 fp32)不是同一算法; 缺出口窄回则三方停在 fp32, 与 golden 逐位相等,
# 双标杆塌成单标杆。
def _kf_widen(a, seen):
    if isinstance(a, (list, tuple)):
        return type(a)(_kf_widen(x, seen) for x in a)
    if isinstance(a, torch.Tensor):
        if a.dtype in (torch.float16, torch.bfloat16):
            seen.append(a.dtype)
            return a.float()
        return a
    if isinstance(a, np.ndarray) or (_KF_BF16 is not None and hasattr(a, "dtype")):
        n = np.asarray(a)
        if n.dtype.kind == "V" and _KF_BF16 is not None:
            n = n.view(_KF_BF16)
        if _KF_BF16 is not None and n.dtype == _KF_BF16:
            seen.append(torch.bfloat16)
            return n.astype(np.float32)
        if n.dtype == np.float16:
            seen.append(torch.float16)
            return n.astype(np.float32)
        return a
    return a


def _kf_narrow(o, dt):
    if isinstance(o, (list, tuple)):
        return type(o)(_kf_narrow(x, dt) for x in o)
    if isinstance(o, torch.Tensor) and o.is_floating_point():
        return o.to(dt)
    return o


class _TpKernelFaithful:
    _INNER = _ForeachSigmoidCompose

    def __call__(self, x, **kwargs):
        seen = []
        wx = _kf_widen(x, seen)
        outs = self._INNER()(wx)
        return outs if not seen else _kf_narrow(outs, seen[0])


# TTK 服务端按 __call__ 的**签名**做入参绑定; 包装类若只写 *args/**kwargs, 服务端
# 取不到形参名, 会退化成位置传参并同时传同名关键字而报 multiple values, 三方腿整个
# 不可用。故把内层 compose 的签名透传出去。
try:
    _TpKernelFaithful.__call__.__signature__ = _kf_inspect.signature(
        _ForeachSigmoidCompose.__call__
    )
except (ValueError, TypeError):  # 内层无法内省时保持原样
    pass


class ForeachSigmoidKernelSpec:
    golden = _golden_foreach_sigmoid
    third_party = {"torch": _TpKernelFaithful}
    tolerance = _TOL


def _tp_one(t):
    """aclnn 通路三方腿入参: 不替 torch 决定精度, 原样交给它(口径同 _tp_list)。"""
    return t if isinstance(t, torch.Tensor) else torch.as_tensor(t)


def _keep_dtype(res, ref):
    """golden 输出 dtype 必须与算子输出一致: 比对按 dtype 判定, fp16/bf16 提到 fp32
    算完必须还原, 否则 binary_equal 直接判 dtype 不可比。"""
    refs = ref if isinstance(ref, (list, tuple)) else [ref] * len(res)
    return [
        t.to(r.dtype)
        if isinstance(t, torch.Tensor) and isinstance(r, torch.Tensor)
        else t
        for t, r in zip(res, refs)
    ]


def _aclnn_foreach_sigmoid_golden(x, out=None, **kwargs):
    """aclnn 通路 golden: 形参逐项对齐 aclnnForeachSigmoidGetWorkspaceSize(x, out, ...)。"""
    return _keep_dtype(torch._foreach_sigmoid([_tp_one(t) for t in x]), x)


class _TpAclnn:
    """aclnn 通路三方腿适配: 头文件形参名为 x 与 out, 按名绑定时 pool 的 key 取自
    头文件形参名, 故显式接收 out 并忽略(竞品语义由 x 决定输出)。"""

    def __call__(self, x, out=None, **kwargs):
        return _TpKernelFaithful()(x)


try:
    _TpAclnn.__call__.__signature__ = _kf_inspect.signature(_TpAclnn.__call__)
except (ValueError, TypeError):
    pass


class ForeachSigmoidAclnnSpec:
    golden = staticmethod(_aclnn_foreach_sigmoid_golden)
    third_party = {"torch": _TpAclnn}
    tolerance = _TOL


__spec__ = {
    "foreach_sigmoid": "ForeachSigmoidKernelSpec",
    "aclnnForeachSigmoid": "ForeachSigmoidAclnnSpec",
}

# 通路交付情况
# 已注册: kernel + aclnn(GEIR 复用 kernel spec)
# 未在本文件注册:
# e2e(torch._foreach_sigmoid) / TensorFlow / ONNX / 融合 pass: 算子目录下无 framework/
# 插件、无 graph pass, 也未发现 torch_npu eager/aten 绑定到该 aclnn 接口, 故不注册。
