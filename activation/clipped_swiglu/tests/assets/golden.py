#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
TTK TestSpec for clipped_swiglu (带 clamp 与分组的 SwiGlu)。

按 ttk/test_spec/README.md 的正式能力声明:
    golden       —— CPU 真值, 用 torch 算子拼接(红线 R3: 禁 numpy 纯公式)
    third_party  —— 三方标杆, torch 拼接的适配类
    tolerance    —— 浮点输出 cross_check(NPU/竞品 相对 golden 的误差比值)

Canonical IO order (op_host/clipped_swiglu_def.cpp):
    inputs : x(fp16/fp32/bf16), group_index(int64, OPTIONAL)
    outputs: y(同 x dtype), shape = x 在切分轴上减半
    attrs  : dim(OPTIONAL int=-1), alpha(OPTIONAL float=1.702), limit(OPTIONAL float=7.0),
             bias(OPTIONAL float=1.0), interleaved(OPTIONAL bool=true),
             clamp_mode(OPTIONAL int=0, VERSION_TWO 起)

计算(对齐 tests/ut/op_kernel/clipped_swiglu_data/gen_data.py):
    1. 按 dim 合轴 -> [pre, cut]
    2. group = min(sum(group_index), pre); 仅前 group 行参与计算, 其余行输出 0
    3. interleaved: A=x[:,::2], B=x[:,1::2]; else 前后切: A=x[:,:h], B=x[:,h:] (h=cut//2)
    4. clamp_mode=0: A=clamp(A,max=limit); B=clamp(B,-limit,limit)
                     y = A * sigmoid(alpha*A) * (B + bias)
       clamp_mode=1: B=clamp(B,-limit,limit); A=clamp(A*sigmoid(A), max=limit)
                     y = A * B

kernel 内部 fp16/bf16 -> fp32 计算再舍回, golden 同样抬 fp32 计算、末位照 output_dtypes 舍回
(中间精度与算子实现一致, 不抬 fp64)。golden_mode=Promote 时框架已把 output_dtypes 抬成 fp32,
此处的末位 astype 自动成为空操作, 无需自行判分支。
"""

import numpy as np
import torch

try:  # bfloat16 的 numpy 载体来自 ml_dtypes(TTK 同款), 缺失时只影响 bf16 用例
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None

__spec__ = {
    # kernel + geir 共用同一个注册键(算子蛇形名), geir 不另写
    "clipped_swiglu": "ClippedSwigluKernelSpec",
}

# Spec.tolerance 只认官方四标准：stat_rel_err / binary_equal / cross_check / quant
# （close、requant 是 CLI 专用别名，写进 Spec 会 InvalidSpecError）。
# 输出 dtype 取自 op_host/clipped_swiglu_def.cpp: {fp16, fp32, bf16}
_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _attr_num(kwargs, name, default):
    """CSV 里的 attributes 可能是字符串, 统一转成 default 的数值类型。"""
    v = kwargs.get(name, default)
    if v is None:
        return default
    if isinstance(v, str):
        try:
            return type(default)(v)
        except ValueError:
            return default
    return type(default)(v)


def _attr_bool(kwargs, name, default):
    """bool 不能走 type(default)(v): bool("False") 是 True, 会把前后切当成奇偶切。"""
    v = kwargs.get(name, default)
    if v is None:
        return default
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "1", "yes"):
            return True
        if s in ("false", "0", "no"):
            return False
        return default
    return bool(v)


def _prod(seq):
    p = 1
    for v in seq:
        p *= int(v)
    return p


def _split(xt, cut, interleaved):
    if interleaved:
        return xt[:, 0::2], xt[:, 1::2]
    h = cut // 2
    return xt[:, :h], xt[:, h:]


def _compute(x, group_index=None, **kwargs):
    """torch 拼接的参考实现。x/group_index 为 torch.Tensor, 返回 torch.Tensor 列表。"""
    dim = _attr_num(kwargs, "dim", -1)
    alpha = _attr_num(kwargs, "alpha", 1.702)
    limit = _attr_num(kwargs, "limit", 7.0)
    bias = _attr_num(kwargs, "bias", 1.0)
    interleaved = _attr_bool(kwargs, "interleaved", True)
    clamp_mode = _attr_num(kwargs, "clamp_mode", 0)

    orig_shape = list(x.shape)
    dim_pos = dim % len(orig_shape)
    pre = _prod(orig_shape[:dim_pos]) if dim_pos > 0 else 1
    cut = _prod(orig_shape[dim_pos:])

    xf = x.to(torch.float32).reshape(pre, cut)

    group = pre
    if group_index is not None:
        group = min(int(group_index.sum().item()), pre)

    a, b = _split(xf[:group], cut, interleaved)

    if clamp_mode == 1:
        b = torch.clamp(b, min=-limit, max=limit)
        a = torch.clamp(a * torch.sigmoid(a), max=limit)
        res = a * b
    else:
        a = torch.clamp(a, max=limit)
        b = torch.clamp(b, min=-limit, max=limit)
        res = a * torch.sigmoid(alpha * a) * (b + bias)

    # 未参与计算的尾行填 0 —— 与 gen_data.py:44 的 torch.zeros 一致。
    # (改造前此处写的是 np.ones, 与本文件自身的说明和参考实现都矛盾, 属实现缺陷。)
    y = torch.zeros((pre, cut // 2), dtype=torch.float32, device=xf.device)
    y[:group] = res

    out_shape = list(orig_shape)
    out_shape[dim_pos] = out_shape[dim_pos] // 2
    return [y.reshape(out_shape)]


def _as_torch(a):
    """bf16 以 ml_dtypes 或原始字节(V 类)传入时先还原, 再抬 fp32 交给 torch。"""
    if a is None:
        return None
    a = np.asarray(a)
    if a.dtype.kind == "V" and _bf16 is not None:
        a = a.view(_bf16)
    if a.dtype.name == "bfloat16":
        a = a.astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(a))


class _Compose:
    """竞品标杆(A100 上执行): torch 拼接等价语义。

    torch 没有融合的 clipped-swiglu 算子, 竞品的真实用法就是 clamp + sigmoid + mul 的
    表达式拼接(与 gen_data.py 的写法同形), 故这里按同一形态拼, 不另造更快或更准的写法。
    **kwargs 必须留着: 用例 CSV 带 input_formats 时服务端会把逐输入 format 并进调用
    kwargs, 不吞掉会直接 TypeError 让整条三方腿 FAIL。
    """

    def __call__(self, x, group_index=None, **kwargs):
        return _compute(x, group_index, **kwargs)


class ClippedSwigluKernelSpec:
    """kernel + geir 共用。golden 收 numpy.ndarray, 返 numpy.ndarray。

    参数名取自 op_host/clipped_swiglu_def.cpp: x / group_index。
    """

    def golden(*inputs, **kwargs):
        t = [_as_torch(a) for a in inputs]
        outs = _compute(*t, **kwargs) if t else _compute(None, **kwargs)
        od = kwargs.get("output_dtypes") or []
        od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]
        res = []
        for i, o in enumerate(outs):
            arr = o.numpy()
            if i < len(od):
                target = od[i]
                arr = arr.astype(_bf16) if (target == "bfloat16" and _bf16 is not None) else arr.astype(target)
            res.append(arr)
        return res

    third_party = {"torch": _Compose}
    tolerance = _TOL


def __golden_clipped_swiglu(*input_arrays, **kwargs):
    """旧 __golden__ 注册入口, 保持存量用例集可用, 转调 Spec.golden。"""
    return ClippedSwigluKernelSpec.golden(*input_arrays, **kwargs)


__golden__ = {"kernel": {"clipped_swiglu": "__golden_clipped_swiglu"}}
