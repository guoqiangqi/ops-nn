#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""situ_glu_group 的 TTK 多通路 TestSpec golden。

覆盖通路：
  kernel / geir           -> SituGluGroupKernelSpec（输入 numpy.ndarray）
  aclnnSituGluGroup       -> SituGluGroupAclnnSpec（aclnn 接口）
  cann_ops_nn.situ_glu_group（单算子 / TorchAir） -> SituGluGroupE2ESpec（输入 torch.Tensor）

语义（见 docs/aclnnSituGluGroup.md / op_graph/situ_glu_group_proto.h）：
  x 沿 dim 合轴为 [pre, cut]，h = cut/2；activate_left=true 时 gate=前半、up=后半，否则对调。
  situ_a = beta * tanh(gate / beta) * sigmoid(gate)
  up'    = linear_beta > 0 ? linear_beta * tanh(up / linear_beta) : up
  y      = situ_a * up'
  可选 weight（逐行标量，元素数 = dim 之前各维乘积）：y[i] = y[i] * weight[i]
  可选 group_index（count 模式，int64，1D 非空）：仅前 realBs = min(sum(group_index), 行数) 行写出。

说明：group_index 截断时 realBs 之后的行由 kernel 不写出（内容未定义），无法整 tensor 比对；
因此 customize_inputs 把 group_index 填成 sum == 行数（用例名含 giclamp 时填 2 倍行数，
min 截断后仍 == 行数），使所有行都产出，golden 按全量行计算。
"""

import numpy as np

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:  # pragma: no cover
    _bf16 = None

__spec__ = {
    "situ_glu_group": "SituGluGroupKernelSpec",
    "aclnnSituGluGroup": "SituGluGroupAclnnSpec",
    "cann_ops_nn.situ_glu_group": "SituGluGroupE2ESpec",
    "torch.ops.cann_ops_nn.situ_glu_group": "SituGluGroupE2ESpec",
}


def _to_np(t):
    """numpy / torch(CPU|NPU) -> numpy.ndarray（bf16/fp16 抬到 fp32 便于计算）。"""
    if t is None:
        return None
    if isinstance(t, np.ndarray):
        return t
    import torch

    if isinstance(t, torch.Tensor):
        t = t.detach()
        if t.device.type != "cpu":
            t = t.cpu()
        if t.dtype in (torch.float16, torch.bfloat16):
            return t.float().numpy()
        return t.numpy()
    return np.asarray(t)


def _cast_out(y, target):
    s = str(target)
    if "bfloat16" in s:
        return y.astype(_bf16) if _bf16 is not None else y
    if "float16" in s:
        return y.astype(np.float16)
    if "float32" in s:
        return y.astype(np.float32)
    return y.astype(s)


def _row_count(shape, dim):
    n = 1
    for s in shape[:dim]:
        n *= int(s)
    return n


def _ref(x, weight, dim, beta, linear_beta, activate_left, target):
    """float32 CPU reference shared by all paths. Returns [y] as numpy."""
    xf = _to_np(x).astype(np.float32)
    nd = xf.ndim
    d = dim % nd
    h = xf.shape[d] // 2
    first, second = np.split(xf, [h], axis=d)
    gate, up = (first, second) if activate_left else (second, first)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sig = 1.0 / (1.0 + np.exp(-gate))
        situ_a = beta * np.tanh(gate / beta) * sig
        up2 = linear_beta * np.tanh(up / linear_beta) if linear_beta > 0 else up
        y = situ_a * up2

    w = _to_np(weight)
    if w is not None:
        wshape = tuple(xf.shape[:d]) + (1,) * (nd - d)
        y = y * w.astype(np.float32).reshape(wshape)

    return [_cast_out(y, target)]


def _fill_group_index(x, group_index, dim, testcase_name=""):
    """count 模式：填 group_index 使 sum == 行数（giclamp 用例填 2 倍行数，min 截断后仍 == 行数）。"""
    if group_index is None:
        return
    x_np = _to_np(x)
    d = int(dim) % x_np.ndim
    rows = _row_count(x_np.shape, d)
    target = rows * 2 if "giclamp" in str(testcase_name).lower() else rows
    gi = (
        group_index.detach().cpu().numpy().reshape(-1)
        if hasattr(group_index, "detach")
        else np.asarray(group_index).reshape(-1)
    )
    n = gi.size
    base = target // n
    gi[:] = base
    gi[-1] = target - base * (n - 1)
    if hasattr(group_index, "copy_"):
        import torch

        group_index.copy_(torch.from_numpy(gi.reshape(group_index.shape)))
    else:
        np.copyto(group_index, gi.reshape(group_index.shape))


class SituGluGroupKernelSpec:
    """kernel + geir 共用（输入 numpy.ndarray）。参数名对齐 op_host/situ_glu_group_def.cpp。"""

    def golden(x, weight=None, group_index=None, **kwargs):
        del group_index  # 截断由 customize_inputs 填 sum=行数规避（见模块说明）
        dim = int(kwargs.get("dim", -1))
        beta = float(kwargs.get("beta", 1.0))
        linear_beta = float(kwargs.get("linear_beta", 0.0))
        activate_left = bool(kwargs.get("activate_left", True))
        od = kwargs.get("output_dtypes") or []
        target = od[0] if len(od) > 0 else str(np.asarray(x).dtype)
        if isinstance(target, (list, tuple)):
            target = target[0]
        return _ref(x, weight, dim, beta, linear_beta, activate_left, target)

    def customize_inputs(x, weight=None, group_index=None, **kwargs):
        _fill_group_index(
            x, group_index, int(kwargs.get("dim", -1)), kwargs.get("testcase_name", "")
        )
        return (x, weight, group_index)


class SituGluGroupAclnnSpec:
    """aclnnSituGluGroup（autogen 接口）: (x, weightOptional, groupIndexOptional, dim, beta, linearBeta, activateLeft, out)。"""

    def golden(
        x,
        weightOptional=None,
        groupIndexOptional=None,
        dim=-1,
        beta=1.0,
        linearBeta=0.0,
        activateLeft=True,
        out=None,
        **kwargs,
    ):
        del groupIndexOptional, out  # 截断由 customize_inputs 填 sum=行数规避
        x_np = _to_np(x)
        return _ref(
            x_np,
            weightOptional,
            int(dim),
            float(beta),
            float(linearBeta),
            bool(activateLeft),
            x_np.dtype,
        )

    def customize_inputs(
        x,
        weightOptional=None,
        groupIndexOptional=None,
        dim=-1,
        beta=1.0,
        linearBeta=0.0,
        activateLeft=True,
        out=None,
        **kwargs,
    ):
        _fill_group_index(
            x, groupIndexOptional, int(dim), kwargs.get("testcase_name", "")
        )
        return (x, weightOptional, groupIndexOptional)


class SituGluGroupE2ESpec:
    """cann_ops_nn.situ_glu_group E2E（单算子 / TorchAir），输入为 torch.Tensor。"""

    def golden(
        x,
        weight=None,
        group_index=None,
        dim=-1,
        beta=1.0,
        linear_beta=0.0,
        activate_left=True,
        **kwargs,
    ):
        del group_index
        target = x.dtype if hasattr(x, "dtype") else _to_np(x).dtype
        return _ref(
            x,
            weight,
            int(dim),
            float(beta),
            float(linear_beta),
            bool(activate_left),
            target,
        )

    def customize_inputs(
        x,
        weight=None,
        group_index=None,
        dim=-1,
        beta=1.0,
        linear_beta=0.0,
        activate_left=True,
        **kwargs,
    ):
        del weight, beta, linear_beta, activate_left
        _fill_group_index(x, group_index, int(dim), kwargs.get("testcase_name", ""))
