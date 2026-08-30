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

import math
import os

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:
    _bf16 = None

__golden__ = {"kernel": {"lp_norm_update": "lp_norm_update_golden"}}
__spec__ = {"lp_norm_update": "LpNormUpdateKernelSpec"}

P_SENTINEL_POS_INF = 2147483647
P_SENTINEL_NEG_INF = -2147483648

# 默认本地回归使用 stat_rel_err；正式三方验证由 TTK 命令显式指定 cross_check。
_STANDARD = "stat_rel_err"
_TOL = {
    "float32": {"standard": _STANDARD, "level": "L1"},
    "float16": {"standard": _STANDARD, "level": "L1"},
    "bfloat16": {"standard": _STANDARD, "level": "L1"},
}


def _to_torch(a):
    a = np.ascontiguousarray(a)
    if a.dtype.name == "bfloat16":
        if _bf16 is None:
            raise RuntimeError("bfloat16 golden requires the ml-dtypes package")
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(a)


def _to_numpy(t):
    if t.dtype == torch.bfloat16:
        if _bf16 is None:
            raise RuntimeError("bfloat16 golden requires the ml-dtypes package")
        return t.contiguous().view(torch.uint16).numpy().view(_bf16)
    return t.numpy()


def _resolve_attrs(p, epsilon, kwargs):
    attributes = kwargs.get("attributes")
    if isinstance(attributes, dict):
        p = attributes.get("p", p)
        epsilon = attributes.get("epsilon", epsilon)
    return p, epsilon


def _restore_float_dtype(value, dtype):
    """输入输出契约仅含浮点dtype；将FP32中间结果恢复为注册的输出dtype。"""
    return value.to(dtype)


def _compute(x, p=2, epsilon=1.0e-12):
    """旧链 Update：根运算后执行 epsilon 下限钳位。"""
    p = int(p)
    epsilon = float(epsilon)
    if p < 0 and p != P_SENTINEL_NEG_INF:
        raise ValueError("finite negative p is not supported")
    if epsilon < 0.0 or math.isnan(epsilon):
        raise ValueError("epsilon must be non-negative and not NaN")

    out_dtype = x.dtype
    eps_eff = epsilon
    if out_dtype == torch.float16 and epsilon <= 1.0e-7:
        eps_eff = 0.0 if epsilon == 0.0 else 1.0e-7

    work = x if x.dtype in (torch.float32, torch.float64) else x.to(torch.float32)
    floor = torch.tensor(eps_eff, dtype=work.dtype, device=work.device)
    if p in (0, 1, P_SENTINEL_POS_INF, P_SENTINEL_NEG_INF):
        root = work
    else:
        base = torch.clamp_min(work, 0.0)
        root = torch.sqrt(base) if p == 2 else torch.pow(base, 1.0 / float(p))
    return _restore_float_dtype(torch.maximum(root, floor), out_dtype)


class _Compose:
    """竞品标杆：独立使用 PyTorch 原语拼接，不调用本地 Golden 计算函数。"""

    def __init__(self, *, p=2, epsilon=1.0e-12, **kwargs):
        self.p = int(p)
        self.epsilon = float(epsilon)

    def __call__(self, x, **kwargs):
        if self.p < 0 and self.p != P_SENTINEL_NEG_INF:
            raise ValueError("finite negative p is not supported")
        if self.epsilon < 0.0 or math.isnan(self.epsilon):
            raise ValueError("epsilon must be non-negative and not NaN")

        output_dtype = x.dtype
        epsilon = self.epsilon
        if output_dtype == torch.float16 and 0.0 < epsilon <= 1.0e-7:
            epsilon = 1.0e-7
        work = x if x.dtype in (torch.float32, torch.float64) else x.to(torch.float32)
        if self.p in (0, 1, P_SENTINEL_POS_INF, P_SENTINEL_NEG_INF):
            result = work
        elif self.p == 2:
            result = torch.sqrt(torch.relu(work))
        else:
            result = torch.pow(torch.relu(work), 1.0 / float(self.p))
        return [torch.clamp_min(result, epsilon).to(output_dtype)]


class LpNormUpdateKernelSpec:
    def golden(x, p=2, epsilon=1.0e-12, **kwargs):
        p, epsilon = _resolve_attrs(p, epsilon, kwargs)
        return [_to_numpy(_compute(_to_torch(x), p, epsilon))]

    third_party = {"torch": _Compose}
    tolerance = _TOL


def lp_norm_update_golden(x, p=2, epsilon=1.0e-12, **kwargs):
    """兼容旧 TTK 入口；参数名与 op_host 定义一致。"""
    p, epsilon = _resolve_attrs(p, epsilon, kwargs)
    is_numpy = isinstance(x, np.ndarray)
    tensor = _to_torch(x) if is_numpy else x
    output = _compute(tensor, p, epsilon)
    return _to_numpy(output) if is_numpy else output


# 本兼容算子仅有 kernel/geir 通路；不存在 aclnn 与 torch 单算子接口。
