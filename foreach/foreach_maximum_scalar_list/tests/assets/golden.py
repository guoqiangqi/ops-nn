#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""foreach_maximum_scalar_list Golden — TensorList 与标量列表逐元素最大值（竞品 torch._foreach_clamp_min）。

用例值域约束在 dtype 可表示范围内（标量与数据均不越界、不含 NaN），golden 直接以
torch._foreach_clamp_min 本 dtype 计算；容差走 cross_check（浮点）/binary_equal（整型），
±0 平局符号位差异在 cross_check 下误差为 0，不引入额外归一逻辑。
"""

__spec__ = {
    "foreach_maximum_scalar_list": "ForeachMaximumScalarListKernelSpec",
    "aclnnForeachMaximumScalarList": "AclnnForeachMaximumScalarListSpec",
    "torch._foreach_maximum": "TorchForeachMaximumScalarListSpec",
    "torch._foreach_maximum.ScalarList": "TorchForeachMaximumScalarListSpec",
    "torch._foreach_clamp_min": "TorchForeachMaximumScalarListSpec",
}

import numpy as np
import ml_dtypes
import torch

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "int8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
}


def _to_scalar(v):
    if isinstance(v, np.ndarray):
        return v.reshape(-1)[0].item()
    if isinstance(v, torch.Tensor):
        return v.reshape(-1)[0].item()
    return v


def _to_scalars(v):
    if isinstance(v, (np.ndarray, torch.Tensor)):
        return v.reshape(-1).tolist()
    if isinstance(v, (list, tuple)):
        return [_to_scalar(t) for t in v]
    return [_to_scalar(v)]


def _compute(xs, scalars):
    return list(torch._foreach_clamp_min(list(xs), list(scalars)))


def _to_torch(t):
    if isinstance(t, torch.Tensor):
        return t, t.dtype
    a = np.ascontiguousarray(t)
    if a.dtype == ml_dtypes.bfloat16:
        return torch.from_numpy(a.view(np.uint16)).view(torch.bfloat16), torch.bfloat16
    tensor = torch.from_numpy(a)
    return tensor, tensor.dtype


class _TorchForeachClampMinScalarListImpl:
    """Kernel/GEIR/ACLNN 三方参考（服务端 GPU）：对标竞品 torch._foreach_clamp_min。"""

    def __init__(self, scalars, **kwargs):
        self._scalars = _to_scalars(scalars)

    def __call__(self, x, **kwargs):
        return _compute(list(x), self._scalars)


class _TorchForeachClampMinScalarListE2EImpl:
    """E2E 三方参考：self TensorList 位置入参 + scalars 关键字。"""

    def __call__(self, *args, scalars=None, **kwargs):
        if scalars is None:
            scalars = kwargs.get("scalars")
        return _compute(list(args[0]), _to_scalars(scalars))


_THIRD_PARTY = {"torch": _TorchForeachClampMinScalarListImpl}
_E2E_THIRD_PARTY = {"torch": _TorchForeachClampMinScalarListE2EImpl}


class ForeachMaximumScalarListKernelSpec:
    """Kernel/GEIR 路径 — (x: list[np.ndarray], scalars: np.ndarray) -> list[np.ndarray]。"""

    def golden(x, scalars, **kwargs):
        s_list = _to_scalars(scalars)
        x_list, out_dtypes = [], []
        for t in x:
            tt, dt = _to_torch(t)
            x_list.append(tt)
            out_dtypes.append(dt)
        result = _compute(x_list, s_list)
        out = []
        for r, dt in zip(result, out_dtypes):
            if dt == torch.bfloat16:
                out.append(r.view(torch.uint16).numpy().view(ml_dtypes.bfloat16))
            else:
                out.append(r.to(dt).numpy())
        return out

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachMaximumScalarListSpec:
    """ACLNN 路径 — aclnnForeachMaximumScalarListGetWorkspaceSize(x, scalars, out, ...)。"""

    def golden(x, scalars, out=None, **kwargs):
        result = _compute(list(x), _to_scalars(scalars))
        if out is not None:
            for o, r in zip(out, result):
                if o.numel() == r.numel():
                    o.copy_(r)
            return list(out)
        return result

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachMaximumScalarListSpec:
    """E2E 路径 — torch._foreach_clamp_min(self: TensorList, scalars: Scalar[])。"""

    def golden(*args, self=None, scalars=None, **kwargs):
        x = self if self is not None else (args[0] if args else None)
        if scalars is None:
            scalars = args[1] if len(args) > 1 else kwargs.get("scalars")
        return _compute(list(x), _to_scalars(scalars))

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE
