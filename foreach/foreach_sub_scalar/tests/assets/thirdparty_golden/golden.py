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

"""foreach_sub_scalar 三方 Golden — 标量减法。"""

__spec__ = {
    "foreach_sub_scalar": "ForeachSubScalarKernelSpec",
    "aclnnForeachSubScalar": "AclnnForeachSubScalarSpec",
    "torch._foreach_sub": "TorchForeachSubScalarSpec",
}

import numpy as np
import torch

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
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


class _TorchForeachSubScalarImpl:
    def __init__(self, scalar, **kwargs):
        self._scalar = _to_scalar(scalar)

    def __call__(self, x, **kwargs):
        return list(torch._foreach_sub(x, self._scalar))


class _TorchForeachSubScalarE2EImpl:
    def __init__(self, scalar, **kwargs):
        self._scalar = _to_scalar(scalar)

    def __call__(self, *args, scalar=None):
        return list(torch._foreach_sub(args[0], self._scalar))


_THIRD_PARTY = {"torch": _TorchForeachSubScalarImpl}
_E2E_THIRD_PARTY = {"torch": _TorchForeachSubScalarE2EImpl}


class ForeachSubScalarKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。"""

    def golden(x, scalar, **kwargs):
        x_list = [torch.from_numpy(np.ascontiguousarray(t)) for t in x]
        s = _to_scalar(scalar)
        result = torch._foreach_sub(x_list, s)
        return [t.numpy() for t in result]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachSubScalarSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。

    aclnn 签名: AclnnForeachSubScalarGetWorkspaceSize(x, scalar, out, workspaceSize, executor)
    """

    def golden(x, scalar, out=None, **kwargs):
        s = _to_scalar(scalar)
        result = torch._foreach_sub(x, s)
        if out is not None:
            for o, r in zip(out, result):
                o.copy_(r)
            return list(out)
        return list(result)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachSubScalarSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x=None, scalar=None, self=None, **kwargs):
        actual_x = self if self is not None else x
        s = _to_scalar(scalar)
        return list(torch._foreach_sub(actual_x, s))

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE
