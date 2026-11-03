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

"""foreach_sigmoid 三方 Golden — Sigmoid。"""

__spec__ = {
    "foreach_sigmoid": "ForeachSigmoidKernelSpec",
    "aclnnForeachSigmoid": "AclnnForeachSigmoidSpec",
    "torch._foreach_sigmoid": "TorchForeachSigmoidSpec",
}

import numpy as np
import torch

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _remote_third_party(x, **kwargs):
    return list(torch._foreach_sigmoid(x))


class _TorchForeachSigmoidE2EImpl:
    def __call__(self, *args, **kwargs):
        return _remote_third_party(*args, **kwargs)


_THIRD_PARTY = {"torch": _remote_third_party}
_E2E_THIRD_PARTY = {"torch": _TorchForeachSigmoidE2EImpl}


class ForeachSigmoidKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。"""

    def golden(x, **kwargs):
        x_list = [torch.from_numpy(np.ascontiguousarray(t)) for t in x]
        result = torch._foreach_sigmoid(x_list)
        return [t.numpy() for t in result]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachSigmoidSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。

    aclnn 签名: AclnnForeachSigmoidGetWorkspaceSize(x, out, workspaceSize, executor)
    """

    def golden(x, out=None, **kwargs):
        result = torch._foreach_sigmoid(x)
        if out is not None:
            for o, r in zip(out, result):
                o.copy_(r)
            return list(out)
        return list(result)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachSigmoidSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x, **kwargs):
        return list(torch._foreach_sigmoid(x))

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE
