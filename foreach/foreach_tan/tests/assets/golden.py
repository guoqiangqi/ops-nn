#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""foreach_tan 三方 Golden — 正切。"""

__spec__ = {
    "foreach_tan": "ForeachTanKernelSpec",
    "ForeachTan": "ForeachTanKernelSpec",
    "aclnnForeachTan": "AclnnForeachTanSpec",
    "torch._foreach_tan": "TorchForeachTanSpec",
}

import numpy as np

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


class ForeachTanF64Reference:
    """独立 float64 参考实现 —— cross_check 三方比对的 third_party。

    逐张量按 float64 计算 tan（基于 numpy，计算路径独立于 golden 的
    torch._foreach_tan），结果保持 float64 不落回输入精度，
    与 golden 的实现离散约半 ulp 量级，作为比值的第三方误差标定。
    """

    def __call__(self, x, **kwargs):
        import torch

        out = []
        for t in x:
            ref = np.tan(t.to(torch.float64).cpu().numpy())
            out.append(torch.from_numpy(np.ascontiguousarray(ref)))
        return out


_THIRD_PARTY = {"torch": ForeachTanF64Reference}


class ForeachTanKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。"""

    def golden(x, **kwargs):
        import torch

        bf16NumpyDtype = None
        xList = []
        for t in x:
            a = np.ascontiguousarray(t)
            if a.dtype.name == "bfloat16":
                # bf16 无 numpy 原生 dtype，经 int16 位视图桥接到 torch
                # （reshape 回 t.shape：ascontiguousarray 会把 0 维数组升为 (1,)）
                bf16NumpyDtype = a.dtype
                xList.append(
                    torch.from_numpy(a.view(np.int16))
                    .view(torch.bfloat16)
                    .reshape(t.shape)
                )
            else:
                xList.append(torch.from_numpy(a).reshape(t.shape))
        result = torch._foreach_tan(xList)
        out = []
        for t in result:
            if t.dtype == torch.bfloat16:
                # 桥接回源 numpy bf16 dtype（复用输入侧 dtype 对象，保持位级一致）
                out.append(
                    t.contiguous().view(torch.int16).numpy().view(bf16NumpyDtype)
                )
            else:
                out.append(t.numpy())
        return out

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachTanSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。

    aclnn 签名: AclnnForeachTanGetWorkspaceSize(x, out, workspaceSize, executor)
    """

    def golden(x, out=None, **kwargs):
        import torch

        result = torch._foreach_tan(x)
        if (
            out is not None
            and len(out) == len(result)
            and all(o.dtype == r.dtype for o, r in zip(out, result))
        ):
            # dtype 一致时镜像 C 接口的 out 缓冲语义（写回并返回 out）；
            # dtype 不一致说明输入按提升精度计算，直接返回计算结果，避免参考值被舍回低精度
            for o, r in zip(out, result):
                o.copy_(r)
            return list(out)
        return list(result)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachTanSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x, **kwargs):
        import torch

        return list(torch._foreach_tan(x))

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE
