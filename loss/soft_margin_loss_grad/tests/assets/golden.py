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

import numpy as np

__golden__ = {"kernel": {"soft_margin_loss_grad": "soft_margin_loss_grad_golden"}}


def soft_margin_loss_grad_golden(predict, label, dout, *, reduction="mean", **kwargs):
    """
    Golden function for soft_margin_loss_grad, aligned with the fixed
    operator-artifacts golden (SoftMarginLossGrad/Golden/soft_margin_loss_backward.py).

    Parameter names/order follow soft_margin_loss_grad_def.cpp (predict, label, dout).
    Semantics: z = norm * dout * (label * (sigmoid(label * predict) - 1))
    computed via torch.ops.aten.soft_margin_loss_backward in fp32, then written
    back to the original dtype with torch round-to-nearest conversion
    (matching the kernel CAST_RINT write-back).
    """
    import torch

    ori_dtype = predict.dtype
    if "bfloat16" in ori_dtype.name:
        go = torch.from_numpy(dout.view(np.int16)).view(torch.bfloat16)
        src = torch.from_numpy(predict.view(np.int16)).view(torch.bfloat16)
        tgt = torch.from_numpy(label.view(np.int16)).view(torch.bfloat16)
    else:
        go = torch.from_numpy(dout)
        src = torch.from_numpy(predict)
        tgt = torch.from_numpy(label)
    red = {"none": 0, "mean": 1, "sum": 2}.get(reduction, 1)
    shape = torch.broadcast_shapes(go.shape, src.shape, tgt.shape)
    result = torch.ops.aten.soft_margin_loss_backward(
        go.to(torch.float32).expand(shape).contiguous(),
        src.to(torch.float32).expand(shape).contiguous(),
        tgt.to(torch.float32).expand(shape).contiguous(),
        red,
    )
    result = result.to(src.dtype)
    if "bfloat16" in ori_dtype.name:
        from ml_dtypes import bfloat16

        return result.view(torch.int16).numpy().view(bfloat16)
    return result.numpy()
