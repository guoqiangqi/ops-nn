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

"""A `torch._VF.lstm`-shaped handle on SingleLayerLstm, for precision testing.

`torch.ops.npu_vf_testkits.lstm` takes exactly the arguments aten's `lstm.input` takes and returns
exactly what it returns, so one case can be run three ways -- here on the NPU, and through
`torch._VF.lstm` at float64 (golden) and float32 (competitor) -- and compared slot for slot.

This is a test handle, not a shipping path. Users reach the operator through `torch.nn.LSTM`, which
goes `_VF.lstm` -> op-plugin -> `aclnnLSTM`; none of that is exercised here. What is exercised is the
kernel itself and the layer stacking around it.
"""

__version__ = "1.0.0"

import torch

try:
    from . import _C  # noqa: F401  -- importing it runs the TORCH_LIBRARY registrations
except ImportError as e:
    raise ImportError(
        "Cannot import _C. Build and install the wheel first: bash build.sh --soc=ascend950 --install"
    ) from e


def lstm(
    input: torch.Tensor,
    hx,
    params,
    has_biases: bool,
    num_layers: int,
    dropout: float,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
):
    """Same call as ``torch._VF.lstm(...)`` on the ``.input`` overload."""
    return torch.ops.npu_vf_testkits.lstm(
        input, hx, params, has_biases, num_layers, dropout, train, bidirectional, batch_first
    )
