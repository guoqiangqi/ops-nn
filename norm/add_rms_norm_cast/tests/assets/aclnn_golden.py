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

import importlib.util
from pathlib import Path

import numpy as np


__golden__ = {
    "aclnn": {"aclnnAddRmsNormCast": "aclnn_add_rms_norm_cast_golden"},
}


def _to_numpy(tensor):
    import torch

    if isinstance(tensor, torch.Tensor):
        if tensor.dtype == torch.bfloat16:
            from ml_dtypes import bfloat16 as np_bfloat16

            return tensor.view(torch.uint16).cpu().numpy().view(np_bfloat16)
        return tensor.cpu().numpy()
    return tensor


def _load_kernel_golden():
    golden_path = Path(__file__).with_name("golden.py")
    spec = importlib.util.spec_from_file_location(
        "add_rms_norm_cast_kernel_golden", golden_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.add_rms_norm_cast_golden


def aclnn_add_rms_norm_cast_golden(
    x1, x2, gamma, epsilon, y1Out, y2Out, rstdOut, xOut, **kwargs
):
    """Generate reference outputs for aclnnAddRmsNormCast."""
    x1_np = _to_numpy(x1)
    x2_np = _to_numpy(x2)
    gamma_np = _to_numpy(gamma)

    if x1_np.size == 0:
        return tuple(
            np.empty_like(_to_numpy(output)) for output in (y1Out, y2Out, rstdOut, xOut)
        )

    return _load_kernel_golden()(x1_np, x2_np, gamma_np, epsilon, **kwargs)
