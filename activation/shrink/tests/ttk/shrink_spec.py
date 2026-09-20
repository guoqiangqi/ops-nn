#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# the CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Shrink TTK TestSpec: independent oracle strictly following spec.yaml.

The oracle keeps the original float32 lambd/bias semantics: the comparison and
the add/subtract run in fp32 (torch/numpy where-composition), and the result is
narrowed back to the tensor dtype at the end (round-to-nearest-even). NaN input
falls into the dead zone (both x > lambd and x < -lambd are false), +/-inf
propagate through the outer branches. Tolerances follow spec.yaml
numerical_tolerance: float16 1e-3/1e-3, float32 1e-5/1e-5.
"""

import numpy as np
import torch

__spec__ = {
    "shrink": "ShrinkKernelTestSpec",
    "aclnnShrink": "AclnnShrinkTestSpec",
}


class ShrinkKernelTestSpec:
    @staticmethod
    def golden(input_x, lambd=0.5, bias=0.0, **kwargs):
        x = input_x.astype(np.float32)
        lam = np.float32(lambd)
        b = np.float32(bias)
        out = np.where(x > lam, x - b, np.where(x < -lam, x + b, np.float32(0.0)))
        return [out.astype(input_x.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err", "threshold": 1.0e-03},
        "float32": {"standard": "stat_rel_err", "threshold": 1.0e-05},
    }


class AclnnShrinkTestSpec:
    @staticmethod
    def golden(self, lambd, bias, out=None, **kwargs):
        x = self.float()
        lam = torch.tensor(float(lambd), dtype=torch.float32, device=self.device)
        b = torch.tensor(float(bias), dtype=torch.float32, device=self.device)
        res = torch.where(x > lam, x - b, torch.where(x < -lam, x + b, torch.zeros_like(x)))
        return [res.to(self.dtype)]

    tolerance = {
        "float16": {"standard": "stat_rel_err", "threshold": 1.0e-03},
        "float32": {"standard": "stat_rel_err", "threshold": 1.0e-05},
    }
