#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TestSpec for aclnnNLLLoss (ACLNN flow, torch tensors).

aclnnNLLLossGetWorkspaceSize(self, target, weight, int64_t reduction,
int64_t ignoreIndex, out, totalWeightOut) has two outputs; the framework's
torch auto-golden only maps to F.nll_loss and returns the loss alone, and
F.nll_loss rejects int reduction, so this spec provides both goldens.

Reference: torch.nn.functional.nll_loss on CPU (IEEE754 semantics shared with
the CUDA competitor; NaN/Inf propagate identically). total_weight follows the
kernel ST contract (tests/assets/golden.py): Σ weight[target != ignoreIndex]
for 1-D/mean/sum, zero for 2-D none (output left unwritten by the kernel).
"""

import torch.nn.functional as F

__spec__ = {"aclnnNLLLoss": "AclnnNLLLossTestSpec"}

_REDUCTION_ENUM = {0: "none", 1: "mean", 2: "sum"}


class AclnnNLLLossTestSpec:
    def golden(
        selfT,
        target,
        weight,
        reduction,
        ignoreIndex,
        out=None,
        totalWeightOut=None,
        **kwargs,
    ):
        red = _REDUCTION_ENUM.get(int(reduction), str(reduction))
        ig = int(ignoreIndex)
        y = F.nll_loss(selfT, target, weight=weight, reduction=red, ignore_index=ig)
        selected = target[target != ig]
        if red == "none" and selfT.dim() != 1:
            tw = selfT.new_zeros(())
        elif weight is None:
            tw = selfT.new_tensor(selected.numel())
        else:
            tw = weight[selected].sum() if selected.numel() > 0 else selfT.new_zeros(())
        y = y.reshape(out.shape if out is not None else y.shape)
        return [y, tw.reshape(1)]
