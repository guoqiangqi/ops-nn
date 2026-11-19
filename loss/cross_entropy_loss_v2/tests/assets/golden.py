# Copyright (c) 2026 CANN Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Independent CPU oracle for unreduced, unweighted hard-label CE."""

import torch


def reference(logits, target, grad_loss=None, ignore_index=-100):
    x = logits.detach().cpu().double()
    ids = target.detach().cpu().long()
    lse = torch.logsumexp(x, dim=1)
    valid = (ids >= 0) & (ids < x.shape[1])
    ignored = ids == ignore_index
    safe = ids.clamp(0, max(x.shape[1] - 1, 0))
    loss = lse - x.gather(1, safe[:, None]).squeeze(1) if x.shape[0] else lse.clone()
    loss[ignored] = 0
    loss[~valid & ~ignored] = float("nan")
    # Original CE returns loss in logits dtype. V2 widens those same values to FP32.
    loss = loss.to(logits.dtype).float()
    if grad_loss is None:
        return loss, lse.float()
    dx = torch.exp(x - lse[:, None])
    if ids.numel():
        dx[torch.arange(ids.numel()), safe] -= 1
    dx *= grad_loss.detach().cpu().double()[:, None]
    dx[ignored] = 0
    dx[~valid & ~ignored] = float("nan")
    return loss, lse.float(), dx.to(logits.dtype)
