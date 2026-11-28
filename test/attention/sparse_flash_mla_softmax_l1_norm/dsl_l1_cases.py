# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK adapter and FP64 golden for head-averaged MLA probabilities."""

import math
from typing import Optional

import torch

from samples.attention.sparse_flash_mla_softmax_l1_norm.sparse_flash_mla_softmax_l1_norm import (
    sparse_flash_mla_softmax_l1_norm,
    sparse_flash_mla_softmax_l1_norm_metadata,
)


def _selection(q, k, topk, mask_mode):
    if topk is None:
        return {}
    indices = (
        torch.arange(topk, dtype=torch.int32, device=q.device)
        .mul(3)
        .remainder(k.shape[1])
    )
    indices = indices.expand(q.shape[0], q.shape[1], 1, topk).contiguous()
    options = {"sparse_indices": indices}
    if mask_mode == 0:
        options["topk_length"] = torch.full(
            q.shape[:2] + (1,), topk, dtype=torch.int32, device=q.device
        )
    return options


def _scores(q, k, topk, mask_mode):
    width = k.shape[1] if topk is None else topk
    logits = torch.einsum(
        "bqhd,bkd->bqhk", q.cpu().double(), k[:, :, 0].cpu().double()
    ) / math.sqrt(q.shape[-1])
    if topk is not None:
        indices = torch.arange(topk).mul(3).remainder(k.shape[1])
        logits = logits.index_select(-1, indices)
    valid_key_counts = torch.full((q.shape[1],), k.shape[1])
    if mask_mode == 3:
        valid_key_counts += torch.arange(q.shape[1]) - q.shape[1] + 1
    mask = torch.arange(width)[None, :] >= valid_key_counts[:, None]
    return logits.masked_fill(mask[None, :, None, :], -torch.inf)


def customize_inputs(q, k, denominator, *, topk=None, mask_mode=0, invalid=False, **_):
    if not invalid:
        denominator.copy_(
            _scores(q, k, topk, mask_mode).logsumexp(-1).unsqueeze(1).float()
        )
    return q, k, denominator


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    denominator: torch.Tensor,
    *,
    topk: Optional[int] = None,
    mask_mode: int = 0,
    invalid: bool = False,
):
    if invalid:
        try:
            sparse_flash_mla_softmax_l1_norm(q, k, denominator, mask_mode=mask_mode)
        except ValueError as exc:
            return torch.tensor(
                ["mask_mode" in str(exc)], dtype=torch.bool, device=q.device
            )
        return torch.zeros(1, dtype=torch.bool, device=q.device)
    metadata = sparse_flash_mla_softmax_l1_norm_metadata(q, k, mask_mode=mask_mode)
    return sparse_flash_mla_softmax_l1_norm(
        q,
        k,
        denominator,
        metadata=metadata,
        mask_mode=mask_mode,
        softmax_scale=1 / math.sqrt(q.shape[-1]),
        **_selection(q, k, topk, mask_mode),
    )


def golden(q, k, denominator, *, topk=None, mask_mode=0, invalid=False, **_):
    if invalid:
        return torch.ones(1, dtype=torch.bool)
    lse = denominator.cpu()[:, 0, :, :, None].double()
    logits = _scores(q, k, topk, mask_mode)
    return (
        torch.where(lse.isfinite(), (logits - lse).exp(), 0)
        .mean(dim=2, keepdim=True)
        .float()
    )


class L1TestSpec:
    customize_inputs = staticmethod(customize_inputs)
    golden = staticmethod(golden)
    tolerance = {
        "float32": {
            "standard": "mix_tolerance",
            "atol": 2e-4,
            "rtol": 2e-4,
            "required_matched_ratio": 1.0,
        },
        "bool": {"standard": "binary_equal"},
    }


__spec__ = {"dsl_l1_cases.run": "L1TestSpec"}
