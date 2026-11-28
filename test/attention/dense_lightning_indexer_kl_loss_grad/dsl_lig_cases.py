# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK adapter for the dense gradient and its two producer operators."""

import math

import torch

from samples.attention.dense_lightning_indexer_kl_loss_grad.dense_lightning_indexer_kl_loss_grad import (
    dense_lightning_indexer_kl_loss_grad,
    dense_lightning_indexer_kl_loss_grad_metadata,
)
from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    dense_lightning_indexer_softmax_lse_v2,
    dense_lightning_indexer_softmax_lse_v2_metadata,
)
from samples.attention.sparse_flash_mla_softmax_l1_norm.sparse_flash_mla_softmax_l1_norm import (
    sparse_flash_mla_softmax_l1_norm,
    sparse_flash_mla_softmax_l1_norm_metadata,
)


def _main_scores(main_query, main_key, mask_mode):
    scale = 1 / math.sqrt(main_query.shape[-1])
    scores = (
        torch.einsum(
            "bqhd,bkd->bqhk",
            main_query.cpu().double(),
            main_key[:, :, 0].cpu().double(),
        )
        * scale
    )
    return scores.masked_fill(~_mask(main_query, main_key, mask_mode), -torch.inf)


def _mask(q, k, mask_mode):
    width = k.shape[1]
    lengths = torch.full((q.shape[1],), width)
    if mask_mode == 3:
        lengths += torch.arange(q.shape[1]) + 1 - q.shape[1]
    return torch.arange(width)[None, None, None, :] < lengths[None, :, None, None]


def customize_inputs(
    q, k, w, mq, mk, main_lse, *, mask_mode=0, target_mass=1.0, invalid=False, **_
):
    if not invalid:
        # Match the activation scales in the paired reference and DSL comparison.
        generator = torch.Generator(device="cpu").manual_seed(20261127)
        for tensor in (q, k, mq, mk):
            tensor.copy_(
                torch.randn(tensor.shape, generator=generator)
                .mul_(0.1)
                .to(tensor.dtype)
            )
        attention_lse = _main_scores(mq, mk, mask_mode).logsumexp(-1) - math.log(
            target_mass
        )
        main_lse.copy_(attention_lse.unsqueeze(1).float())
    return q, k, w, mq, mk, main_lse


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    mq: torch.Tensor,
    mk: torch.Tensor,
    main_lse: torch.Tensor,
    *,
    mask_mode: int = 0,
    target_mass: float = 1.0,
    invalid: bool = False,
):
    options = dict(layout_q="BSND", layout_k="BSND", mask_mode=mask_mode)
    if invalid:
        target = torch.empty(
            (*q.shape[:2], 1, k.shape[1]), dtype=torch.float32, device=q.device
        )
        lse = torch.empty(
            (q.shape[0], 1, q.shape[1]), dtype=torch.float32, device=q.device
        )
        try:
            dense_lightning_indexer_kl_loss_grad(q, k, w, target, lse, **options)
        except ValueError as exc:
            return torch.tensor(
                ["mask_mode" in str(exc)], dtype=torch.bool, device=q.device
            )
        return torch.zeros(1, dtype=torch.bool, device=q.device)
    l1_metadata = sparse_flash_mla_softmax_l1_norm_metadata(mq, mk, **options)
    lse_metadata = dense_lightning_indexer_softmax_lse_v2_metadata(q, k, **options)
    grad_metadata = dense_lightning_indexer_kl_loss_grad_metadata(q, k, **options)
    target_probabilities = sparse_flash_mla_softmax_l1_norm(
        mq,
        mk,
        main_lse,
        metadata=l1_metadata,
        softmax_scale=1 / math.sqrt(mq.shape[-1]),
        **options,
    )
    lse = dense_lightning_indexer_softmax_lse_v2(
        q, k, w, metadata=lse_metadata, **options
    )
    return dense_lightning_indexer_kl_loss_grad(
        q, k, w, target_probabilities, lse, metadata=grad_metadata, **options
    )


def golden(
    q, k, w, mq, mk, main_lse, *, mask_mode=0, target_mass=1.0, invalid=False, **_
):
    if invalid:
        return torch.ones(1, dtype=torch.bool)
    original_dtype = q.dtype
    q, k, w = q.cpu().double(), k[:, :, 0].cpu().double(), w.cpu().double()
    main_scores = _main_scores(mq, mk, mask_mode)
    attention_lse = main_lse[:, 0, :, :, None].cpu().double()
    target = torch.where(
        attention_lse.isfinite(), (main_scores - attention_lse).exp(), 0
    ).mean(2)
    head_scores = torch.einsum("bqhd,bkd->bqhk", q, k)
    logits = (head_scores.relu() * w.unsqueeze(-1)).sum(2, keepdim=True)
    valid_keys = _mask(q, k, mask_mode)
    logits = logits.masked_fill(~valid_keys, -torch.inf)
    indexer_probabilities = torch.where(valid_keys, logits.softmax(-1), 0).squeeze(2)
    logits_gradient = target.sum(-1, keepdim=True) * indexer_probabilities - target
    # Match the score-gradient dtype consumed by the two Cube projections.
    score_gradient = (
        (logits_gradient.unsqueeze(2) * w.unsqueeze(-1) * (head_scores > 0))
        .to(original_dtype)
        .double()
    )
    dq = torch.einsum("bqhk,bkd->bqhd", score_gradient, k).to(original_dtype)
    dk = (
        torch.einsum("bqhk,bqhd->bkd", score_gradient, q)
        .unsqueeze(2)
        .to(original_dtype)
    )
    dw = (head_scores.relu() * logits_gradient.unsqueeze(2)).sum(-1).float()
    return dq, dk, dw, indexer_probabilities.unsqueeze(2).float()


class LigTestSpec:
    customize_inputs = staticmethod(customize_inputs)
    golden = staticmethod(golden)
    tolerance = {
        "float16": {"standard": "mix_tolerance", "atol": 1e-5, "rtol": 2e-3},
        "bfloat16": {"standard": "mix_tolerance", "atol": 1e-5, "rtol": 1e-2},
        "float32": {"standard": "mix_tolerance", "atol": 1e-5, "rtol": 1e-5},
        "bool": {"standard": "binary_equal"},
    }


__spec__ = {"dsl_lig_cases.run": "LigTestSpec"}
