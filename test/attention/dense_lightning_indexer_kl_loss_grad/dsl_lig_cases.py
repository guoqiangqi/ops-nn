# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under the CANN Open Software License Agreement Version 2.0.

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


def _main_scores(a, b, mask_mode):
    scale = 1 / math.sqrt(a.shape[-1])
    scores = torch.einsum("bqhd,bkd->bqhk", a.cpu().double(), b[:, :, 0].cpu().double()) * scale
    return scores.masked_fill(~_mask(a, b, mask_mode), -torch.inf)


def _mask(q, k, mask_mode):
    width = k.shape[1]
    lengths = torch.full((q.shape[1],), width)
    if mask_mode == 3:
        lengths += torch.arange(q.shape[1]) + 1 - q.shape[1]
    return torch.arange(width)[None, None, None, :] < lengths[None, :, None, None]


def customize_inputs(q, k, w, mq, mk, main_lse, *, mask_mode=0, target_mass=1.0, invalid=False, **_):
    if not invalid:
        # Match the activation scales in the paired reference and DSL comparison.
        generator = torch.Generator(device="cpu").manual_seed(20261127)
        for tensor in (q, k, mq, mk):
            tensor.copy_(torch.randn(tensor.shape, generator=generator).mul_(0.1).to(tensor.dtype))
        denominator = _main_scores(mq, mk, mask_mode).logsumexp(-1) - math.log(target_mass)
        main_lse.copy_(denominator.unsqueeze(1).float())
    return q, k, w, mq, mk, main_lse


def run(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, mq: torch.Tensor,
        mk: torch.Tensor, main_lse: torch.Tensor, *, mask_mode: int = 0,
        target_mass: float = 1.0, invalid: bool = False):
    opts = dict(layout_q="BSND", layout_k="BSND", mask_mode=mask_mode)
    if invalid:
        target = torch.empty((*q.shape[:2], 1, k.shape[1]), dtype=torch.float32, device=q.device)
        lse = torch.empty((q.shape[0], 1, q.shape[1]), dtype=torch.float32, device=q.device)
        try:
            dense_lightning_indexer_kl_loss_grad(q, k, w, target, lse, **opts)
        except ValueError as exc:
            return torch.tensor(["mask_mode" in str(exc)], dtype=torch.bool, device=q.device)
        return torch.zeros(1, dtype=torch.bool, device=q.device)
    l1_meta = sparse_flash_mla_softmax_l1_norm_metadata(mq, mk, **opts)
    lse_meta = dense_lightning_indexer_softmax_lse_v2_metadata(q, k, **opts)
    grad_meta = dense_lightning_indexer_kl_loss_grad_metadata(q, k, **opts)
    p = sparse_flash_mla_softmax_l1_norm(mq, mk, main_lse, metadata=l1_meta,
                                         softmax_scale=1 / math.sqrt(mq.shape[-1]), **opts)
    lse = dense_lightning_indexer_softmax_lse_v2(q, k, w, metadata=lse_meta, **opts)
    return dense_lightning_indexer_kl_loss_grad(q, k, w, p, lse, metadata=grad_meta, **opts)


def golden(q, k, w, mq, mk, main_lse, *, mask_mode=0, target_mass=1.0, invalid=False, **_):
    if invalid:
        return torch.ones(1, dtype=torch.bool)
    original_dtype = q.dtype
    q, k, w = q.cpu().double(), k[:, :, 0].cpu().double(), w.cpu().double()
    main_scores = _main_scores(mq, mk, mask_mode)
    denom = main_lse[:, 0, :, :, None].cpu().double()
    target = torch.where(denom.isfinite(), (main_scores - denom).exp(), 0).mean(2)
    dots = torch.einsum("bqhd,bkd->bqhk", q, k)
    logits = (dots.relu() * w.unsqueeze(-1)).sum(2, keepdim=True)
    keep = _mask(q, k, mask_mode)
    logits = logits.masked_fill(~keep, -torch.inf)
    y = torch.where(keep, logits.softmax(-1), 0).squeeze(2)
    delta = target.sum(-1, keepdim=True) * y - target
    grad = (delta.unsqueeze(2) * w.unsqueeze(-1) * (dots > 0)).to(original_dtype).double()
    dq = torch.einsum("bqhk,bkd->bqhd", grad, k).to(original_dtype)
    dk = torch.einsum("bqhk,bqhd->bkd", grad, q).unsqueeze(2).to(original_dtype)
    dw = (dots.relu() * delta.unsqueeze(2)).sum(-1).float()
    return dq, dk, dw, y.unsqueeze(2).float()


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
