# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TTK adapter and FP64 golden for the dense indexer LSE."""

from typing import Optional

import torch

from samples.attention.dense_lightning_indexer_softmax_lse_v2.dense_lightning_indexer_softmax_lse_v2 import (
    dense_lightning_indexer_softmax_lse_v2,
    dense_lightning_indexer_softmax_lse_v2_metadata,
)


def _options(q, layout, mask_mode, cmp_ratio, q_offsets, k_offsets, residual):
    options = dict(
        layout_q=layout, layout_k=layout, mask_mode=mask_mode, cmp_ratio=cmp_ratio
    )
    for name, values in (
        ("cu_seq_lens_q", q_offsets),
        ("cu_seq_lens_k", k_offsets),
        ("cmp_residual_k", residual),
    ):
        if values is not None:
            options[name] = torch.tensor(values, dtype=torch.int32, device=q.device)
    return options


def run(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    *,
    layout: str = "BSND",
    mask_mode: int = 0,
    cmp_ratio: int = 1,
    q_offsets: Optional[list[int]] = None,
    k_offsets: Optional[list[int]] = None,
    residual: Optional[list[int]] = None,
    invalid: bool = False,
):
    options = _options(q, layout, mask_mode, cmp_ratio, q_offsets, k_offsets, residual)
    if invalid:
        try:
            dense_lightning_indexer_softmax_lse_v2(q, k, w, **options)
        except ValueError as exc:
            return torch.tensor(
                ["mask_mode" in str(exc)], dtype=torch.bool, device=q.device
            )
        return torch.zeros(1, dtype=torch.bool, device=q.device)
    metadata = dense_lightning_indexer_softmax_lse_v2_metadata(q, k, **options)
    return dense_lightning_indexer_softmax_lse_v2(q, k, w, metadata=metadata, **options)


def golden(
    q,
    k,
    w,
    *,
    layout="BSND",
    mask_mode=0,
    cmp_ratio=1,
    q_offsets=None,
    k_offsets=None,
    residual=None,
    invalid=False,
    **_,
):
    if invalid:
        return torch.ones(1, dtype=torch.bool)
    q, k, w = q.cpu().double(), k.cpu().double(), w.cpu().double()
    if layout == "BSND":
        q_offsets = tuple(range(0, (q.shape[0] + 1) * q.shape[1], q.shape[1]))
        k_offsets = tuple(range(0, (k.shape[0] + 1) * k.shape[1], k.shape[1]))
    q_flat = q.reshape(-1, *q.shape[-2:])
    k_flat = k.reshape(-1, k.shape[-1])
    weights = w.reshape(q_flat.shape[:-1])
    lse = torch.full((q_flat.shape[0],), torch.finfo(torch.float32).min)
    for batch, (q_start, q_end, k_start, k_end) in enumerate(
        zip(q_offsets, q_offsets[1:], k_offsets, k_offsets[1:])
    ):
        head_scores = torch.einsum(
            "qhd,kd->qhk", q_flat[q_start:q_end], k_flat[k_start:k_end]
        )
        logits = (head_scores.relu() * weights[q_start:q_end, :, None]).sum(dim=1)
        for query_index, row_logits in enumerate(logits):
            valid_keys = k_end - k_start
            if mask_mode == 3:
                before_compression = valid_keys * cmp_ratio + (
                    0 if residual is None else residual[batch]
                )
                valid_keys = max(
                    0,
                    (before_compression - (q_end - q_start) + query_index + 1)
                    // cmp_ratio,
                )
            if valid_keys:
                lse[q_start + query_index] = row_logits[:valid_keys].logsumexp(dim=0)
    return (
        lse.reshape(q.shape[0], 1, q.shape[1]) if layout == "BSND" else lse.unsqueeze(0)
    )


class LseTestSpec:
    golden = staticmethod(golden)
    tolerance = {
        "float32": {"standard": "mix_tolerance", "atol": 1e-5, "rtol": 1e-5},
        "bool": {"standard": "binary_equal"},
    }


__spec__ = {"dsl_lse_cases.run": "LseTestSpec"}
