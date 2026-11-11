# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Independent reference/cache producer for standalone backward testing."""

import torch


def forward_cache(hidden, weight):
    logits = hidden.float() @ weight.float().T
    maximum = logits.amax(1)
    denominator = (logits - maximum[:, None]).exp().sum(1)
    return maximum, denominator


def autograd_weight_gradient(
    hidden, weight, labels, alpha, grad_output, ignore_index=-100
):
    w = weight.float().detach().requires_grad_(True)
    logits = hidden.float() @ w.T
    loss = (
        torch.nn.functional.cross_entropy(
            logits, labels, reduction="sum", ignore_index=ignore_index
        )
        / alpha
    )
    return torch.autograd.grad(loss, w, grad_outputs=grad_output)[0]


def tiled_weight_gradient(
    hidden,
    weight,
    labels,
    alpha,
    maximum,
    denominator,
    grad_output,
    token_tile=32,
    vocab_tile=128,
    ignore_index=-100,
):
    """CPU model of low-precision g conversion and fp32 partial accumulation."""
    n, _ = hidden.shape
    v, _ = weight.shape
    result = torch.empty_like(weight)
    for vs in range(0, v, vocab_tile):
        ve = min(v, vs + vocab_tile)
        accum = torch.zeros((ve - vs, hidden.shape[1]), dtype=torch.float32)
        for ns in range(0, n, token_tile):
            ne = min(n, ns + token_tile)
            logits = hidden[ns:ne].float() @ weight[vs:ve].float().T
            g = (logits - maximum[ns:ne, None]).exp() / denominator[ns:ne, None]
            kept = labels[ns:ne] != ignore_index
            # Replace ignored INT64 extrema before subtraction to avoid wrap.
            target = (
                torch.where(kept, labels[ns:ne], torch.zeros_like(labels[ns:ne])) - vs
            )
            valid = kept & (target >= 0) & (target < ve - vs)
            rows = torch.arange(ne - ns)[valid]
            g[rows, target[valid]] -= 1
            g[~kept] = 0
            g = (g / alpha).to(hidden.dtype)
            accum += g.float().T @ hidden[ns:ne].float()
        result[vs:ve] = (accum * grad_output).to(weight.dtype)
    return result
