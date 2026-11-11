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
    reference_weight = weight.float().detach().requires_grad_(True)
    logits = hidden.float() @ reference_weight.T
    loss = (
        torch.nn.functional.cross_entropy(
            logits, labels, reduction="sum", ignore_index=ignore_index
        )
        * alpha
    )
    return torch.autograd.grad(loss, reference_weight, grad_outputs=grad_output)[0]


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
    num_tokens, _ = hidden.shape
    vocab_size, _ = weight.shape
    result = torch.empty_like(weight)
    for vocab_begin in range(0, vocab_size, vocab_tile):
        vocab_end = min(vocab_size, vocab_begin + vocab_tile)
        weight_accumulator = torch.zeros(
            (vocab_end - vocab_begin, hidden.shape[1]), dtype=torch.float32
        )
        for token_begin in range(0, num_tokens, token_tile):
            token_end = min(num_tokens, token_begin + token_tile)
            logits = (
                hidden[token_begin:token_end].float()
                @ weight[vocab_begin:vocab_end].float().T
            )
            logits_gradient = (
                logits - maximum[token_begin:token_end, None]
            ).exp() / denominator[token_begin:token_end, None]
            valid_tokens = labels[token_begin:token_end] != ignore_index
            # Replace ignored INT64 extrema before subtraction to avoid wrap.
            target = (
                torch.where(
                    valid_tokens,
                    labels[token_begin:token_end],
                    torch.zeros_like(labels[token_begin:token_end]),
                )
                - vocab_begin
            )
            valid = valid_tokens & (target >= 0) & (target < vocab_end - vocab_begin)
            rows = torch.arange(token_end - token_begin)[valid]
            logits_gradient[rows, target[valid]] -= 1
            logits_gradient[~valid_tokens] = 0
            logits_gradient = (logits_gradient * alpha).to(hidden.dtype)
            weight_accumulator += (
                logits_gradient.float().T @ hidden[token_begin:token_end].float()
            )
        result[vocab_begin:vocab_end] = (weight_accumulator * grad_output).to(
            weight.dtype
        )
    return result
