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

"""Torch CPU golden and input plugin for CTCLossV3 forward."""

import numpy as np
import torch

__golden__ = {"kernel": {"ctc_loss_v3": "ctc_loss_v3_golden"}}
__input__ = {"kernel": {"ctc_loss_v3": "ctc_loss_v3_input"}}

NEG_INF = -float("inf")


def _as_3d_tensor(log_probs, dtype):
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    tensor = torch.as_tensor(np.asarray(log_probs).astype(np_dtype), dtype=dtype)
    if tensor.dim() == 2:
        tensor = tensor.reshape(tensor.shape[0], 1, tensor.shape[1])
    return tensor


def _target_offsets(targets, batch_size, target_lengths):
    if targets.dim() != 1:
        return [0] * batch_size
    offsets = []
    acc = 0
    for b in range(batch_size):
        offsets.append(acc)
        acc += int(target_lengths[b].item())
    return offsets


def _target_prime(targets, batch_idx, s_idx, offsets, blank):
    if (s_idx & 1) == 0:
        return blank
    label_idx = s_idx >> 1
    if targets.dim() == 2:
        return int(targets[batch_idx, label_idx].item())
    return int(targets[offsets[batch_idx] + label_idx].item())


def _logsumexp_scalars(vals):
    return torch.logsumexp(torch.stack(vals), dim=0)


def ctc_loss_v3_golden(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    *,
    blank=0,
    reduction="none",
    zero_infinity=False,
    **kwargs,
):
    out_dtype = np.asarray(log_probs).dtype
    lp = _as_3d_tensor(log_probs, torch.float64)
    target_t = torch.as_tensor(np.asarray(targets), dtype=torch.int64)
    input_len = torch.as_tensor(np.asarray(input_lengths), dtype=torch.int64).reshape(
        -1
    )
    target_len = torch.as_tensor(np.asarray(target_lengths), dtype=torch.int64).reshape(
        -1
    )

    time_steps, batch_size, _ = lp.shape
    max_target = int(torch.max(target_len).item()) if target_len.numel() else 0
    alpha_len = 2 * max_target + 1
    offsets = _target_offsets(target_t, batch_size, target_len)

    nll = torch.zeros((batch_size,), dtype=torch.float64)
    log_alpha = torch.full(
        (batch_size, time_steps, alpha_len), NEG_INF, dtype=torch.float64
    )
    blank = int(blank)

    for b in range(batch_size):
        input_t = int(input_len[b].item())
        target_l = int(target_len[b].item())
        if input_t == 0:
            log_likelihood = torch.tensor(
                0.0 if target_l == 0 else NEG_INF, dtype=torch.float64
            )
            nll[b] = (
                0.0
                if (zero_infinity and torch.isneginf(log_likelihood))
                else -log_likelihood
            )
            continue

        log_alpha[b, 0, 0] = lp[0, b, blank]
        if target_l > 0:
            label = _target_prime(target_t, b, 1, offsets, blank)
            log_alpha[b, 0, 1] = lp[0, b, label]

        for t in range(1, input_t):
            for s in range(2 * target_l + 1):
                cur_label = _target_prime(target_t, b, s, offsets, blank)
                vals = [log_alpha[b, t - 1, s]]
                if s > 0:
                    vals.append(log_alpha[b, t - 1, s - 1])
                if (
                    s > 1
                    and _target_prime(target_t, b, s - 2, offsets, blank) != cur_label
                ):
                    vals.append(log_alpha[b, t - 1, s - 2])
                log_alpha[b, t, s] = _logsumexp_scalars(vals) + lp[t, b, cur_label]

        l1 = log_alpha[b, input_t - 1, 2 * target_l]
        l2 = (
            log_alpha[b, input_t - 1, 2 * target_l - 1]
            if target_l > 0
            else torch.tensor(NEG_INF, dtype=torch.float64)
        )
        log_likelihood = _logsumexp_scalars([l1, l2])
        nll[b] = (
            0.0
            if (zero_infinity and torch.isneginf(log_likelihood))
            else -log_likelihood
        )

    return [
        nll.numpy().astype(out_dtype, copy=False),
        log_alpha.numpy().astype(out_dtype, copy=False),
    ]


def ctc_loss_v3_input(
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    *,
    blank=0,
    reduction="none",
    zero_infinity=False,
    **kwargs,
):
    out_dtype = np.asarray(log_probs).dtype
    lp3 = _as_3d_tensor(log_probs, torch.float64)
    time_steps, batch_size, classes = lp3.shape
    seed = abs(hash(str(kwargs.get("testcase_name", "ctc_loss_v3")))) % (2**31)
    generator = torch.Generator().manual_seed(seed)
    logits = (
        torch.randn(
            (time_steps, batch_size, classes), generator=generator, dtype=torch.float64
        )
        * 1.5
    )
    lp = torch.log_softmax(logits, dim=2).reshape(np.asarray(log_probs).shape)

    target_shape = np.asarray(targets).shape
    labels = torch.randint(
        0, max(classes - 1, 1), target_shape, generator=generator, dtype=torch.int64
    )
    blank = int(blank)
    labels = torch.where(labels >= blank, labels + 1, labels)
    labels = torch.clamp(labels, 0, classes - 1)
    return [
        lp.numpy().astype(out_dtype, copy=False),
        labels.numpy().astype(np.asarray(targets).dtype, copy=False),
        input_lengths,
        target_lengths,
    ]
