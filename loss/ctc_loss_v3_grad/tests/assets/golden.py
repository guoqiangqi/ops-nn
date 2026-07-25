#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import torch
import numpy as np

__golden__ = {"kernel": {"ctc_loss_v3_grad": "__golden_ctc_loss_v3_grad"}}

_NEG_INF = -float("inf")


def _build_target_prime(targets, target_lengths, blank, alpha_length, batch_size):
    tp = torch.full((batch_size, alpha_length), blank, dtype=torch.int64)
    if batch_size == 0 or alpha_length == 0:
        return tp
    targets_flat = targets.reshape(-1).to(torch.int64)
    if targets.dim() == 2:
        s_dim_range = targets.shape[1]
        offsets = s_dim_range * torch.arange(batch_size, dtype=torch.int64)
    else:
        offsets = torch.cat(
            (
                torch.zeros(1, dtype=torch.int64),
                torch.cumsum(target_lengths[:-1], dim=0),
            )
        ).to(torch.int64)
    odd_s = torch.arange(1, alpha_length, 2, dtype=torch.int64)
    if odd_s.numel() == 0:
        return tp
    k = odd_s // 2
    valid = k[None, :] < target_lengths[:, None]
    idx = offsets[:, None] + k[None, :]
    idx = torch.where(valid, idx, torch.zeros_like(idx))
    vals = targets_flat[idx] if targets_flat.numel() > 0 else torch.zeros_like(idx)
    tp[:, odd_s] = torch.where(valid, vals, torch.tensor(blank, dtype=torch.int64))
    return tp


def __golden_ctc_loss_v3_grad(
    grad_out,
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    neg_log_likelihood,
    log_alpha,
    **kwargs,
):
    blank = int(kwargs.get("blank", 0))
    zero_infinity = bool(kwargs.get("zero_infinity", False))
    out_dtype = np.asarray(log_probs).dtype

    # Convert to torch float32 for computation
    grad_out_t = torch.as_tensor(
        np.asarray(grad_out).astype(np.float32), dtype=torch.float32
    ).reshape(-1)
    log_probs_t = torch.as_tensor(
        np.asarray(log_probs).astype(np.float32), dtype=torch.float32
    )
    log_alpha_t = torch.as_tensor(
        np.asarray(log_alpha).astype(np.float32), dtype=torch.float32
    )
    nll_t = torch.as_tensor(
        np.asarray(neg_log_likelihood).astype(np.float32), dtype=torch.float32
    ).reshape(-1)
    il = torch.as_tensor(
        np.asarray(input_lengths).astype(np.int64), dtype=torch.int64
    ).reshape(-1)
    tl = torch.as_tensor(
        np.asarray(target_lengths).astype(np.int64), dtype=torch.int64
    ).reshape(-1)
    targets_t = torch.as_tensor(np.asarray(targets).astype(np.int64), dtype=torch.int64)

    T, N, C = log_probs_t.shape
    alpha_length = log_alpha_t.shape[2]
    grad = torch.zeros((T, N, C), dtype=torch.float32)
    if T == 0 or N == 0 or C == 0:
        return [grad.numpy().astype(out_dtype)]

    tp = _build_target_prime(targets_t, tl, blank, alpha_length, N)
    s_idx = torch.arange(alpha_length, dtype=torch.int64)
    active_b = ~(zero_infinity & (nll_t == float("inf")))
    tl_col = tl[:, None]
    in_alpha = s_idx[None, :] < 2 * tl_col + 1
    tp_pad = torch.cat([tp, torch.full((N, 2), blank, dtype=torch.int64)], dim=1)
    have_three = (
        in_alpha
        & (tl_col > 0)
        & (s_idx[None, :] < 2 * tl_col - 1)
        & (tp_pad[:, 2 : alpha_length + 2] != tp)
    )

    lb_next = torch.full((N, alpha_length), _NEG_INF, dtype=torch.float32)

    for t in range(T - 1, -1, -1):
        lb_cur = torch.full((N, alpha_length), _NEG_INF, dtype=torch.float32)
        init_mask = (il - 1 == t) & (il > 0)
        init_rows = torch.nonzero(init_mask).squeeze(-1)
        if init_rows.numel() > 0:
            for b_idx in range(init_rows.numel()):
                b = init_rows[b_idx].item()
                tlb = tl[b].item()
                if 2 * tlb < alpha_length:
                    lb_cur[b, 2 * tlb] = log_probs_t[t, b, blank]
                if 2 * tlb - 1 >= 0:
                    lb_cur[b, 2 * tlb - 1] = log_probs_t[
                        t, b, tp[b, 2 * tlb - 1].item()
                    ]

        rec = (t < il - 1) & (il > 0)
        if rec.any():
            pad = torch.cat(
                [lb_next, torch.full((N, 2), _NEG_INF, dtype=torch.float32)], dim=1
            )
            lb1 = lb_next
            lb2 = torch.where(
                s_idx[None, :] < 2 * tl_col,
                pad[:, 1 : alpha_length + 1],
                torch.tensor(_NEG_INF),
            )
            lb3 = torch.where(
                have_three, pad[:, 2 : alpha_length + 2], torch.tensor(_NEG_INF)
            )
            lbmax = torch.maximum(torch.maximum(lb1, lb2), lb3)
            lbmax = torch.where(torch.isneginf(lbmax), torch.zeros_like(lbmax), lbmax)
            acc = (
                torch.exp(lb1 - lbmax) + torch.exp(lb2 - lbmax) + torch.exp(lb3 - lbmax)
            )
            lp_tp = torch.gather(log_probs_t[t], 1, tp)
            with torch.no_grad():
                val = torch.log(acc) + lbmax + lp_tp
            lb_cur = torch.where(rec[:, None] & in_alpha, val, lb_cur)

        lcab = torch.full((N, C), _NEG_INF, dtype=torch.float32)
        last_mask = (il - 1 == t) & active_b
        last_rows = torch.nonzero(last_mask).squeeze(-1)
        if last_rows.numel() > 0:
            for b_idx in range(last_rows.numel()):
                b = last_rows[b_idx].item()
                tlb = tl[b].item()
                ctp = blank
                lcab[b, ctp] = log_alpha_t[b, t, 2 * tlb] + log_probs_t[t, b, ctp]
                if tlb > 0:
                    ctp = tp[b, 2 * tlb - 1].item()
                    lcab[b, ctp] = (
                        log_alpha_t[b, t, 2 * tlb - 1] + log_probs_t[t, b, ctp]
                    )

        upd = (t < il - 1) & (t < il) & active_b
        if upd.any():
            m = upd[:, None] & in_alpha
            if m.any():
                bb, ss = torch.nonzero(m, as_tuple=True)
                v = (log_alpha_t[bb, t, ss] + lb_cur[bb, ss]).to(torch.float32)
                flat = bb * C + tp[bb, ss]
                mx = torch.full((N * C,), _NEG_INF, dtype=torch.float32)
                mx.scatter_reduce_(0, flat, v, reduce="amax", include_self=True)
                sel = mx[flat]
                contrib = torch.where(
                    torch.isneginf(sel), torch.zeros_like(sel), torch.exp(v - sel)
                )
                acc = torch.zeros(N * C, dtype=torch.float32)
                acc.scatter_add_(0, flat, contrib)
                with torch.no_grad():
                    res = torch.where(
                        acc > 0, torch.log(acc) + mx, torch.full_like(mx, _NEG_INF)
                    )
                lcab = res.reshape(N, C)

        rows = (t < il) & active_b
        if rows.any():
            lp = log_probs_t[t]
            g = (torch.exp(lp) - torch.exp(lcab + nll_t[:, None] - lp)) * grad_out_t[
                :, None
            ]
            grad[t] = torch.where(rows[:, None], g, torch.zeros_like(g))

        lb_next = lb_cur

    return [grad.numpy().astype(out_dtype)]
