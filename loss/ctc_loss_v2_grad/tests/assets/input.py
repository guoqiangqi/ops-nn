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
"""
TTK kernel input generator for CTCLossV2Grad (arch35 / Ascend950).

【为何需要自定义输入生成】
CTCLossV2Grad 的两个输入 neg_log_likelihood 与 log_alpha 是 CTC【前向】的中间产物，
彼此以及与 (log_probs, targets, lengths, blank) 之间存在严格数学约束——随机填充会
让反向公式 grad=(exp(lp)-exp(res+nll-lp))*grad_out 中的 `res+nll-lp` 完全失真，
真值与 kernel 都会算出无意义结果，无法形成有效比对。

因此本插件用【同一次合法前向】产生 nll/log_alpha：
    nll, log_alpha = torch.ops.aten._ctc_loss(log_probs, targets, input_lengths,
                                              target_lengths, blank, zero_infinity)
再连同（重新生成为合法值的）log_probs/targets/grad_out 一起，按 def.cpp 顺序返回，
覆盖框架的随机初值，确保 golden 与 kernel 观测到完全一致且自洽的输入。

【确定性】seed = md5(testcase_name)，与 kernel/golden 观测同一组输入、可复现。

【长度来源】input_lengths/target_lengths 经 CSV `attributes` 以确定 tuple 注入
（pickup_by_names），抵达本插件时已是确定值，直接采用；不再随机。

"""

import hashlib
import numpy as np

# kernel/GEIR 入口必需配套插件：golden.py 不声明 customize_inputs，需与本文件一起登记。
__input__ = {"kernel": {"ctc_loss_v2_grad": "ctc_loss_v2_grad_input"}}


def _seed_from_name(name):
    return int(hashlib.md5(str(name).encode()).hexdigest(), 16) % (2**32)


def _int_list(arr):
    return [int(x) for x in np.asarray(arr).reshape(-1).tolist()]


def ctc_loss_v2_grad_input(
    grad_out,
    log_probs,
    targets,
    input_lengths,
    target_lengths,
    neg_log_likelihood,
    log_alpha,
    *,
    blank=0,
    reduction="mean",
    zero_infinity=False,
    **kwargs,
):
    """按 def.cpp 顺序生成 CTCLossV2Grad 的 7 个输入，保证 nll/log_alpha 与前向自洽。

    返回值 dtype/shape 必须与 CSV input_shapes/input_dtypes 完全一致：
        grad_out(N,), log_probs(T,N,C), targets(N,S), input_lengths(N,),
        target_lengths(N,), neg_log_likelihood(N,), log_alpha(N,T,2*S+1)
    其中 S = targets.shape[1] = max(target_lengths)。
    """
    import torch

    name = kwargs.get("testcase_name", "ctc_loss_v2_grad")
    rng = np.random.default_rng(_seed_from_name(name))

    lp_arr = np.asarray(log_probs)
    tgt_arr = np.asarray(targets)
    T, N, C = int(lp_arr.shape[0]), int(lp_arr.shape[1]), int(lp_arr.shape[2])

    lp_dtype = lp_arr.dtype  # 浮点声明 dtype（fp32/fp16/bf16）
    tgt_dtype = tgt_arr.dtype  # 整型声明 dtype（int32/int64）
    grad_out_dtype = np.asarray(grad_out).dtype
    nll_dtype = np.asarray(neg_log_likelihood).dtype
    la_dtype = np.asarray(log_alpha).dtype

    # ---- 长度：采用注入的确定值；缺省则退化为合法构造 ----
    il = _int_list(input_lengths)
    tl = _int_list(target_lengths)
    if len(il) != N:
        il = [T] * N
    # 0 是合法边界（kernel 有 inputLength==0 跳过分支），必须原样保留；
    # 不能因任一 batch 为 0 就把整组改为 [T]*N。
    il = [max(0, min(int(v), T)) for v in il]

    # targets 形状 (N, S)；S 取列宽（= max(target_lengths)）
    if tgt_arr.ndim == 2:
        S = int(tgt_arr.shape[1])
    else:
        S = int(max(tl)) if tl else 0
    if len(tl) != N:
        tl = [min(S, il_i) for il_i in il]
    tl = [max(0, min(int(v), S)) for v in tl]  # 0 <= target_length <= S

    # ---- log_probs：随机张量做 log_softmax(dim=2) 得到合法对数概率 ----
    raw = rng.standard_normal((T, N, C)).astype(np.float32)
    lp_t = torch.log_softmax(torch.from_numpy(raw), dim=2)  # (T,N,C) fp32

    # ---- targets：采样合法标签；zero_infinity=False 时限制相邻重复数不超过 il-tl ----
    # 约束前移到标签构造，避免用随机标签的结果否决 CSV 合法长度。仅当 CSV 本身
    # 不可行（tl>il，或可用标签数不足以满足预算）时确定性报错。
    enforce_feasible = not bool(zero_infinity)
    tgt_2d = np.zeros((N, S), dtype=np.int64)
    if C > 1 and S > 0:
        pool = np.array([c for c in range(C) if c != int(blank)], dtype=np.int64)
        for r in range(N):
            t_len = int(tl[r])
            budget = int(il[r]) - t_len
            if enforce_feasible and budget < 0:
                raise ValueError(
                    f"CTC 输入不可行：batch {r} target_length={t_len} > "
                    f"input_length={il[r]}；请修正 CSV 长度。"
                )
            if t_len > 0:
                if enforce_feasible:
                    seq = np.empty(t_len, dtype=np.int64)
                    seq[0] = pool[rng.integers(0, len(pool))]
                    repeats = 0
                    for i in range(1, t_len):
                        if len(pool) > 1 and repeats < budget and rng.random() < 0.25:
                            seq[i] = seq[i - 1]
                            repeats += 1
                        elif len(pool) > 1:
                            choices = pool[pool != seq[i - 1]]
                            seq[i] = choices[rng.integers(0, len(choices))]
                        else:
                            seq[i] = seq[i - 1]
                            repeats += 1
                    if repeats > budget:
                        raise ValueError(
                            f"CTC 输入不可行：batch {r} 在 C={C}、blank={blank} 下"
                            f"只有 {len(pool)} 个可用标签，target_length={t_len} 至少"
                            f"需要 {repeats} 个相邻重复，但 il-tl={budget}；请调整 C 或长度。"
                        )
                else:
                    seq = pool[rng.integers(0, len(pool), size=t_len)]
                tgt_2d[r, :t_len] = seq
            if S > t_len:
                tgt_2d[r, t_len:] = pool[rng.integers(0, len(pool), size=S - t_len)]
    elif S > 0:
        # C==1：只有 blank，标签只能填 0，相邻重复数固定为 tl-1。
        if enforce_feasible:
            for r in range(N):
                t_len = int(tl[r])
                budget = int(il[r]) - t_len
                if budget < max(t_len - 1, 0):
                    raise ValueError(
                        f"CTC 输入不可行：batch {r} 在 C=1 下标签全为 blank，"
                        f"target_length={t_len} 至少需要 {max(t_len - 1, 0)} 个相邻重复，"
                        f"但 il-tl={budget}；请调整长度或 C。"
                    )
        tgt_2d[:, :] = 0
    tgt_i64 = torch.from_numpy(tgt_2d)

    # ---- 前向：产生与输入自洽的 nll / log_alpha ----
    # N==0：aten 前向会报 "log_probs tensor must not be empty"，但算子契约支持空 batch；
    # 直接给出空中间量，避免参考侧阻断零尺寸用例。
    exp_last = 2 * S + 1
    if N == 0:
        nll_t = torch.empty((0,), dtype=torch.float32)
        la_t = torch.full((0, T, exp_last), float("-inf"), dtype=torch.float32)
    else:
        nll_t, la_t = torch.ops.aten._ctc_loss(
            lp_t, tgt_i64, il, tl, int(blank), bool(zero_infinity)
        )

    # log_alpha 第三维应为 2*S+1；如与声明不符则对齐（一般恒等）
    la_np = la_t.numpy().astype(np.float32)
    if la_np.shape[-1] != exp_last:
        fixed = np.full((N, T, exp_last), -np.inf, dtype=np.float32)
        m = min(exp_last, la_np.shape[-1])
        fixed[:, :, :m] = la_np[:, :, :m]
        la_np = fixed

    # aten 只初始化 t < input_length 且 s < 2*target_length+1 的区域；其余位置按
    # 不可达状态填 -inf，避免把分配器遗留数据下发给设备/golden（与 golden 侧一致）。
    for b in range(N):
        valid_s = 2 * int(tl[b]) + 1
        if valid_s < exp_last:
            la_np[b, :, valid_s:] = -np.inf
        la_np[b, int(il[b]) :, :] = -np.inf

    # ---- grad_out：逐 batch 非均匀上游梯度 ----
    go_np = rng.uniform(-1.0, 1.0, size=(N,)).astype(np.float32)

    # ---- 按声明 dtype 落地 ----
    def cast(arr, dt):
        return np.asarray(arr).astype(dt, copy=False)

    out_grad_out = cast(go_np, grad_out_dtype)
    out_log_probs = cast(lp_t.numpy(), lp_dtype)

    # targets 必须与声明 rank 一致：1 维为 sum(target_lengths) 的未填充拼接序列；
    # 恒返回 (N,S) 会让设备按 flat offset、golden 按第 b 行读取不同的标签。
    if tgt_arr.ndim == 1:
        concat_len = int(sum(tl))
        if int(tgt_arr.shape[0]) != concat_len:
            raise ValueError(
                f"1 维 targets 声明长度 {int(tgt_arr.shape[0])} 与 "
                f"sum(target_lengths)={concat_len} 不一致；请修正 CSV 声明，"
                f"否则设备与 golden 将读取不同的标签布局。"
            )
        out_targets = cast(
            np.concatenate([tgt_2d[b, : tl[b]] for b in range(N)])
            if N
            else np.empty(0, dtype=np.int64),
            tgt_dtype,
        )
    else:
        out_targets = cast(tgt_2d, tgt_dtype)
    out_input_lengths = cast(np.asarray(il), np.asarray(input_lengths).dtype)
    out_target_lengths = cast(np.asarray(tl), np.asarray(target_lengths).dtype)
    out_nll = cast(nll_t.numpy(), nll_dtype)
    out_log_alpha = cast(la_np, la_dtype)

    return [
        out_grad_out,
        out_log_probs,
        out_targets,
        out_input_lengths,
        out_target_lengths,
        out_nll,
        out_log_alpha,
    ]
