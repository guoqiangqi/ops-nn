#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""E2E golden spec for torch_npu.fused_linear_online_max_sum.

E2E 路径：入参为 torch.Tensor（CPU），返回 torch.Tensor 列表。
框架 (_to_numpy_result) 负责将 torch.Tensor 转为 numpy 供精度比对。
golden 逻辑移植自 geir_fused_linear_online_max_sum_golden.py，去掉 numpy 转换，
packbits 用纯 torch 实现替代 numpy.packbits + np.flip。
"""

import torch

# 精度规则：
# 1. golden：FP16/BF16 浮点输入在计算前全部升精度到 FP32（matmul 前完成），
#    后续 max/sub/exp/sum 全程 FP32；output[5] 仅在产出时降回输入 dtype。
# 2. third_party（class ThirdPartyImpl）：三方全程不升精度，以输入原生 dtype
#    计算，输出[5] 为原生 matmul 结果，供 cross_check（NPU误差/三方误差）判定。
#    e2e 属性为 snake_case，output_logits 取 vocab_parallel_logits_out_flag 或
#    return_logits 之或。
# Spec.tolerance 按 dtype 路由：output[5] 是唯一 fp16/bf16 输出 -> cross_check L1；
# float32 -> stat_rel_err(0.001)；int/uint -> binary_equal。远端 XPU 不可用时
# output[5] GOLDEN_FAILURE。


__spec__ = {"torch_npu.fused_linear_online_max_sum": "E2EFusedLinearOnlineMaxSumSpec"}


def _packbits_target_mask(target, vocab_start_index, vocab_end_index):
    bt = target.shape[0]
    pad_num = (bt + 7) // 8 * 8 - bt
    if pad_num > 0:
        target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
        mask_pad = (target_pad < vocab_start_index) | (target_pad >= vocab_end_index)
    else:
        mask_pad = (target < vocab_start_index) | (target >= vocab_end_index)
    tm = mask_pad.to(torch.uint8).reshape(-1, 8)
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=tm.device)
    return (tm * weights).sum(dim=1).to(torch.uint8)


class E2EFusedLinearOnlineMaxSumSpec:
    """E2E 流程 golden — 收到 torch.Tensor，返回 torch.Tensor 列表。"""

    @staticmethod
    def golden(input, weight, target, vocab_start_index=0, vocab_end_index=0,
               vocab_parallel_logits_out_flag=False, return_logits=False, **kwargs):
        output_logits = vocab_parallel_logits_out_flag or return_logits
        # matmul 在 float32 下计算，避免 fp16 精度损失
        vpl = torch.matmul(input.to(torch.float32), weight.t().to(torch.float32))
        logits_max_local = torch.max(vpl, dim=-1)[0]
        logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)

        # target mask: True 表示 target 不在 [vocab_start, vocab_end) 范围内
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target.clone() - vocab_start_index
        masked_target[target_mask] = 0

        # pad target 到 8 的倍数，便于 packbits
        bt = target.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocab_start_index) | (target_pad >= vocab_end_index)
        else:
            target_mask_pad = target_mask.clone()

        # packbits 的纯 torch 实现（替代 numpy packbits + flip）
        # 原始 geir: tm (N,8) uint8 → np.flip → np.packbits(MSB first)
        # np.packbits(bitorder='big') 对 [a0..a7] 得 a0*128+..+a7*1
        # flip 后 [b7..b0] → b7*128+..+b0*1
        # 等价: tm[i]*1 + tm[i+1]*2 + ... + tm[i+7]*128
        tm = target_mask_pad.to(torch.uint8).reshape(-1, 8)
        weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=tm.device)
        target_mask_out = (tm * weights).sum(dim=1).to(torch.uint8)

        # gather predicted logits
        partition_vocab_size = vpl.size()[-1]
        logits_2d = logits_sub.view(-1, partition_vocab_size)
        masked_target_1d = masked_target.view(-1)
        arange_1d = torch.arange(start=0, end=logits_2d.size()[0], device=input.device)
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0

        # sum of exp
        logits_exp = torch.exp(logits_sub)
        sum_exp_logits = torch.sum(logits_exp, dim=-1)

        results = [
            logits_max_local.to(torch.float32),
            sum_exp_logits.to(torch.float32),
            predicted_logits.to(torch.float32),
            target_mask_out,
            masked_target,
        ]
        if output_logits:
            results.append(vpl.to(input.dtype))
        else:
            # optional 输出未请求：golden 返回 None 占位 -> 框架比对按 SUPPRESSED 放行
            # （返回空 tensor 会与 NPU 侧 None 槽位形成 NO_OUTPUT 误判）
            results.append(None)
        return results

    class ThirdPartyImpl:
        """GPU 三方参考实现（类形式）。三方不升精度：全程以输入原生 dtype
        （fp16/bf16）计算，供 cross_check 比值判定。"""

        def __init__(self, vocab_start_index=0, vocab_end_index=0,
                     vocab_parallel_logits_out_flag=False, return_logits=False, **kwargs):
            self.vocab_start_index = vocab_start_index
            self.vocab_end_index = vocab_end_index
            self.output_logits = vocab_parallel_logits_out_flag or return_logits

        def __call__(self, input, weight, target, **kwargs):
            vpl = torch.matmul(input, weight.t())
            logits_max_local = torch.max(vpl, dim=-1)[0]
            logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
            target_mask = (target < self.vocab_start_index) | (target >= self.vocab_end_index)
            masked_target = target.clone() - self.vocab_start_index
            masked_target[target_mask] = 0
            target_mask_out = _packbits_target_mask(target, self.vocab_start_index, self.vocab_end_index)
            partition_vocab_size = vpl.size()[-1]
            logits_2d = logits_sub.view(-1, partition_vocab_size)
            masked_target_1d = masked_target.view(-1)
            arange_1d = torch.arange(start=0, end=logits_2d.size()[0], device=vpl.device)
            predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
            predicted_logits = predicted_logits_1d.view_as(target)
            predicted_logits[target_mask] = 0.0
            logits_exp = torch.exp(logits_sub)
            sum_exp_logits = torch.sum(logits_exp, dim=-1)
            results = [
                logits_max_local,
                sum_exp_logits,
                predicted_logits,
                target_mask_out,
                masked_target,
            ]
            if self.output_logits:
                results.append(vpl)          # 原生 dtype，无需 cast
            else:
                results.append(torch.empty(0, dtype=vpl.dtype))
            return results

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float32": {"standard": "stat_rel_err", "threshold": 0.001},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "uint8": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
