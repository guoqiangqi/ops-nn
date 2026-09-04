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
import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as ml_bfloat16
except ImportError:
    ml_bfloat16 = None


def _to_numpy(tensor):
    if tensor.dtype == torch.bfloat16 and ml_bfloat16 is not None:
        return tensor.view(torch.int16).numpy().view(ml_bfloat16)
    return tensor.numpy()


def _from_numpy(arr):
    if ml_bfloat16 is not None and arr.dtype == ml_bfloat16:
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


# 精度规则：
# 1. golden：FP16/BF16 浮点输入在计算前全部升精度到 FP32（matmul 前完成），
#    后续 max/sub/exp/sum 全程 FP32；output[5] 仅在产出时降回输入 dtype。
# 2. third_party（class ThirdPartyImpl）：三方全程不升精度，以输入原生 dtype
#    计算，输出[5] 为原生 matmul 结果，供 cross_check（NPU误差/三方误差）判定。
# Spec.tolerance 按 dtype 路由：output[5] 是唯一 fp16/bf16 输出 -> cross_check L1；
# float32 -> stat_rel_err(0.001)；int/uint -> binary_equal。远端 XPU 不可用时
# output[5] GOLDEN_FAILURE。


def _packbits_target_mask(target, vocab_start_index, vocab_end_index):
    bt = target.shape[0]
    pad_num = (bt + 7) // 8 * 8 - bt
    if pad_num > 0:
        target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
        mask_pad = (target_pad < vocab_start_index) | (target_pad >= vocab_end_index)
    else:
        mask_pad = (target < vocab_start_index) | (target >= vocab_end_index)
    tm_uint8 = mask_pad.to(torch.uint8).cpu().numpy().reshape([-1, 8])
    tm_flip = np.flip(tm_uint8, axis=1)
    return np.packbits(tm_flip, axis=1).reshape(-1).astype(np.uint8)


__spec__ = {"fused_linear_online_max_sum": "FusedLinearOnlineMaxSumKernelSpec"}


class FusedLinearOnlineMaxSumKernelSpec:
    @staticmethod
    def golden(input, weight, target, vocab_start_index=0, vocab_end_index=0,
               vocab_parallel_logits_out_flag=False, **kwargs):
        input_t = _from_numpy(input)
        weight_t = _from_numpy(weight)
        target_t = _from_numpy(target)
        vpl = torch.matmul(input_t.to(torch.float32), weight_t.t().to(torch.float32))
        logits_max_local = torch.max(vpl, dim=-1)[0]
        logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
        target_mask = (target_t < vocab_start_index) | (target_t >= vocab_end_index)
        masked_target = target_t.clone() - vocab_start_index
        masked_target[target_mask] = 0
        bt = target_t.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target_t, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocab_start_index) | (target_pad >= vocab_end_index)
        else:
            target_mask_pad = target_mask.clone()
        tm_uint8 = target_mask_pad.to(torch.uint8).cpu().numpy().reshape([-1, 8])
        tm_flip = np.flip(tm_uint8, axis=1)
        target_mask_out = np.packbits(tm_flip, axis=1).reshape(-1)
        partition_vocab_size = vpl.size()[-1]
        logits_2d = logits_sub.view(-1, partition_vocab_size)
        masked_target_1d = masked_target.view(-1)
        arange_1d = torch.arange(start=0, end=logits_2d.size()[0])
        predicted_logits_1d = logits_2d[arange_1d, masked_target_1d]
        predicted_logits = predicted_logits_1d.view_as(target_t)
        predicted_logits[target_mask] = 0.0
        logits_exp = torch.exp(logits_sub)
        sum_exp_logits = torch.sum(logits_exp, dim=-1)
        results = [
            logits_max_local.numpy().astype(np.float32),
            sum_exp_logits.numpy().astype(np.float32),
            predicted_logits.numpy().astype(np.float32),
            target_mask_out.astype(np.uint8),
            masked_target.numpy(),
        ]
        if vocab_parallel_logits_out_flag:
            results.append(_to_numpy(vpl.to(input_t.dtype)))
        else:
            results.append(np.array([], dtype=np.float32))
        return results

    class ThirdPartyImpl:
        """GPU 三方参考实现（类形式）。三方不升精度：全程以输入原生 dtype
        （fp16/bf16）计算，输出[5] 即原生 matmul 结果，误差反映竞品在同
        dtype 下的自然舍入，供 cross_check 比值判定。"""

        def __init__(self, vocab_start_index=0, vocab_end_index=0,
                     vocab_parallel_logits_out_flag=False, **kwargs):
            self.vocab_start_index = vocab_start_index
            self.vocab_end_index = vocab_end_index
            self.output_logits = vocab_parallel_logits_out_flag

        def __call__(self, input, weight, target, **kwargs):
            vpl = torch.matmul(input, weight.t())
            logits_max_local = torch.max(vpl, dim=-1)[0]
            logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
            target_mask = (target < self.vocab_start_index) | (target >= self.vocab_end_index)
            masked_target = target.clone() - self.vocab_start_index
            masked_target[target_mask] = 0
            target_mask_out = _packbits_target_mask(target, self.vocab_start_index, self.vocab_end_index)
            target_mask_out_t = torch.from_numpy(target_mask_out)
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
                target_mask_out_t,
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
