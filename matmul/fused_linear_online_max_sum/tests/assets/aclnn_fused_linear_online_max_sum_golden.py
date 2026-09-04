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

# 精度规则：
# 1. golden：FP16/BF16 浮点输入在计算前全部升精度到 FP32（matmul 前完成），
#    后续 max/sub/exp/sum 全程 FP32；output[5] 仅在产出时降回输入 dtype。
# 2. third_party（class ThirdPartyImpl）：三方全程不升精度，以输入原生 dtype
#    计算，输出[5] 为原生 matmul 结果，供 cross_check（NPU误差/三方误差）判定。
#    aclnn 属性为 camelCase（vocabStartIndex/vocabEndIndex），且拿不到 optional
#    输出槽位信息，恒产出 output[5]（flag=False 用例该输出不参与比对，无副作用）。
# Spec.tolerance 按 dtype 路由：output[5] 是唯一 fp16/bf16 输出 -> cross_check L1；
# float32 -> stat_rel_err(0.001)；int/uint -> binary_equal。远端 XPU 不可用时
# output[5] GOLDEN_FAILURE。


def _packbits_target_mask_torch(target, vocab_start_index, vocab_end_index):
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


__spec__ = {"aclnnFusedLinearOnlineMaxSum": "FusedLinearOnlineMaxSumSpec"}


class FusedLinearOnlineMaxSumSpec:

    @staticmethod
    def golden(input, weight, target, vocabStartIndex=0, vocabEndIndex=0,
               logitsMaxLocalOut=None, sumExpLogitsLocalOut=None,
               predictedLogitsLocalOut=None, targetMaskOut=None,
               maskedTargetOut=None, vocabParallelLogitsOutOptional=None, **kwargs):
        vpl = torch.matmul(input.to(torch.float32), weight.t().to(torch.float32))
        logits_max_local = torch.max(vpl, dim=-1)[0]
        logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
        target_mask = (target < vocabStartIndex) | (target >= vocabEndIndex)
        masked_target = target.clone() - vocabStartIndex
        masked_target[target_mask] = 0
        bt = target.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocabStartIndex) | (target_pad >= vocabEndIndex)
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
        predicted_logits = predicted_logits_1d.view_as(target)
        predicted_logits[target_mask] = 0.0
        logits_exp = torch.exp(logits_sub)
        sum_exp_logits = torch.sum(logits_exp, dim=-1)

        results = [
            logits_max_local,
            sum_exp_logits,
            predicted_logits,
            torch.from_numpy(target_mask_out.astype(np.uint8)),
            masked_target,
        ]
        if vocabParallelLogitsOutOptional is not None:
            results.append(vpl.to(input.dtype))
        return results

    @staticmethod
    def customize_inputs(input, weight, target, vocabStartIndex=0, vocabEndIndex=0,
                         logitsMaxLocalOut=None, sumExpLogitsLocalOut=None,
                         predictedLogitsLocalOut=None, targetMaskOut=None,
                         maskedTargetOut=None, vocabParallelLogitsOutOptional=None, **kwargs):
        tensor_dtypes = kwargs.get("tensor_dtypes", ())
        if len(tensor_dtypes) >= 2:
            import torch
            dt_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
            dt0 = str(tensor_dtypes[0])
            dt1 = str(tensor_dtypes[1])
            if dt0 in dt_map:
                input = input.to(dt_map[dt0])
                weight = weight.to(dt_map[dt0])
            if dt0 == "bfloat16" and vocabParallelLogitsOutOptional is not None:
                vocabParallelLogitsOutOptional = vocabParallelLogitsOutOptional.to(torch.bfloat16)
        return (input, weight, target, vocabStartIndex, vocabEndIndex,
                logitsMaxLocalOut, sumExpLogitsLocalOut, predictedLogitsLocalOut,
                targetMaskOut, maskedTargetOut, vocabParallelLogitsOutOptional)

    class ThirdPartyImpl:
        """GPU 三方参考实现（类形式，aclnn 属性为 camelCase）。三方不升精度：
        全程以输入原生 dtype 计算。aclnn 拿不到 optional 输出槽位信息，
        恒产出 output[5]；flag=False 用例该输出不参与比对，无副作用。"""

        def __init__(self, vocabStartIndex=0, vocabEndIndex=0, **kwargs):
            self.vocab_start_index = vocabStartIndex
            self.vocab_end_index = vocabEndIndex

        def __call__(self, input, weight, target, **kwargs):
            vpl = torch.matmul(input, weight.t())
            logits_max_local = torch.max(vpl, dim=-1)[0]
            logits_sub = vpl - logits_max_local.unsqueeze(dim=-1)
            target_mask = (target < self.vocab_start_index) | (target >= self.vocab_end_index)
            masked_target = target.clone() - self.vocab_start_index
            masked_target[target_mask] = 0
            target_mask_out = _packbits_target_mask_torch(target, self.vocab_start_index, self.vocab_end_index)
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
            return [
                logits_max_local,
                sum_exp_logits,
                predicted_logits,
                target_mask_out_t,
                masked_target,
                vpl,
            ]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = {
        "float32": {"standard": "stat_rel_err", "threshold": 0.001},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "uint8": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
