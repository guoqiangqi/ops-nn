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
import numpy as np
import torch

# 精度规则：
# 1. golden：FP16/BF16 浮点输入在计算前全部升精度到 FP32（matmul 前完成），
#    后续 max/sub/exp/sum 全程 FP32；output[5] 仅在产出时降回输入 dtype。
# 2. aclnn 属性为 camelCase（vocabStartIndex/vocabEndIndex），且拿不到 optional
#    输出槽位信息，恒产出 output[5]（flag=False 用例该输出不参与比对，无副作用）。
# 3. third_party：已声明 GPU 竞品腿（下方 FusedLinearOnlineMaxSumTorchThirdParty，
#    远端 XPU server 同步本模块并执行）——`--compare cross_check` 按需启用三方
#    交叉校验（NPU/golden/GPU 三比值 mare/mere/rmse + 小值域错误数比 + nan/inf
#    交叉一致，level 缺省 L1 = 5/1.5/1.5）；cross_check 恒走 golden_mode=Promote，
#    比对器 fold_to_output_dtype 处理窄档特殊位判定。无三方输出则 GOLDEN_FAILURE
#    （fail-closed）；离线回放：CSV manual_xpu_binaries 列指定三方输出文件
#    （与 manual_input_binaries / manual_golden_binaries 成套）。
# 4. Spec.tolerance 按 dtype 路由：浮点输出 -> stat_rel_err（未带 CLI 时的
#    兜底标准）；--compare close 走 isclose（atol+rtol 混合容差，rtol 按 dtype
#    内置 fp32=1e-4、fp16/bf16=1e-3，atol=1e-8，允许 0.1% 元素超差）；
#    int/uint -> binary_equal（cross_check 仅支持 fp16/bf16/fp32，整型恒按位比对）。


__spec__ = {"aclnnFusedLinearOnlineMaxSum": "FusedLinearOnlineMaxSumSpec"}


class FusedLinearOnlineMaxSumTorchThirdParty:
    """GPU 三方参考（Spec.third_party 声明，远端 XPU server 执行）。

    分解式 torch 实现：matmul 按声明 dtype 原生计算（fp32 累加、单次舍入），
    归约升 fp32，与 NPU 实现精度路径对齐，保证 cross_check 比值判定公平。
    契约：__call__ 参数（除 **kwargs）⊆ inputs ∪ attrs（aclnn 属性为 camelCase），
    device 由服务端注入；恒返回 6 个输出槽位（与 aclnn golden 产出语义对齐，
    不参与的槽位由比对器按既有占位语义跳过）。
    """

    def __call__(
        self,
        input,
        weight,
        target,
        vocabStartIndex=0,
        vocabEndIndex=0,
        device=None,
        **kwargs,
    ):
        vpl = torch.matmul(input, weight.t())
        vpl32 = vpl.to(torch.float32)
        logits_max_local = torch.max(vpl32, dim=-1)[0]
        logits_sub = vpl32 - logits_max_local.unsqueeze(dim=-1)
        target_mask = (target < vocabStartIndex) | (target >= vocabEndIndex)
        masked_target = target.clone() - vocabStartIndex
        masked_target[target_mask] = 0
        bt = target.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocabStartIndex) | (
                target_pad >= vocabEndIndex
            )
        else:
            target_mask_pad = target_mask
        tm = target_mask_pad.to(torch.uint8).reshape(-1, 8)
        bit_weights = torch.tensor(
            [1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=tm.device
        )
        target_mask_out = (tm * bit_weights).sum(dim=1).to(torch.uint8)
        vocab_width = vpl32.shape[-1]
        logits_2d = logits_sub.view(-1, vocab_width)
        gather_index = masked_target.reshape(-1).to(torch.int64).unsqueeze(1)
        predicted_logits = (
            torch.gather(logits_2d, 1, gather_index).squeeze(1).reshape(target.shape)
        )
        predicted_logits[target_mask] = 0.0
        sum_exp_logits = logits_sub.exp().sum(dim=-1)
        return [
            logits_max_local.to(torch.float32),
            sum_exp_logits.to(torch.float32),
            predicted_logits.to(torch.float32),
            target_mask_out,
            masked_target,
            vpl.to(input.dtype),
        ]


class FusedLinearOnlineMaxSumSpec:
    @staticmethod
    def golden(
        input,
        weight,
        target,
        vocabStartIndex=0,
        vocabEndIndex=0,
        logitsMaxLocalOut=None,
        sumExpLogitsLocalOut=None,
        predictedLogitsLocalOut=None,
        targetMaskOut=None,
        maskedTargetOut=None,
        vocabParallelLogitsOutOptional=None,
        **kwargs,
    ):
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
            target_mask_pad = (target_pad < vocabStartIndex) | (
                target_pad >= vocabEndIndex
            )
        else:
            target_mask_pad = target_mask.clone()
        tm_uint8 = target_mask_pad.to(torch.uint8).cpu().numpy().reshape([-1, 8])
        tm_flip = np.flip(tm_uint8, axis=1)
        target_mask_out = np.packbits(tm_flip, axis=1).reshape(-1)
        vocab_width = vpl.shape[-1]
        logits_2d = logits_sub.view(-1, vocab_width)
        gather_index = masked_target.reshape(-1).to(torch.int64).unsqueeze(1)
        predicted_logits_1d = torch.gather(logits_2d, 1, gather_index).squeeze(1)
        predicted_logits = predicted_logits_1d.reshape(target.shape)
        predicted_logits[target_mask] = 0.0
        sum_exp_logits = logits_sub.exp().sum(dim=-1)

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
    def customize_inputs(
        input,
        weight,
        target,
        vocabStartIndex=0,
        vocabEndIndex=0,
        logitsMaxLocalOut=None,
        sumExpLogitsLocalOut=None,
        predictedLogitsLocalOut=None,
        targetMaskOut=None,
        maskedTargetOut=None,
        vocabParallelLogitsOutOptional=None,
        **kwargs,
    ):
        tensor_dtypes = kwargs.get("tensor_dtypes", ())
        if len(tensor_dtypes) >= 2:
            import torch

            dt_map = {"float16": torch.float16, "bfloat16": torch.bfloat16}
            dt0 = str(tensor_dtypes[0])
            if dt0 in dt_map:
                input = input.to(dt_map[dt0])
                weight = weight.to(dt_map[dt0])
        # TTK v3.0.0 契约：返回值仅含纯输入张量（与形参同序，纯输出槽排除），
        # 输出槽 dtype 由框架按 CSV 生成；返回 None 表示原地改写。
        return (input, weight, target)

    third_party = {"torch": FusedLinearOnlineMaxSumTorchThirdParty}

    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "uint8": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
