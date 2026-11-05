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
# 2. third_party：已声明 GPU 竞品腿（下方 FusedLinearOnlineMaxSumTorchThirdParty，
#    远端 XPU server 同步本模块并执行）——`--compare cross_check` 按需启用三方
#    交叉校验（NPU/golden/GPU 三比值 mare/mere/rmse + 小值域错误数比 + nan/inf
#    交叉一致，level 缺省 L1 = 5/1.5/1.5）；cross_check 恒走 golden_mode=Promote，
#    比对器 fold_to_output_dtype 处理窄档特殊位判定。无三方输出则 GOLDEN_FAILURE
#    （fail-closed）；离线回放：CSV manual_xpu_binaries 列指定三方输出文件
#    （与 manual_input_binaries / manual_golden_binaries 成套）。
# 3. Spec.tolerance 按 dtype 路由：浮点输出 -> stat_rel_err（未带 CLI 时的
#    兜底标准）；--compare close 走 isclose（atol+rtol 混合容差，rtol 按 dtype
#    内置 fp32=1e-4、fp16/bf16=1e-3，atol=1e-8，允许 0.1% 元素超差）；
#    int/uint -> binary_equal（cross_check 仅支持 fp16/bf16/fp32，整型恒按位比对）。


__spec__ = {"fused_linear_online_max_sum": "FusedLinearOnlineMaxSumKernelSpec"}


class FusedLinearOnlineMaxSumTorchThirdParty:
    """GPU 三方参考（Spec.third_party 声明，远端 XPU server 执行）。

    分解式 torch 实现：matmul 按声明 dtype 原生计算（fp32 累加、单次舍入），
    归约升 fp32，与 NPU 实现精度路径对齐，保证 cross_check 比值判定公平。
    契约：__call__ 参数（除 **kwargs）⊆ inputs ∪ attrs，device 由服务端注入；
    返回全部输出槽位（None/空 tensor 占位语义与 kernel golden 一致）。
    """

    def __call__(
        self,
        input,
        weight,
        target,
        vocab_start_index=0,
        vocab_end_index=0,
        vocab_parallel_logits_out_flag=False,
        device=None,
        **kwargs,
    ):
        vpl = torch.matmul(input, weight.t())
        vpl32 = vpl.to(torch.float32)
        logits_max_local = torch.max(vpl32, dim=-1)[0]
        logits_sub = vpl32 - logits_max_local.unsqueeze(dim=-1)
        target_mask = (target < vocab_start_index) | (target >= vocab_end_index)
        masked_target = target.clone() - vocab_start_index
        masked_target[target_mask] = 0
        bt = target.shape[0]
        pad_num = (bt + 7) // 8 * 8 - bt
        if pad_num > 0:
            target_pad = torch.nn.functional.pad(target, (0, pad_num), "constant", 0)
            target_mask_pad = (target_pad < vocab_start_index) | (
                target_pad >= vocab_end_index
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
        results = [
            logits_max_local.to(torch.float32),
            sum_exp_logits.to(torch.float32),
            predicted_logits.to(torch.float32),
            target_mask_out,
            masked_target,
        ]
        if vocab_parallel_logits_out_flag:
            results.append(vpl.to(input.dtype))
        else:
            results.append(torch.empty(0, dtype=torch.float32))
        return results


class FusedLinearOnlineMaxSumKernelSpec:
    @staticmethod
    def golden(
        input,
        weight,
        target,
        vocab_start_index=0,
        vocab_end_index=0,
        vocab_parallel_logits_out_flag=False,
        **kwargs,
    ):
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
            target_mask_pad = (target_pad < vocab_start_index) | (
                target_pad >= vocab_end_index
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
        predicted_logits = predicted_logits_1d.reshape(target_t.shape)
        predicted_logits[target_mask] = 0.0
        sum_exp_logits = logits_sub.exp().sum(dim=-1)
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

    third_party = {"torch": FusedLinearOnlineMaxSumTorchThirdParty}

    tolerance = {
        "float32": {"standard": "stat_rel_err"},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "uint8": {"standard": "binary_equal"},
        "int32": {"standard": "binary_equal"},
        "int64": {"standard": "binary_equal"},
    }
