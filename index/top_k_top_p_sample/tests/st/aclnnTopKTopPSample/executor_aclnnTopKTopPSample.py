#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch

from atk.common.log import Logger
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.configs.results_config import TaskResult
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


# golden executor
FLT_NEG_INF = float('-inf')
USE_FAST_PROBS = True
input_is_logits = True
k_max = 1024
ALL_P_MAX = 1.0

def onlySoftmax(x, dim=-1):
    if dim < 0:
        dim = x.dim() + dim
    max_vals = torch.max(x, dim=dim, keepdim=True)[0]
    shifted = x - max_vals
    exp_vals = torch.exp(shifted)
    softmax_out = exp_vals / torch.sum(exp_vals, dim=dim, keepdim=True)
    return softmax_out

@register("aclnn_function")
# what is this?
class FunctionaclnnadvancestepV2(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)

        for _ in range(4):
            input_args.pop()
        output_packages[:] = [input_args[0], input_args[2], input_args[3], input_args[4]]
        return input_args, output_packages

@register("function_top_k_top_p_sample")
class FunctionAdvanceStep(BaseApi):

    def top_k_top_p_sample_golden(self, logits, top_ks, top_ps, q, eps,
                                  is_need_logits, top_k_guess):
        logits = logits.to(torch.float32)
        top_ps = top_ps.to(torch.float32)
        q = q.to(torch.float32)

        B_dim, S_dim = logits.shape
        rs_index = torch.zeros(B_dim, dtype=torch.long)

        if is_need_logits:
            if input_is_logits:
                rs_value = torch.ones((B_dim, S_dim), dtype=torch.float32) * FLT_NEG_INF
            else:
                rs_value = torch.zeros((B_dim, S_dim), dtype=torch.float32)

        else:
            rs_value = torch.empty(0)

        top_ks_max = min(k_max, S_dim)
        for i in range(B_dim):
            original_logits = logits[i].float()

            k_val = top_ks[i].item()
            use_top_k = (k_val >= 1 and k_val <= top_ks_max)

            p = top_ps[i].item()
            use_top_p = p < ALL_P_MAX

            # ALWAYS sort input Logits at FIRST
            topk_logits, topk_indices = torch.sort(original_logits, dim=-1, descending=True, stable=True)

            # topK
            if use_top_k:
                k_val = min(k_val, S_dim)
                topk_logits = topk_logits[:k_val]
                topk_indices = topk_indices[:k_val]

            # Normalization
            if input_is_logits:
                topk_probs = onlySoftmax(topk_logits, dim=-1)
            else:
                topk_probs = topk_logits

            if use_top_p:
                if p > 0:
                    probs_sum = topk_probs.cumsum(dim=-1)
                    top_p_mask = (probs_sum - topk_probs) <= p
                else:
                    top_p_mask = [False] * S_dim
                    top_p_mask[0] = True
                sel_count = (top_p_mask > 0).sum().item()

            else:
                sel_count = topk_probs.numel()
                top_p_mask = [True] * sel_count

            selected_indices = topk_indices[top_p_mask]
            if USE_FAST_PROBS:
                selected_logits = topk_probs[top_p_mask]
            else:
                selected_logits = topk_logits[top_p_mask]

            if USE_FAST_PROBS:
                selected_probs = selected_logits
            else:
                selected_probs = onlySoftmax(selected_logits, dim=-1)

            if q is not None:
                q_i = q[i, :sel_count]
                q_sample = selected_probs / (q_i.abs() + eps)
                probs_idx = q_sample.argmax(dim=0).view(-1)
            else:
                probs_idx = selected_probs.argmax(dim=0).view(-1)

            golden_idx = selected_indices[probs_idx].view(-1)
            rs_index[i] = golden_idx

            if is_need_logits:
                rs_value[i, selected_indices] = original_logits[selected_indices].to(rs_value.device)

        return rs_index, rs_value

    def __call__(self, input_data: InputDataset, with_output: bool=False):
        # extract input contents
        logits = input_data.kwargs['logits']
        top_ks = input_data.kwargs['topKs']
        top_ps = input_data.kwargs['topPs']
        q = input_data.kwargs['q']
        eps = input_data.kwargs['eps']
        is_need_logits = input_data.kwargs['isNeedLogits']
        top_k_guess = input_data.kwargs['topKGuess']

        logits_select_idx, logits_top_kp_select = self.top_k_top_p_sample_golden(logits, top_ks, top_ps, q, eps, is_need_logits, top_k_guess)
        return logits_select_idx, logits_top_kp_select
