#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import torch
import torch_npu
import cann_ops_nn_custom  # noqa: F401  顶层 import 以注册 torch.ops.cann_ops_nn::cla_gate_backward
import random

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi

torch.use_deterministic_algorithms(True)


# =============================================================================
# Golden Reference: 闭式公式（升 float64 高精度 CPU 实现）
# =============================================================================

def cla_gate(global_attn, local_attn, global_gate_logits, local_gate_logits):
    global_scale = torch.sigmoid(global_gate_logits).unsqueeze(-1)
    local_scale = torch.sigmoid(local_gate_logits).unsqueeze(-1)
    return global_attn * global_scale + local_attn * local_scale


def golden_backward(
    grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits,
):
    # """Closed-form backward golden, following readme formulas (lines 150-164).
    #     dO_g = G * s_g
    #     dO_l = G * s_l
    #     dz_g = (sum_d G*O_g) * s_g * (1 - s_g)
    #     dz_l = (sum_d G*O_l) * s_l * (1 - s_l)
    # """
    # g = grad_merged   # G [T,N,D]
    # og = global_attn   # [T,N,D]
    # ol = local_attn    # [T,N,D]
    # sg = torch.sigmoid(global_gate_logits)  # [T,N]
    # sl = torch.sigmoid(local_gate_logits)   # [T,N]
    # grad_global_attn_out = g * sg.unsqueeze(-1)          # [T,N,D]
    # grad_local_attn_out = g * sl.unsqueeze(-1)           # [T,N,D]
    # grad_global_gate_logits_out = (g * og).sum(dim=-1) * sg * (1.0 - sg)   # [T,N]
    # grad_local_gate_logits_out = (g * ol).sum(dim=-1) * sl * (1.0 - sl)    # [T,N]
    # return grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out

    global_attn = global_attn.detach().requires_grad_(True)
    local_attn = local_attn.detach().requires_grad_(True)
    global_gate_logits = global_gate_logits.detach().requires_grad_(True)
    local_gate_logits = local_gate_logits.detach().requires_grad_(True)
    merged = cla_gate(global_attn, local_attn, global_gate_logits, local_gate_logits)
    return torch.autograd.grad(
        merged,
        (global_attn, local_attn, global_gate_logits, local_gate_logits),
        grad_merged,
    )


# =============================================================================
# 非连续 Tensor 构造
# =============================================================================

def make_non_contiguous(tensor, pad=1):
    """沿最后一维 pad 后切片，构造非连续 stride 的 tensor。"""
    shape = list(tensor.shape)
    shape[-1] = shape[-1] + pad
    padded = torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)
    idx = tuple(slice(s) for s in tensor.shape)
    padded[idx] = tensor
    return padded[idx]


# =============================================================================
# PTA 双标杆 Executor
# =============================================================================

@register("function_cla_gate_backward")
class FunctionClaGateBackward(BaseApi):
    """
    PTA 双标杆精度测试。
    - NPU kernel:  torch.ops.cann_ops_nn.cla_gate_backward（融合算子，5 输入 1 次调用）
    - NPU bench:   golden_backward() 升 fp32 中间计算（同精度小算子拼接基准）
    - CPU golden:  golden_backward() 升 fp64 中间计算（高精度真值）
    """

    def __init__(self, task_result):
        super().__init__(task_result)
        self.case_idx = self.task_result.case_config.id
        self.case_name = self.task_result.case_config.name

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        torch.use_deterministic_algorithms(True)
        out = None
        if self.device == "npu" and "kernel" in self.name:
            out = torch.ops.cann_ops_nn.cla_gate_backward(
                self.grad_merged, self.global_attn, self.local_attn,
                self.global_gate_logits, self.local_gate_logits,
            )

        elif self.device == "npu" and "bench" in self.name:
            out = golden_backward(
                self.grad_merged, self.global_attn, self.local_attn,
                self.global_gate_logits, self.local_gate_logits,
            )

        return out

    def init_by_input_data(self, input_data: InputDataset):
        kw = input_data.kwargs
        self.grad_merged = kw["grad_merged"]
        self.global_attn = kw["global_attn"]
        self.local_attn = kw["local_attn"]
        self.global_gate_logits = kw["global_gate_logits"]
        self.local_gate_logits = kw["local_gate_logits"]

        # 非连续构造（如 case_name 含 noncontiguous）
        if "noncontiguous" in self.case_name:
            random.seed(self.case_idx)
            pad = random.randint(1, 16)
            self.grad_merged = make_non_contiguous(self.grad_merged, pad=pad)
            self.global_attn = make_non_contiguous(self.global_attn, pad=pad)
            self.local_attn = make_non_contiguous(self.local_attn, pad=pad)
            self.global_gate_logits = make_non_contiguous(self.global_gate_logits, pad=pad)
            self.local_gate_logits = make_non_contiguous(self.local_gate_logits, pad=pad)
