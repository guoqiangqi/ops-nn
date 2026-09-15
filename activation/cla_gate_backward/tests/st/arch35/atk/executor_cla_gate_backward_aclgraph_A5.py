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

_CASEDATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "casedata")

torch.use_deterministic_algorithms(True)

_DATA_FROM_SAVE = False   # 是否读取缓存（复现/多节点一致）；False 时首次运行生成缓存
_SAVE = False             # 无缓存可用时是否生成缓存

_INPUT_NAMES = ["grad_merged", "global_attn", "local_attn", "global_gate_logits", "local_gate_logits"]
_OUTPUT_NAMES = ["grad_global_attn_out", "grad_local_attn_out", "grad_global_gate_logits_out", "grad_local_gate_logits_out"]


# =============================================================================
# Golden Reference: 闭式公式（升 float64 高精度 CPU 实现）
# =============================================================================


def cla_gate(global_attn, local_attn, global_logits, local_logits):
    global_scale = torch.sigmoid(global_logits).unsqueeze(-1)
    local_scale = torch.sigmoid(local_logits).unsqueeze(-1)
    return global_attn * global_scale + local_attn * local_scale


def compute(grad_merged, global_attn, local_attn, global_logits, local_logits):
    """autograd 语义 golden：与需求文档 npu 小算子拼接 golden 完全一致。"""
    print("global_attn.dtype = ", global_attn.dtype)
    global_attn = global_attn.detach().requires_grad_(True)
    local_attn = local_attn.detach().requires_grad_(True)
    global_logits = global_logits.detach().requires_grad_(True)
    local_logits = local_logits.detach().requires_grad_(True)
    merged = cla_gate(global_attn, local_attn, global_logits, local_logits)
    return torch.autograd.grad(
        merged,
        (global_attn, local_attn, global_logits, local_logits),
        grad_merged,
    )

def golden_backward(
    grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits,
    upcast=torch.float64, back_to_orig=True,
):
    """Closed-form backward golden, following readme formulas (lines 150-164).
        dO_g = G * s_g
        dO_l = G * s_l
        dz_g = (sum_d G*O_g) * s_g * (1 - s_g)
        dz_l = (sum_d G*O_l) * s_l * (1 - s_l)
    输入升到 upcast（默认 float64）做中间计算/归约。
    back_to_orig=True：输出按输入 dtype 转回（bench 同精度基准用）；
    back_to_orig=False：输出保持 upcast 精度（cpu fp64 高精度真值用，不降精度）。
    """
    orig_dtype = global_attn.dtype
    gate_dtype = global_gate_logits.dtype
    g = grad_merged.to(upcast)   # G [T,N,D]
    og = global_attn.to(upcast)   # [T,N,D]
    ol = local_attn.to(upcast)    # [T,N,D]
    zg = global_gate_logits.to(upcast)  # [T,N]
    zl = local_gate_logits.to(upcast)   # [T,N]
    print("g.dtype", g.dtype, "g.device", g.device)
    grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out = compute(g, og, ol, zg, zl)
    if back_to_orig:
        grad_global_attn_out = grad_global_attn_out.to(orig_dtype)
        grad_local_attn_out = grad_local_attn_out.to(orig_dtype)
        grad_global_gate_logits_out = grad_global_gate_logits_out.to(gate_dtype)
        grad_local_gate_logits_out = grad_local_gate_logits_out.to(gate_dtype)
    print("grad_global_attn_out.dtype", grad_global_attn_out.dtype, "grad_global_attn_out.device", grad_global_attn_out.device)
    return grad_global_attn_out, grad_local_attn_out, grad_global_gate_logits_out, grad_local_gate_logits_out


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
# NPU Kernel 图模式封装（torch.compile + aot_eager）
# =============================================================================

class ClaGateBackward(torch.nn.Module):
    """将融合算子封装为 nn.Module，走 torch.compile 图模式调用。"""

    def forward(self, grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits):
        return torch.ops.cann_ops_nn.cla_gate_backward(
            grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits
        )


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
        self.data_from_save = _DATA_FROM_SAVE
        self.case_idx = self.task_result.case_config.id
        self.case_name = self.task_result.case_config.name
        self.save_path = os.path.join(_CASEDATA_DIR, "ClaGateBackward", "")

    @staticmethod
    def _save(obj, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(obj, path)

    def compute(self, input_data, grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits):
        if self.device == "npu" and "kernel" in self.name:
            # NPU kernel：cann_ops_nn 命名空间注册的融合算子，图模式（torch.compile + aot_eager）调用
            print("npu----------------")
            model = ClaGateBackward().npu()
            model = torch.compile(model, backend="aot_eager")
            out = model(
                grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits
            )
            for i in range(4):
                print("kernel out[" + str(i) + "]", out[i].flatten()[:10])
            return out
        elif self.device == "npu" and "bench" in self.name:
            # NPU bench：小算子拼接基准，升 fp32 中间计算后转回输入精度
            out = golden_backward(
                grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits,
                upcast=torch.float32, back_to_orig=True,
            )
            for i in range(4):
                print("gpu out[" + str(i) + "]", out[i].flatten()[:10])
            return out
        else:
            # CPU golden: float64 高精度真值，输出不降精度
            out = golden_backward(
                            grad_merged, global_attn, local_attn, global_gate_logits, local_gate_logits,
                            upcast=torch.float64, back_to_orig=False,
                        )
            for i in range(4):
                print("cpu out[" + str(i) + "]", out[i].flatten()[:10])
            return out

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        torch.use_deterministic_algorithms(True)
        out = None
        if self.device == "npu" and "kernel" in self.name:
            out = self.compute(
                input_data, self.grad_merged, self.global_attn, self.local_attn,
                self.global_gate_logits, self.local_gate_logits,
            )

        elif self.device == "npu" and "bench" in self.name:
            if self.data_from_save:
                data = torch.load(self.save_path + "output/bench/" + str(self.case_idx) + ".pt", weights_only=False)
                out = tuple(data[n] for n in _OUTPUT_NAMES)
            else:
                out = self.compute(
                    input_data, self.grad_merged, self.global_attn, self.local_attn,
                    self.global_gate_logits, self.local_gate_logits,
                )
                if _SAVE:
                    self._save(dict(zip(_OUTPUT_NAMES, out)), self.save_path + "output/bench/" + str(self.case_idx) + ".pt")

        elif self.device == "cpu":
            if self.data_from_save:
                data = torch.load(self.save_path + "output/cpu_golden/" + str(self.case_idx) + ".pt", weights_only=False)
                out = tuple(data[n] for n in _OUTPUT_NAMES)
            else:
                out = self.compute(
                    input_data, self.grad_merged, self.global_attn, self.local_attn,
                    self.global_gate_logits, self.local_gate_logits,
                )
                if _SAVE:
                    self._save(dict(zip(_OUTPUT_NAMES, out)), self.save_path + "output/cpu_golden/" + str(self.case_idx) + ".pt")

        return out

    def init_by_input_data(self, input_data: InputDataset):
        if self.data_from_save == False:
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

            kw["grad_merged"] = self.grad_merged
            kw["global_attn"] = self.global_attn
            kw["local_attn"] = self.local_attn
            kw["global_gate_logits"] = self.global_gate_logits
            kw["local_gate_logits"] = self.local_gate_logits
            if self.device == "npu" and self.name == "kernel":
                self._save(
                    {
                        "grad_merged": self.grad_merged,
                        "global_attn": self.global_attn,
                        "local_attn": self.local_attn,
                        "global_gate_logits": self.global_gate_logits,
                        "local_gate_logits": self.local_gate_logits,
                    },
                    self.save_path + "input/" + str(self.case_idx) + ".pt",
                )
        else:
            data = torch.load(self.save_path + "input/" + str(self.case_idx) + ".pt", weights_only=False)
            self.grad_merged = data["grad_merged"].to(self.device)
            self.global_attn = data["global_attn"].to(self.device)
            self.local_attn = data["local_attn"].to(self.device)
            self.global_gate_logits = data["global_gate_logits"].to(self.device)
            self.local_gate_logits = data["local_gate_logits"].to(self.device)
