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
"""Golden reference for ClaGateBackward using the TTK TestSpec format.

Golden 语义严格对齐需求文档 1.2.2.1 的 npu 小算子拼接实现：
  前向 merge:  merged = sigmoid(z_g)⊙O_g + sigmoid(z_l)⊙O_l
  反向:        torch.autograd.grad(merged, (O_g, O_l, z_g, z_l), grad_merged)
等价于手写公式：
  d_O_g = G ⊙ s_g
  d_O_l = G ⊙ s_l
  d_z_g = (Σ_D G⊙O_g) ⊙ s_g ⊙ (1 - s_g)
  d_z_l = (Σ_D G⊙O_l) ⊙ s_l ⊙ (1 - s_l)
其中 Σ_D 只沿 head_dim 归约。归约在 FP32 下进行以匹配 kernel 的 FP32 累加。
"""

import numpy as np
import torch


__spec__ = {
    "cla_gate_backward": "ClaGateBackwardKernelSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _numpy_dtype(dtype):
    """Resolve TTK dtype values, including NumPy's optional bfloat16 dtype."""
    name = getattr(dtype, "name", str(dtype)).lower()
    if name in ("bf16", "bfloat16"):
        try:
            from ml_dtypes import bfloat16
        except ImportError as exc:
            raise RuntimeError(
                "ClaGateBackward bfloat16 golden requires the optional ml-dtypes package"
            ) from exc
        return bfloat16
    return np.dtype(dtype)


def _to_torch(array):
    """Convert a contiguous NumPy tensor to torch, promoting fp16/bf16 to fp32.

    Kernel 全程在 FP32 域计算（含 Σ_D 的 FP32 累加），因此 golden 的 fp16/bf16 输入也
    统一升到 FP32 后再做 autograd，避免半精度下 sigmoid/归约的累积误差；结果在
    _kernel_golden 里按原始 dtype cast 回。对 bf16 同时绕开 CPU torch 无法直接消费
    ml_dtypes 数组的问题。
    """
    array = np.asarray(array)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
    if array.dtype.name in ("bfloat16", "float16"):
        array = array.astype(np.float32)
    return torch.from_numpy(array)


def _to_numpy(tensor):
    tensor = tensor.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.int16).numpy().view(_numpy_dtype("bfloat16"))
    return tensor.numpy()


def _cla_gate(global_out, local_out, global_logits, local_logits):
    global_scale = torch.sigmoid(global_logits).unsqueeze(-1)
    local_scale = torch.sigmoid(local_logits).unsqueeze(-1)
    return global_out * global_scale + local_out * local_scale


def _compute(grad_merged, global_out, local_out, global_logits, local_logits):
    """autograd 语义 golden：与需求文档 npu 小算子拼接 golden 完全一致。"""
    global_out = global_out.detach().requires_grad_(True)
    local_out = local_out.detach().requires_grad_(True)
    global_logits = global_logits.detach().requires_grad_(True)
    local_logits = local_logits.detach().requires_grad_(True)
    merged = _cla_gate(global_out, local_out, global_logits, local_logits)
    return torch.autograd.grad(
        merged,
        (global_out, local_out, global_logits, local_logits),
        grad_merged,
    )


def _kernel_golden(grad_merged, global_out, local_out, global_logits, local_logits, **kwargs):
    torch_outputs = _compute(
        _to_torch(grad_merged), _to_torch(global_out), _to_torch(local_out),
        _to_torch(global_logits), _to_torch(local_logits),
    )
    outputs = [_to_numpy(output) for output in torch_outputs]

    output_dtypes = kwargs.get("output_dtypes") or ()
    if not output_dtypes:
        input_dtype = grad_merged.dtype if hasattr(grad_merged, "dtype") else None
        if input_dtype is not None:
            output_dtypes = (input_dtype,) * len(outputs)
    return [
        output.astype(_numpy_dtype(output_dtypes[index]), copy=False)
        if index < len(output_dtypes)
        else output
        for index, output in enumerate(outputs)
    ]


class ClaGateBackwardKernelSpec:
    """TestSpec for the ClaGateBackward kernel pathway."""

    @staticmethod
    def golden(grad_merged, global_out, local_out, global_logits, local_logits, **kwargs):
        return _kernel_golden(grad_merged, global_out, local_out, global_logits, local_logits, **kwargs)

    third_party = {
        "torch": "torch.autograd.grad(torch.sigmoid(z_g)*O_g + torch.sigmoid(z_l)*O_l, ...)"
    }
    tolerance = _TOLERANCE


def cla_gate_backward_golden(grad_merged, global_out, local_out, global_logits, local_logits, **kwargs):
    """Legacy kernel entry backed by the same TestSpec computation."""
    return _kernel_golden(grad_merged, global_out, local_out, global_logits, local_logits, **kwargs)


# 【不存在】ACLNN 通路：CMakeLists.txt 显式配置 ACLNNTYPE aclnn_exclude。
# 【不存在】e2e 通路：本算子首期不交付 ACLNN 符号。
