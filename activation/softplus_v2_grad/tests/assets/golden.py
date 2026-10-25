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
"""TestSpec definitions for SoftplusV2Grad on GEIR/Kernel, ACLNN, and Torch paths.

Math: gradInput = where(beta*self <= threshold, gradOutput/(1+exp(-beta*self)), gradOutput)

精度口径说明（对齐内置 AscendC 实现）：
  - 内置算子 fp16/bf16 计算路径为：CopyIn 原 dtype -> Cast 到 fp32 -> fp32 全链路计算
    (exp/div) -> CAST_RINT 回原 dtype。因此 golden 对 fp16/bf16 同样先升 fp32 计算，
    再转回输出 dtype，保证与 NPU 结果一致；输出 dtype 始终保持与输入一致（fp16/bf16）。
  - float32 直接按原始 dtype 计算。
  - third-party 保持输入原始 dtype，直接调用 ATen 接口，用于竞品精度与性能测试。
"""

import torch

__spec__ = {
    "softplus_v2_grad": "SoftplusV2GradKernelTestSpec",
    "aclnnSoftplusBackward": "AclnnSoftplusBackwardTestSpec",
    "torch.ops.aten.softplus_backward": "TorchSoftplusBackwardTestSpec",
}


def _compute(grad_output, self_t, beta, threshold, golden_mode="Enable"):
    """竞品计算并适配输出精度。

    golden_mode=Promote 时框架已把 fp16/bf16 输入抬到 fp32、输出也以 fp32 比对，
    这里透传不做任何 cast，直接返回 fp32 结果（与金子标准一致）。
    非 Promote 时按内置算子口径：fp16/bf16 升 fp32 计算后回写原 dtype。
    """
    orig_dtype = self_t.dtype
    if golden_mode != "Promote" and orig_dtype in (torch.float16, torch.bfloat16):
        grad_output = grad_output.to(torch.float32)
        self_t = self_t.to(torch.float32)
    result = torch.ops.aten.softplus_backward(
        grad_output, self_t, float(beta), float(threshold)
    )
    if golden_mode != "Promote" and orig_dtype in (torch.float16, torch.bfloat16):
        result = result.to(orig_dtype)
    return result


class _TorchSoftplusV2Grad:
    """适配三条 TTK 路径的参数名，计算保持 ATen 原生 dtype。"""

    def __init__(self, *, beta=1.0, threshold=20.0, **kwargs):
        del kwargs
        self.beta = float(beta)
        self.threshold = float(threshold)

    @torch.no_grad()
    def __call__(
        adapter,
        *positional_inputs,
        input_gradients=None,
        input_features=None,
        gradOutput=None,
        grad_output=None,
        self=None,
        self_t=None,
        features=None,
        beta=None,
        threshold=None,
        **kwargs,
    ):
        # ``self`` is an ACLNN tensor parameter, so use a different receiver name.
        # TTK excludes unconsumed ``self`` from leftover kwargs/positional inputs.
        del kwargs
        grad = input_gradients
        if grad is None:
            grad = gradOutput
        if grad is None:
            grad = grad_output

        remaining = positional_inputs
        if grad is None:
            if not remaining:
                raise ValueError(
                    "softplus_backward third_party: gradient input is missing"
                )
            grad, remaining = remaining[0], remaining[1:]
        source = input_features
        for candidate in (self_t, self, features):
            if source is None:
                source = candidate
        if source is None:
            if not remaining:
                raise ValueError(
                    "softplus_backward third_party: feature input is missing"
                )
            source = remaining[0]

        return [
            torch.ops.aten.softplus_backward.default(
                grad,
                source,
                adapter.beta if beta is None else beta,
                adapter.threshold if threshold is None else threshold,
            )
        ]


class SoftplusV2GradKernelTestSpec:
    """Kernel/GEIR spec registered by CSV ``op_name``.

    golden 收 numpy.ndarray，内部转 torch 计算（fp16/bf16 升 fp32 后回写原 dtype）。
    """

    @staticmethod
    def golden(gradOutput, self, beta=1.0, threshold=20.0, **kwargs):
        go = torch.from_numpy(gradOutput)
        st = torch.from_numpy(self)
        return [
            _compute(
                go, st, beta, threshold, kwargs.get("golden_mode", "Enable")
            ).numpy()
        ]

    third_party = {"torch": _TorchSoftplusV2Grad}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }


class AclnnSoftplusBackwardTestSpec:
    """ACLNN spec registered by CSV ``api_name``. golden 收 torch.Tensor。

    aclnnSoftplusBackward 签名：(gradOutput, self, beta, threshold, gradInput)。
    golden 收到 C header 顺序的全部参数（含输出占位 gradInput）。
    """

    @staticmethod
    def golden(
        grad_output, self_t, beta=1.0, threshold=20.0, grad_input=None, **kwargs
    ):
        return [
            _compute(
                grad_output,
                self_t,
                beta,
                threshold,
                kwargs.get("golden_mode", "Enable"),
            )
        ]

    third_party = {"torch": _TorchSoftplusV2Grad}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }


class TorchSoftplusBackwardTestSpec:
    """Torch single spec registered by CSV ``api_name``. golden 收 torch.Tensor。"""

    @staticmethod
    def golden(grad_output, self_t, beta=1.0, threshold=20.0, **kwargs):
        return [
            _compute(
                grad_output,
                self_t,
                beta,
                threshold,
                kwargs.get("golden_mode", "Enable"),
            )
        ]

    third_party = {"torch": _TorchSoftplusV2Grad}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L2"},
        "float32": {"standard": "cross_check", "level": "L2"},
        "bfloat16": {"standard": "cross_check", "level": "L2"},
    }
