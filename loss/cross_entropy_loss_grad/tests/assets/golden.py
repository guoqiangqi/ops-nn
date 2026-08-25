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


__golden__ = {"kernel": {"cross_entropy_loss_grad": "cross_entropy_loss_grad_golden"}}

# spec 类注册：供 TTK get_spec_attr 解析 tolerance / third_party（golden 生成仍走 __golden__）。
__spec__ = {
    "cross_entropy_loss_grad": "CrossEntropyLossGradKernelSpec",
    "CrossEntropyLossGrad": "CrossEntropyLossGradKernelSpec",
}

# 浮点输出统一 cross_check（与 loss 族其余算子一致：fused_cross_entropy_loss_with_max_sum /
# mse_loss_v2 / poisson_nll_loss / softmax_focal_loss / cosine_embedding_loss 均如此）。
# 背景：本算子在 reduction=sum + label_smoothing>0 的大 C 场景，某些行 nll 与 smooth_sum
# 量级相当且反号，真值经灾难性抵消塌缩到 ~1e-6；纯相对判据 stat_rel_err 对近零真值放大
# fp32 舍入残差得到 ~1e-1 的相对误差假红（绝对误差实为 ~1e-8，远小于声明的 1e-4）。
# cross_check 以“竞品 torch 相对 golden 的误差”为标尺、并对小值域改用误差计数比，天然
# 规避近零相对误差假红；对良态用例仍严格（NPU 误差须 ≤ L1 倍竞品误差）。
_KERNEL_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def cross_entropy_loss_grad_golden(
    grad_loss,
    log_prob,
    target,
    weight=None,
    grad_zloss=None,
    lse_for_zloss=None,
    *,
    reduction="mean",
    ignore_index=-100,
    label_smoothing=0.0,
    **kwargs,
):
    """
    Golden function for cross_entropy_loss_grad.
    All the parameters (names and order) follow @cross_entropy_loss_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    input_dtype = grad_loss.dtype
    if input_dtype.name == "bfloat16" or input_dtype.name == "float16":
        grad_loss = grad_loss.astype("float32")
        log_prob = log_prob.astype("float32")
        if weight is not None:
            weight = weight.astype("float32")
    target = target.astype("int64")
    shape = log_prob.shape
    N = shape[0]
    C = shape[1]

    grad_loss = torch.from_numpy(grad_loss)
    log_prob = torch.from_numpy(log_prob)
    targets = torch.from_numpy(target)
    weight_input = None
    if weight is not None:
        weight_input = torch.from_numpy(weight)
    else:
        weight_input = torch.ones(C, dtype=torch.float32).cpu()
    weight_yn = torch.gather(weight_input, 0, targets).cpu()
    if ignore_index >= 0:
        ignore_mask = (targets - ignore_index).bool().float().cpu()
    else:
        ignore_mask = torch.ones((N,), dtype=torch.float32).cpu()
    if reduction == "mean":
        mean_out_grad = grad_loss * (1 - label_smoothing)  # []
        weight_after_mask = weight_yn * ignore_mask  # [N]
        weight_after_mask_sum = torch.sum(weight_after_mask, -1, keepdim=False)
        smooth_loss_grad = grad_loss / weight_after_mask_sum * (label_smoothing / C)
        loss_out_grad = mean_out_grad.unsqueeze(-1) / weight_after_mask_sum
    elif reduction == "sum":
        sum_out_grad = grad_loss * (1 - label_smoothing)  # []
        smooth_loss_grad = grad_loss.unsqueeze(-1) * (label_smoothing / C)
        loss_out_grad = sum_out_grad.unsqueeze(-1)  # [N]
    else:
        none_out_grad = grad_loss * (1 - label_smoothing)
        smooth_loss_grad = grad_loss * (label_smoothing / C)
        loss_out_grad = none_out_grad
    loss_out_grad = loss_out_grad * ignore_mask
    nll_loss_grad = loss_out_grad * weight_yn
    nll_loss_grad = nll_loss_grad.squeeze(0)
    log_softmax_probs_grad_loss_out_sub_part = torch.exp(
        log_prob
    ) * nll_loss_grad.unsqueeze(-1)
    predictions_grad_loss_out = torch.zeros((N, C)).float()
    if nll_loss_grad.dim() == 0:
        nll_loss_grad = nll_loss_grad.unsqueeze(0)
    for i in range(N):
        predictions_grad_loss_out[i][targets[i]] = nll_loss_grad[i]
    predictions_grad_loss_out = (
        log_softmax_probs_grad_loss_out_sub_part - predictions_grad_loss_out
    )

    if label_smoothing == 0:
        out = predictions_grad_loss_out.numpy()
    else:
        smooth_loss_grad = torch.mul(smooth_loss_grad, ignore_mask)  # [N]
        log_softmax_probs_grad_smooth_loss = torch.mul(
            smooth_loss_grad.unsqueeze(-1), weight_input.unsqueeze(0)
        )
        predictions_grad_smooth_loss = (
            torch.exp(log_prob)
            * torch.sum(log_softmax_probs_grad_smooth_loss, -1, keepdim=True)
            - log_softmax_probs_grad_smooth_loss
        )
        predictions_grad = predictions_grad_loss_out + predictions_grad_smooth_loss
        out = predictions_grad.numpy()
    return out.astype(input_dtype, copy=False)


def _celoss_grad_core_torch(
    grad_loss, log_prob, target, weight, reduction, ignore_index, label_smoothing
):
    """torch 版竞品参考（cross_check 的另一条腿），公式与上方 numpy golden 完全一致。

    入参为 torch.Tensor（远端 XPU/GPU 上执行）。fp16/bf16 先升 fp32 计算，
    输出保持 log_prob 的浮点精度语义，返回 [x_grad]。
    """
    import torch

    compute_dtype = log_prob.dtype
    if compute_dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    grad_loss = grad_loss.to(compute_dtype)
    log_prob = log_prob.to(compute_dtype)
    targets = target.to(torch.int64)
    N, C = log_prob.shape[0], log_prob.shape[1]

    if weight is not None:
        weight_input = weight.to(compute_dtype)
    else:
        weight_input = torch.ones(C, dtype=compute_dtype)
    weight_yn = torch.gather(weight_input, 0, targets)
    if ignore_index >= 0:
        ignore_mask = (targets - ignore_index).bool().to(compute_dtype)
    else:
        ignore_mask = torch.ones((N,), dtype=compute_dtype)

    if reduction == "mean":
        mean_out_grad = grad_loss * (1 - label_smoothing)
        weight_after_mask = weight_yn * ignore_mask
        weight_after_mask_sum = torch.sum(weight_after_mask, -1, keepdim=False)
        smooth_loss_grad = grad_loss / weight_after_mask_sum * (label_smoothing / C)
        loss_out_grad = mean_out_grad.unsqueeze(-1) / weight_after_mask_sum
    elif reduction == "sum":
        sum_out_grad = grad_loss * (1 - label_smoothing)
        smooth_loss_grad = grad_loss.unsqueeze(-1) * (label_smoothing / C)
        loss_out_grad = sum_out_grad.unsqueeze(-1)
    else:
        none_out_grad = grad_loss * (1 - label_smoothing)
        smooth_loss_grad = grad_loss * (label_smoothing / C)
        loss_out_grad = none_out_grad

    loss_out_grad = loss_out_grad * ignore_mask
    nll_loss_grad = loss_out_grad * weight_yn
    nll_loss_grad = nll_loss_grad.squeeze(0)
    log_softmax_probs_grad_loss_out_sub_part = torch.exp(
        log_prob
    ) * nll_loss_grad.unsqueeze(-1)
    predictions_grad_loss_out = torch.zeros((N, C), dtype=compute_dtype)
    if nll_loss_grad.dim() == 0:
        nll_loss_grad = nll_loss_grad.unsqueeze(0)
    for i in range(N):
        predictions_grad_loss_out[i][targets[i]] = nll_loss_grad[i]
    predictions_grad_loss_out = (
        log_softmax_probs_grad_loss_out_sub_part - predictions_grad_loss_out
    )

    if label_smoothing == 0:
        out = predictions_grad_loss_out
    else:
        smooth_loss_grad = torch.mul(smooth_loss_grad, ignore_mask)
        log_softmax_probs_grad_smooth_loss = torch.mul(
            smooth_loss_grad.unsqueeze(-1), weight_input.unsqueeze(0)
        )
        predictions_grad_smooth_loss = (
            torch.exp(log_prob)
            * torch.sum(log_softmax_probs_grad_smooth_loss, -1, keepdim=True)
            - log_softmax_probs_grad_smooth_loss
        )
        out = predictions_grad_loss_out + predictions_grad_smooth_loss
    return [out]


class _CrossEntropyLossGradKernelCompose:
    """kernel cross_check 第三方标杆（远端 GPU 上以 torch 执行，与 golden 同公式）。"""

    def __init__(self, **kwargs):
        self.reduction = kwargs.get("reduction", "mean")
        self.ignore_index = kwargs.get("ignore_index", -100)
        self.label_smoothing = kwargs.get("label_smoothing", 0.0)

    def __call__(
        self,
        grad_loss,
        log_prob,
        target,
        weight=None,
        grad_zloss=None,
        lse_for_zloss=None,
        **kwargs,
    ):
        del grad_zloss, lse_for_zloss, kwargs
        return _celoss_grad_core_torch(
            grad_loss,
            log_prob,
            target,
            weight,
            self.reduction,
            self.ignore_index,
            self.label_smoothing,
        )


class CrossEntropyLossGradKernelSpec:
    """kernel spec：golden 仍复用 __golden__ 注册的 numpy 实现；此处提供 cross_check 判据
    与 torch 第三方标杆。"""

    def golden(
        grad_loss,
        log_prob,
        target,
        weight=None,
        grad_zloss=None,
        lse_for_zloss=None,
        *,
        reduction="mean",
        ignore_index=-100,
        label_smoothing=0.0,
        **kwargs,
    ):
        return cross_entropy_loss_grad_golden(
            grad_loss,
            log_prob,
            target,
            weight,
            grad_zloss,
            lse_for_zloss,
            reduction=reduction,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
            **kwargs,
        )

    third_party = {"torch": _CrossEntropyLossGradKernelCompose}
    tolerance = _KERNEL_TOLERANCE
