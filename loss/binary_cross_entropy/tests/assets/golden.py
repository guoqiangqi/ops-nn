#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np
import torch

__spec__ = {
    "binary_cross_entropy": "BinaryCrossEntropyTestSpec",
    "aclnnBinaryCrossEntropy": "AclnnBinaryCrossEntropyTestSpec",
    "torch.nn.functional.binary_cross_entropy": "TorchBinaryCrossEntropyTestSpec",
}

__golden__ = {
    "kernel": {"binary_cross_entropy": "binary_cross_entropy_golden"},
    "aclnn": {"aclnnBinaryCrossEntropy": "aclnn_binary_cross_entropy_golden"},
}

_REDUCTION_INT_TO_STR = {0: "none", 1: "mean", 2: "sum"}

# Kernel DAG clamps the log RESULTS to -100 (dag.h: Reg::Maxs(regClipLogX,
# regLogX, (U)-100.0)) instead of the log inputs, so x at the 0/1 boundary
# yields a finite loss (100) rather than inf. Every reference below models the
# device semantics instead of the raw formula.
_LOG_CLAMP_MIN = -100.0

# loss-family tolerance caliber (cf. binary_cross_entropy_grad /
# cross_entropy_loss_grad kernel csvs): relative 1e-3 with a matching absolute
# floor absorbs fp16/bf16 exit rounding and the hardware-vs-CPU log ULP gap.
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _demote_promoted(value):
    """Like ops-cv !2491: IR/ACLNN exclude FP64 tensors, so undo TTK promotion.

    Do not use this for Torch E2E, which accepts genuine FP64 inputs.
    """
    if hasattr(value, "detach"):
        return value.float() if str(value.dtype) == "torch.float64" else value
    arr = np.asarray(value)
    return arr.astype(np.float32) if arr.dtype == np.float64 else value


def _bce_loss_torch(x, y, weight):
    """Elementwise BCE with device semantics (torch ops only, GOLDEN.06).

    - log(x) and log(1-x) results are clamped to -100 (device DAG caliber);
    - mean reduction pre-scales every element by 1/N before the reduction,
      mirroring the kernel multiply-by-cof-then-sum order;
    - torch ops only: no numpy arithmetic in the reference math.
    """
    log_x = torch.log(x).clamp(min=_LOG_CLAMP_MIN)
    log_1mx = torch.log(1 - x).clamp(min=_LOG_CLAMP_MIN)
    loss = -(y * log_x + (1 - y) * log_1mx)
    if weight is not None:
        loss = loss * weight
    return loss


def _reduce_torch(loss, reduction):
    """Reduce with device semantics.

    Empty-tensor caliber (aclnn IsEmpty Fill / kernel NaN-init): mean of an
    empty tensor is NaN, sum is 0, none stays empty. torch.mean on an empty
    tensor is NaN, but the device pre-scales by 1/N then sums, which crashes on
    N=0 — branch explicitly instead.
    """
    if reduction == "mean":
        numel = loss.numel()
        if numel == 0:
            return torch.full((), float("nan"), dtype=loss.dtype)
        return (loss * (1.0 / numel)).sum()
    if reduction == "sum":
        return loss.sum()
    return loss


def aclnn_binary_cross_entropy_golden(
    self_t, target_t, weight_t, reduction, out_t=None, **kwargs
):
    self_t, target_t, weight_t = map(_demote_promoted, (self_t, target_t, weight_t))
    red = _REDUCTION_INT_TO_STR.get(int(reduction), "mean")
    # The API requires self/target/weight/out to share a dtype. TTK leaves the
    # pure output slot unpromoted, so its dtype restores the native reference
    # precision without inspecting any device output values.
    dtype = out_t.dtype if out_t is not None else self_t.dtype
    x = self_t.detach().to(device="cpu", dtype=dtype)
    y = target_t.detach().to(device="cpu", dtype=dtype)
    weight = (
        weight_t.detach().to(device="cpu", dtype=dtype)
        if weight_t is not None
        else None
    )
    loss = _bce_loss_torch(x, y, weight)
    return _reduce_torch(loss, red)


def binary_cross_entropy_golden(
    input_data_x1, input_data_x2, input_data_weight=None, *, reduction="mean", **kwargs
):
    """
    Golden function for binary_cross_entropy.
    All the parameters (names and order) follow @binary_cross_entropy_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    input_data_x1, input_data_x2, input_data_weight = map(
        _demote_promoted, (input_data_x1, input_data_x2, input_data_weight)
    )
    ori_dtype = input_data_x1.dtype
    # fp16/bf16 are computed in fp32 and cast back on exit (kernel golden
    # caliber; exit rounding is absorbed by the tolerance contract).
    compute_dtype = (
        "float32" if ori_dtype in ("float16", "bfloat16") else str(ori_dtype)
    )
    x = torch.from_numpy(np.asarray(input_data_x1, dtype=compute_dtype))
    y = torch.from_numpy(np.asarray(input_data_x2, dtype=compute_dtype))
    weight = (
        torch.from_numpy(np.asarray(input_data_weight, dtype=compute_dtype))
        if input_data_weight is not None
        else None
    )
    loss = _bce_loss_torch(x, y, weight)
    loss = _reduce_torch(loss, reduction)
    return loss.numpy().astype(ori_dtype)


class BinaryCrossEntropyTestSpec:
    """BinaryCrossEntropy test spec (kernel / GEIR flow, numpy in and out)."""

    golden = binary_cross_entropy_golden
    third_party = {"torch": "torch.nn.functional.binary_cross_entropy"}
    tolerance = _TOLERANCE


class AclnnBinaryCrossEntropyTestSpec:
    """BinaryCrossEntropy test spec (aclnn flow, torch.Tensor in and out)."""

    golden = aclnn_binary_cross_entropy_golden
    third_party = {"torch": "torch.nn.functional.binary_cross_entropy"}
    tolerance = _TOLERANCE


def _e2e_bce_clamp_inputs(input, target, *rest, **kwargs):
    """Constrain E2E inputs to the operator's legal domain.

    binary_cross_entropy requires input and target in [0, 1]; the framework's
    default random inputs fall outside that range and the reference refuses to
    run. Preserve all legal probabilities, including 0/1, and leave weights
    unchanged: the API does not restrict them to a positive bounded range.

    The tensors are edited in place because the E2E flow discards the return
    value; the inputs are also returned so the hook satisfies the kernel-flow
    contract, where the returned sequence replaces the generated inputs.
    """
    input.copy_(input.where((input >= 0) & (input <= 1), input.abs().clamp(0.01, 0.99)))
    target.copy_(target.abs().clamp(0.0, 1.0))
    return (input, target, *rest)


def torch_binary_cross_entropy_golden(
    input,
    target,
    weight=None,
    size_average=None,
    reduce=None,
    reduction="mean",
    **kwargs,
):
    """E2E golden for torch.nn.functional.binary_cross_entropy.

    The parameter list mirrors the full torch signature positionally, because the
    E2E flow fills every parameter (inputs and attributes alike) by position.
    Match the legacy CPU framework reference at the input dtype, including
    intermediate rounding and overflow; do not promote the reference to float64.
    """
    weight_cpu = weight.detach().cpu() if weight is not None else None
    result = torch.nn.functional.binary_cross_entropy(
        input.detach().cpu(),
        target.detach().cpu(),
        weight=weight_cpu,
        size_average=size_average,
        reduce=reduce,
        reduction=reduction,
    )
    return [result]


class TorchBinaryCrossEntropyTestSpec:
    """BinaryCrossEntropy test spec (e2e flow).

    Registered because an E2E run was verified to dispatch to this operator:
    the eager profile reports kernel
    ``aclnnBinaryCrossEntropy_BinaryCrossEntropy_...``.
    """

    golden = torch_binary_cross_entropy_golden
    customize_inputs = _e2e_bce_clamp_inputs
    third_party = {"torch": "torch.nn.functional.binary_cross_entropy"}
    tolerance = _TOLERANCE
