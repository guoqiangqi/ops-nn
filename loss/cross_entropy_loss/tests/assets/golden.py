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
"""TestSpec for CrossEntropyLoss.

Reference source
----------------
``torch.ops.aten.cross_entropy_loss`` plus ``torch.nn.functional.log_softmax``
on CPU -- the canonical framework implementation, independent of the NPU
operator under test. NumPy is used only for dtype/container bridging, never for
the reference mathematics.

Output protocol (follows cross_entropy_loss_def.cpp)
----------------------------------------------------
Four outputs, in order: ``loss``, ``log_prob``, ``zloss``, ``lse_for_zloss``.

``zloss`` / ``lse_for_zloss``
----------------------------
Both are declared REQUIRED in the OpDef but no implementation writes them:

* ``op_host/cross_entropy_loss_infershape.cpp`` only touches
  ``OUTPUT_LOSS_IDX`` (0) and ``OUTPUT_LOGPROB_IDX`` (1) -- neither
  ``InferShapeForCrossEntropyLoss`` nor ``InferDataTypeForCrossEntropyLoss``
  assigns a shape or a dtype to outputs 2 and 3.
* in ``op_kernel/arch35/`` the names ``zloss`` / ``lseForZloss`` appear only in
  the kernel entry signatures (``cross_entropy_loss_full_load.h``,
  ``cross_entropy_loss_ar_big_c.h``, ``cross_entropy_loss_empty.h``); no
  GlobalTensor is bound to them and nothing is ever copied back.

Because there is no device-side value to compare against, this spec returns
``None`` for those two outputs, which the consumer records as ``SUPPRESSED``
while keeping the output count aligned. Returning fewer outputs instead would
let the comparison silently skip them; fabricating a value, or adopting the
uninitialised buffer content, would both be invalid references.

The existing kernel test set is consistent with that reading: in
``tests/st/arch35/ttk_kernel_cross_entropy_loss.csv`` all 80 cases leave
``return_zloss`` absent or ``False`` and ``lse_square_scale_for_zloss`` absent
or ``0.0``, i.e. the zloss feature is never exercised.

``loss`` shape
--------------
InferShape makes ``loss`` rank 1 always: ``(N,)`` for ``reduction="none"``,
else ``(1,)`` (``LOSS_SHAPE``). The reference is reshaped to match.
"""

import numpy as np

__spec__ = {
    "cross_entropy_loss": "CrossEntropyLossTestSpec",
    "aclnnCrossEntropyLoss": "AclnnCrossEntropyLossTestSpec",
}

__golden__ = {
    "kernel": {"cross_entropy_loss": "cross_entropy_loss_golden"},
    "aclnn": {"aclnnCrossEntropyLoss": "aclnn_cross_entropy_loss_golden"},
}

_REDUCTION_MAP = {"none": 0, "mean": 1, "sum": 2}


def _to_torch_f32(tensor):
    import torch

    if tensor is None:
        return None
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().to(torch.float32)
    arr = np.asarray(tensor)
    if arr.dtype not in (
        np.float16,
        np.float32,
        np.float64,
        np.int32,
        np.int64,
        np.int16,
        np.int8,
        np.uint8,
    ):
        arr = arr.astype(np.float32)
    return torch.from_numpy(arr).to(torch.float32)


def _compute_loss_and_logprob(
    logits_t, targets_t, weight_t, reduction, ignore_index, label_smoothing
):
    import torch
    import torch.nn.functional as F

    N, C = logits_t.shape[0], logits_t.shape[1]

    if N == 0 or C == 0:
        if reduction == "none":
            loss = torch.zeros((N,), dtype=torch.float32)
        elif reduction == "mean":
            loss = torch.full((1,), float("nan"), dtype=torch.float32)
        else:
            loss = torch.zeros((1,), dtype=torch.float32)
        log_prob = F.log_softmax(logits_t, dim=-1)
        return loss, log_prob

    reduction_int = _REDUCTION_MAP.get(reduction, 1)

    loss = torch.ops.aten.cross_entropy_loss(
        logits_t,
        targets_t,
        weight_t,
        reduction=reduction_int,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )

    log_prob = F.log_softmax(logits_t, dim=-1)

    if reduction != "none" and loss.dim() == 0:
        loss = loss.unsqueeze(0)

    return loss, log_prob


def cross_entropy_loss_golden(
    input,
    target,
    weight=None,
    *,
    reduction="mean",
    ignore_index=-100,
    label_smoothing=0.0,
    lse_square_scale_for_zloss=0.0,
    return_zloss=False,
    **kwargs,
):
    """
    Golden function for cross_entropy_loss.
    All the parameters (names and order) follow @cross_entropy_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Computes the reference with torch.ops.aten.cross_entropy_loss (loss) and
    torch.nn.functional.log_softmax (log_prob) on CPU. Low precision inputs are
    upcast to float32 before the reference call (the custom golden path is not
    auto-promoted) and the results are cast back to the IR output dtype.

    Args:
        input: logits, shape (N, C).
        target: class indices, shape (N,), int32 or int64.
        weight: optional per-class weight, shape (C,).
        reduction: "none" | "mean" | "sum".
        ignore_index: target value to skip.
        label_smoothing: smoothing factor in [0, 1).
        lse_square_scale_for_zloss: zloss coefficient (unused, see module docstring).
        return_zloss: whether zloss is requested (unused, see module docstring).
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [loss, log_prob, zloss, lse_for_zloss] following the IR output order.
        zloss and lse_for_zloss are None (reported as SUPPRESSED) because no
        implementation writes them; see the module docstring.
    """
    del lse_square_scale_for_zloss, return_zloss

    if isinstance(reduction, bytes):
        reduction = reduction.decode()

    out_dtype = np.asarray(input).dtype

    logits_t = _to_torch_f32(input)
    weight_t = _to_torch_f32(weight) if weight is not None else None

    import torch

    target_t = torch.from_numpy(np.ascontiguousarray(target).astype(np.int64))

    loss, log_prob = _compute_loss_and_logprob(
        logits_t,
        target_t,
        weight_t,
        reduction,
        int(ignore_index),
        float(label_smoothing),
    )

    return [
        loss.numpy().astype(out_dtype, copy=False),
        log_prob.numpy().astype(out_dtype, copy=False),
        None,
        None,
    ]


class CrossEntropyLossTestSpec:
    """CrossEntropyLoss test spec (kernel / GEIR flow, numpy in and out)."""

    golden = cross_entropy_loss_golden
    third_party = {"torch": "torch.nn.functional.cross_entropy"}


def aclnn_cross_entropy_loss_golden(
    input,
    target,
    weight,
    reduction,
    ignore_index,
    label_smoothing,
    lse_square_scale_for_zloss,
    return_zloss,
    loss_out,
    log_prob_out,
    zloss_out,
    lse_for_zloss_out,
    **kwargs,
):
    """
    Aclnn golden for aclnnCrossEntropyLoss.
    All the parameters (name & order) follow \
        function `aclnnCrossEntropyLossGetWorkspaceSize` in @aclnn_cross_entropy_loss.h \
        without `workspaceSize` & `executor`.
    When all dtypes are natively supported by torch, \
        the Tensors in the parameters are all torch.Tensor. \
        Conversely, when not, the Tensors in the parameters are all numpy.ndarray.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        (loss, log_prob, zloss, lse_for_zloss) as torch.Tensor or numpy.ndarray.
    """
    import torch

    del loss_out, log_prob_out, zloss_out, lse_for_zloss_out

    if isinstance(reduction, bytes):
        reduction = reduction.decode()

    is_torch_tensor = isinstance(input, torch.Tensor)
    out_dtype = input.dtype

    logits_t = _to_torch_f32(input)
    if weight is not None:
        weight_t = _to_torch_f32(weight)
    else:
        weight_t = None
    if isinstance(target, torch.Tensor):
        target_t = target.to(torch.int64)
    else:
        target_t = torch.from_numpy(np.asarray(target)).to(torch.int64)

    loss, log_prob = _compute_loss_and_logprob(
        logits_t, target_t, weight_t, reduction, ignore_index, label_smoothing
    )

    if is_torch_tensor:
        return (
            loss.to(out_dtype),
            log_prob.to(out_dtype),
            None,
            None,
        )
    return (
        loss.numpy().astype(out_dtype, copy=False),
        log_prob.numpy().astype(out_dtype, copy=False),
        None,
        None,
    )


class AclnnCrossEntropyLossTestSpec:
    """CrossEntropyLoss test spec (aclnn flow, torch.Tensor in and out)."""

    golden = aclnn_cross_entropy_loss_golden
