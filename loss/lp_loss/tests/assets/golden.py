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

from typing import ClassVar

import numpy as np

__spec__ = {"lp_loss": "LpLossKernelSpec"}
__golden__ = {"kernel": {"lp_loss": "lp_loss_golden"}}

_REDUCTION_VALUES = ("none", "mean", "sum")

# Kernel dtype domain per op_host/lp_loss_def.cpp and op_graph/lp_loss_proto.h.
# stat_rel_err is the standard that runs against the CPU golden alone. The
# three-way cross_check standard additionally needs a third-party endpoint and
# reports GOLDEN_FAILURE where none is reachable, so it is selected per run via
# --compare cross_check rather than pinned here.
_TOL_FLOAT = {
    "float32": {"standard": "stat_rel_err"},
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
}


def lp_loss_golden(predict, label, *, p=1, reduction="mean", **kwargs):
    """
    Golden function for lp_loss.
    All the parameters (names and order) follow @lp_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        p: Required attribute of the operator. Only p=1 is supported.
        reduction: One of "none", "mean", "sum". Defaults to "mean", which is
                   the value that takes effect when the CSV omits the attribute.
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    # p is REQUIRED in lp_loss_def.cpp; fail loudly instead of silently
    # computing an L1 loss for an unsupported order.
    if int(p) != 1:
        raise ValueError(f"LpLoss only supports p=1, got p={p}")
    if reduction not in _REDUCTION_VALUES:
        raise ValueError(
            f"reduction must be one of {_REDUCTION_VALUES}, got {reduction!r}"
        )

    predict_shape = predict.shape
    predict_dtype = predict.dtype

    has_improve_precision = False
    if "float16" in predict_dtype.name:
        predict = predict.astype("float32")
        label = label.astype("float32")
        has_improve_precision = True

    loss = np.abs(np.subtract(predict, label))

    if reduction == "sum":
        loss = np.sum(loss)
    elif reduction == "mean":
        reduce_elts = 1.0
        for i in predict_shape:
            reduce_elts *= i
        if reduce_elts == 0:
            loss = np.array([np.nan], dtype=predict_dtype)
            loss = loss.reshape([1])
        else:
            cof = reduce_elts ** (-1)
            div_loss = np.multiply(loss, cof)
            loss = np.sum(div_loss)
    elif reduction == "none":
        pass

    if has_improve_precision:
        loss = loss.astype(predict_dtype, copy=False)

    return loss


class _LpLossTorchCompose:
    """Second reference for the kernel route, composed from torch primitives.

    Independent of lp_loss_golden: torch.abs/sub plus torch.sum/mean instead of
    the numpy path, so a shared mistake in the numpy reference does not hide a
    kernel defect. inf/nan propagate through torch's default semantics, matching
    the numpy reference and the kernel.
    """

    def __call__(self, predict, label, p=1, reduction="mean", **kwargs):
        del kwargs
        import torch

        if int(p) != 1:
            raise ValueError(f"LpLoss only supports p=1, got p={p}")
        if reduction not in _REDUCTION_VALUES:
            raise ValueError(
                f"reduction must be one of {_REDUCTION_VALUES}, got {reduction!r}"
            )

        orig_dtype = predict.dtype
        # Reduce in float32: float16/bfloat16 accumulation would dominate the
        # comparison against the device result.
        work_dtype = (
            torch.float32
            if orig_dtype in (torch.float16, torch.bfloat16)
            else orig_dtype
        )
        diff = torch.abs(predict.to(work_dtype) - label.to(work_dtype))

        if reduction == "none":
            return [diff.to(orig_dtype)]
        if diff.numel() == 0:
            # mean over an empty input divides by zero; sum over it is 0.
            fill = float("nan") if reduction == "mean" else 0.0
            return [torch.full([1], fill, dtype=orig_dtype)]
        result = diff.sum() if reduction == "sum" else diff.mean()
        return [result.to(orig_dtype)]


class LpLossKernelSpec:
    @staticmethod
    def golden(predict, label, p=1, reduction="mean", **kwargs):
        if int(p) != 1:
            raise ValueError(f"LpLoss only supports p=1, got p={p}")
        return [lp_loss_golden(predict, label, reduction=reduction, **kwargs)]

    third_party: ClassVar[dict] = {"torch": _LpLossTorchCompose}
    tolerance: ClassVar[dict] = _TOL_FLOAT
