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

__spec__ = {
    "mse_loss": "MseLossTestSpec",
    "aclnnMseLoss": "AclnnMseLossTestSpec",
    "torch.nn.functional.mse_loss": "TorchMseLossTestSpec",
}

__golden__ = {
    "kernel": {"mse_loss": "mse_loss_golden"},
    "aclnn": {"aclnnMseLoss": "aclnn_mse_loss_golden"},
}

_REDUCTION_INT_TO_STR = {0: "none", 1: "mean", 2: "sum"}


def aclnn_mse_loss_golden(self_t, target_t, reduction, out_t=None, **kwargs):
    import torch

    red = _REDUCTION_INT_TO_STR.get(int(reduction), "mean")
    diff = self_t - target_t
    sqr = diff * diff
    if red == "sum":
        result = sqr.to(torch.float32).sum()
    elif red == "mean":
        result = sqr.to(torch.float32).sum() / sqr.numel()
    else:
        result = sqr
    # Ascend ReduceSumOp produces nan when input contains inf (overflow in sqr)
    if red in ("sum", "mean") and torch.isinf(sqr.to(torch.float32)).any():
        result = torch.tensor(float("nan"), dtype=torch.float32)
    if out_t is not None and hasattr(out_t, "dtype"):
        result = result.to(out_t.dtype)
    return result


def mse_loss_golden(input0, input1, *, reduction="mean", **kwargs):
    """
    Golden function for mse_loss.
    All the parameters (names and order) follow @mse_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    For reduction="none" the output keeps the input shape, as required by
    @mse_loss_infershape.cpp. (The reference previously flattened the inputs and
    returned a 1-D result, which mismatched the declared output shape.)

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [y]: shape == input shape for reduction="none", scalar otherwise.
    """
    ori_dtype = input0.dtype
    predict = input0
    label = input1

    if "float16" in ori_dtype.name:
        predict = predict.astype("float32")
        label = label.astype("float32")

    res = np.subtract(predict, label)
    res_sqr = np.multiply(res, res)

    axis_d = tuple(range(res_sqr.ndim))
    if reduction == "mean":
        reduce_elts = float(res_sqr.size)
        y = np.sum(res_sqr, axis=axis_d, keepdims=False)
        y = np.multiply(y, reduce_elts ** (-1))
    elif reduction == "sum":
        y = np.sum(res_sqr, axis=axis_d, keepdims=False)
    else:
        y = res_sqr

    return [np.asarray(y).astype(ori_dtype, copy=False)]


def torch_mse_loss_golden(
    input,
    target,
    size_average=None,
    reduce=None,
    reduction="mean",
    weight=None,
    **kwargs,
):
    """E2E golden for torch.nn.functional.mse_loss.

    The parameter list mirrors the full torch signature positionally, because the
    E2E flow fills every parameter (inputs and attributes alike) by position.
    Inputs arrive as torch.Tensor already on the device; the reference is computed
    on CPU in float32 and cast back to the input dtype.
    """
    import torch

    out_dtype = input.dtype
    result = torch.nn.functional.mse_loss(
        input.detach().float().cpu(),
        target.detach().float().cpu(),
        reduction=reduction,
    )
    return [result.to(out_dtype)]


class MseLossTestSpec:
    """MseLoss test spec (kernel / GEIR flow, numpy in and out)."""

    golden = mse_loss_golden
    third_party = {"torch": "torch.nn.functional.mse_loss"}


class AclnnMseLossTestSpec:
    """MseLoss test spec (aclnn flow, torch.Tensor in and out)."""

    golden = aclnn_mse_loss_golden


class TorchMseLossTestSpec:
    """MseLoss test spec (e2e flow).

    Registered because the E2E run was verified to dispatch to this operator:
    the eager profile reports kernel ``aclnnMseLoss_MseLossV1_MseLoss``.
    """

    golden = torch_mse_loss_golden
