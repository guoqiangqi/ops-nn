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
"""TestSpec for NLLLoss.

Reference source
----------------
``torch.ops.aten.nll_loss_forward`` on CPU -- the canonical framework
implementation, independent of the NPU operator under test. NumPy is used only
for dtype/container bridging, never for the reference mathematics.

Output protocol (follows nll_loss_def.cpp)
------------------------------------------
Two outputs, in order: ``y``, ``total_weight``.

``total_weight`` and ``reduction="none"``
-----------------------------------------
``docs/aclnnNLLLoss.md`` states that ``totalWeightOut`` "在reduction为非0(非none)
下输出值有效" -- the value is only contractually defined for ``mean``/``sum``.
This spec therefore suppresses that output for *every* ``reduction="none"`` case,
so the test judgement never asserts behaviour the public contract leaves open.

That matches the device code for 2-D/4-D input, where the kernel does not write
``total_weight`` at all: ``op_kernel/arch35/nll_loss_simt.h`` declares
``SimtComputeNLLLoss2dNone(blockId_, xDimN_, blockNums_, targetGm_,
ignoreIndex_, yGm_, isWeightPresent_, weightGm_, xGm_, xDimC_)`` -- no
``totalWeight_`` parameter -- and the 4-D none path (``DealingRedutionNoneFor4d``)
likewise never writes it.

The 1-D path is suppressed by contract, not because a defect is hidden: it does
write a value (``nll_loss_simt.h:78``/``:86``: ``= 0`` when the target is
ignored, else ``= weight[target]``), and that value was verified to match the
reference on all three 1-D ``none`` cases before this exemption was widened.
``mean``/``sum`` keep comparing ``total_weight`` on every rank, so the device
write path stays covered.

Suppression is expressed by returning ``None`` for that output, which the
consumer records as ``SUPPRESSED`` while keeping the output count aligned.
Returning fewer outputs instead would let the comparison silently skip the
output; fabricating a value, or adopting the uninitialised buffer content, would
both be invalid references.
"""

import numpy as np

__spec__ = {
    "nll_loss": "NllLossTestSpec",
    "torch.nn.functional.nll_loss": "TorchNllLossTestSpec",
}

__golden__ = {"kernel": {"nll_loss": "nll_loss_golden"}}

_REDUCTION_TO_INT = {"none": 0, "mean": 1, "sum": 2}

_LOW_PRECISION = ("float16", "bfloat16")


def _needs_upcast(dtype):
    name = str(getattr(dtype, "name", dtype))
    return any(low in name for low in _LOW_PRECISION)


def nll_loss_golden(
    x, target, weight, *, ignore_index=-100, reduction="mean", **kwargs
):
    """
    Golden function for nll_loss.
    All the parameters (names and order) follow @nll_loss_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Computes the reference with torch.ops.aten.nll_loss_forward on CPU for every
    input rank, so the 1-D and 2-D/4-D branches cannot drift apart. Low precision
    inputs are upcast to float32 before the reference call (the custom golden path
    is not auto-promoted) and the results are cast back to the IR output dtype.

    Args:
        x: logits, shape (C,) for 1-D or (N, C) / (N, C, H, W).
        target: class indices.
        weight: per-class weight, same length as C.
        ignore_index: target value to skip.
        reduction: "none" | "mean" | "sum".
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        [y, total_weight] following the IR output order. total_weight is None
        (reported as SUPPRESSED) whenever reduction="none", the case for which
        docs/aclnnNLLLoss.md declares the output value invalid; see the module
        docstring.
    """
    import torch

    out_dtype = x.dtype
    x_f = x.astype(np.float32) if _needs_upcast(x.dtype) else x
    weight_f = weight.astype(np.float32) if _needs_upcast(weight.dtype) else weight

    x_t = torch.from_numpy(np.ascontiguousarray(x_f))
    weight_t = torch.from_numpy(np.ascontiguousarray(weight_f))
    target_t = torch.from_numpy(np.ascontiguousarray(target).astype(np.int64))

    is_1d = x_t.dim() == 1
    if is_1d:
        # aten expects a 0-d target for 1-D input.
        target_t = target_t.reshape(())

    reduction_int = _REDUCTION_TO_INT.get(reduction, 1)

    y_t, total_weight_t = torch.ops.aten.nll_loss_forward(
        x_t, target_t, weight_t, reduction_int, ignore_index
    )

    y = y_t.numpy().astype(out_dtype, copy=False)

    # reduction="none": total_weight is documented as invalid, so do not judge it.
    if reduction_int == _REDUCTION_TO_INT["none"]:
        return [y, None]

    total_weight = np.asarray(total_weight_t.numpy()).reshape(-1)
    return [y, total_weight.astype(out_dtype, copy=False)]


class NllLossTestSpec:
    """NLLLoss test spec (kernel / GEIR flow, numpy in and out)."""

    golden = nll_loss_golden


def _e2e_nll_clamp_target(input, target, *rest, **kwargs):
    """Constrain E2E targets to the legal class range [0, C).

    The framework's default random int targets fall outside [0, C) and the
    reference raises "Target out of bounds".

    The tensor is edited in place because the E2E flow discards the return
    value; the inputs are also returned so the hook satisfies the kernel-flow
    contract, where the returned sequence replaces the generated inputs.
    """
    num_classes = input.shape[-1] if input.dim() > 1 else input.shape[0]
    target.copy_(target.abs() % num_classes)
    return (input, target, *rest)


def torch_nll_loss_golden(
    input,
    target,
    weight=None,
    size_average=None,
    ignore_index=-100,
    reduce=None,
    reduction="mean",
    **kwargs,
):
    """E2E golden for torch.nn.functional.nll_loss.

    The parameter list mirrors the full torch signature positionally, because the
    E2E flow fills every parameter (inputs and attributes alike) by position.
    Note the framework API returns only the loss, whereas the operator itself has
    two outputs; this spec covers the framework entry's single return value.
    """
    import torch

    out_dtype = input.dtype
    weight_cpu = weight.detach().float().cpu() if weight is not None else None
    result = torch.nn.functional.nll_loss(
        input.detach().float().cpu(),
        target.detach().to(torch.int64).cpu(),
        weight=weight_cpu,
        ignore_index=ignore_index,
        reduction=reduction,
    )
    return [result.to(out_dtype)]


class TorchNllLossTestSpec:
    """NLLLoss test spec (e2e flow).

    Registered because an E2E run was verified to dispatch to this operator:
    the eager profile reports kernel ``aclnnNLLLoss_NLLLossAiCore_NLLLoss``.
    """

    golden = torch_nll_loss_golden
    customize_inputs = _e2e_nll_clamp_target
