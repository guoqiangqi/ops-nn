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
"""TTK TestSpec for the SeluGrad Kernel/GEIR and ACLNN paths."""

import numpy as np
import torch


__spec__ = {
    "selu_grad": "SeluGradKernelSpec",
    "aclnnSeluBackward": "SeluGradAclnnSpec",
}
__input__ = {"kernel": {"selu_grad": "selu_grad_input"}}


_SCALE = 1.0507009873554804934193349852946
_ALPHA = 1.6732632423543772848170429916717

_KERNEL_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
}

_ACLNN_TOLERANCE = {
    "float32": {"standard": "stat_rel_err"},
    "float16": {"standard": "stat_rel_err"},
    "bfloat16": {"standard": "stat_rel_err"},
    "int32": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
}


def _numpy_to_torch(array):
    """Bridge a Kernel-path ndarray to torch without doing reference math in NumPy."""
    array = np.asarray(array)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_to_numpy(tensor, target_dtype):
    """Bridge a torch result back to the dtype requested by the Kernel path."""
    tensor = tensor.detach().cpu()
    if target_dtype.name == "bfloat16":
        from ml_dtypes import bfloat16

        return tensor.view(torch.int16).numpy().view(bfloat16)
    return tensor.numpy().astype(target_dtype, copy=False)


def _saturating_rint_cast(value, target_dtype):
    """Round to nearest integer, then keep the result in the destination range."""
    limits = torch.iinfo(target_dtype)
    # The FP32 arithmetic result is already fixed.  FP64 is used only so the
    # int32 upper bound remains exactly representable while saturation is applied.
    rounded = torch.round(value).to(torch.float64)
    return torch.clamp(rounded, min=limits.min, max=limits.max).to(target_dtype)


def _selu_grad_reference(gradients, outputs):
    """Call the direct PyTorch competitor after reproducing the Kernel promotion chain."""
    output_dtype = gradients.dtype
    compute_dtype = (
        torch.float32
        if output_dtype in (torch.float16, torch.bfloat16)
        or not gradients.is_floating_point()
        else output_dtype
    )

    # All promotions happen before comparison or arithmetic, as required by
    # the Golden remediation contract.
    gradients_compute = gradients.to(compute_dtype)
    outputs_compute = outputs.to(compute_dtype)

    result = torch.ops.aten.elu_backward(
        gradients_compute, _ALPHA, _SCALE, 1.0, True, outputs_compute
    )

    if output_dtype == torch.int32:
        # DAV_3510 supports direct int32 <-> float conversion.  Do not insert
        # an FP16 transit here: it loses integers above 2048 and can overflow.
        return _saturating_rint_cast(result, output_dtype)
    if output_dtype in (torch.int8, torch.uint8):
        # These two dtypes retain the hardware-required float -> half -> int path.
        return _saturating_rint_cast(result.to(torch.float16), output_dtype)
    return result.to(output_dtype)


class SeluGradKernelSpec:
    """Kernel/GEIR path: ndarray inputs and ndarray-list output."""

    @staticmethod
    def golden(gradients, outputs, **kwargs):
        target_dtype = np.asarray(gradients).dtype
        result = _selu_grad_reference(
            _numpy_to_torch(gradients), _numpy_to_torch(outputs)
        )
        return [_torch_to_numpy(result, target_dtype)]

    class ThirdPartyImpl:
        """Direct native-dtype PyTorch competitor for cross-check."""

        def __init__(self, **kwargs):
            pass

        def __call__(self, gradients, outputs, **kwargs):
            return [
                torch.ops.aten.elu_backward(
                    gradients, _ALPHA, _SCALE, 1.0, True, outputs
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _KERNEL_TOLERANCE


class SeluGradAclnnSpec:
    """ACLNN path: torch.Tensor inputs and torch.Tensor-list output."""

    @staticmethod
    def golden(gradOutput, result, gradInput=None, **kwargs):
        return [_selu_grad_reference(gradOutput, result)]

    class ThirdPartyImpl:
        """Direct native-dtype PyTorch competitor for ACLNN."""

        def __init__(self, **kwargs):
            pass

        def __call__(self, gradOutput, result, gradInput=None, **kwargs):
            return [
                torch.ops.aten.elu_backward(
                    gradOutput, _ALPHA, _SCALE, 1.0, True, result
                )
            ]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = _ACLNN_TOLERANCE


def selu_grad_input(gradients, outputs, **kwargs):
    """Inject deterministic values for the focused Kernel regression cases."""
    gradients = np.array(gradients, copy=True)
    outputs = np.array(outputs, copy=True)
    testcase_name = kwargs.get("testcase_name", "")

    if testcase_name == "selu_grad_int32_direct_cast":
        gradients[...] = np.array(
            [2049, 4097, 65504, 1, -2049, 16777215, 16777216, 16777217],
            dtype=gradients.dtype,
        ).reshape(gradients.shape)
        outputs[...] = np.array([1, 1, 1, 0, -1, 1, 1, 1], dtype=outputs.dtype).reshape(
            outputs.shape
        )
    elif testcase_name == "selu_grad_float32_zero_boundary":
        gradients[...] = np.array(
            [1.0, -1.0, 2.0, -2.0], dtype=gradients.dtype
        ).reshape(gradients.shape)
        outputs[...] = np.zeros(outputs.shape, dtype=outputs.dtype)

    return [gradients, outputs]


# Not registered in __spec__: no torch-npu E2E, TensorFlow, or ONNX path is delivered.
