# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reference for x[i] *= scalar; kernel/GEIR and ACLNN use the same formula.

Use TTK Promote for floating-point three-party checks. CPU golden keeps the
supplied calculation dtype, including FP64, without casting to output_dtypes.
INT32 stays integer throughout, including scalar extraction and wraparound.
"""

from typing import ClassVar

import torch

__spec__ = {
    "foreach_mul_scalar_inplace": "ForeachMulScalarInplaceKernelSpec",
    "aclnnForeachMulScalarInplace": "ForeachMulScalarInplaceAclnnSpec",
}

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L2"},
    "float32": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "int32": {"standard": "binary_equal"},
}


def _as_tensor(value):
    """Convert input containers without changing their numerical precision."""
    import numpy as np

    if isinstance(value, torch.Tensor):
        return value
    array = np.asarray(value)
    if array.dtype.name == "bfloat16" or array.dtype == np.dtype("V2"):
        # NumPy BF16/void carriers need a bitwise view, not an FP32 cast.
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _multiply(x, scalar):
    # item() preserves Python int for INT32; float() would lose integer semantics.
    return torch._foreach_mul([_as_tensor(t) for t in x], _as_tensor(scalar).item())


def _kernel_golden(x_list, scalar, **kwargs):
    """Kernel/GEIR container adapter; TTK owns promotion, not the CSV output dtype."""
    results = []
    for out in _multiply(x_list, scalar):
        if out.dtype == torch.bfloat16:
            from ml_dtypes import bfloat16

            results.append(out.view(torch.uint16).numpy().view(bfloat16))
        else:
            results.append(out.numpy())
    return results


class _TorchKernel:
    """Bind the scalar at construction; __call__ only runs the competitor API."""

    def __init__(self, scalar):
        self.scalar = _as_tensor(scalar).item()

    def __call__(self, x):
        # Torch internally uses FP32 opmath for FP16/BF16, then stores in x.dtype.
        # No explicit dtype conversion here. TTK may reconstruct this class inside
        # each profiler iteration, so __init__ scalar.item() is not necessarily outside profiling.
        return torch._foreach_mul(x, self.scalar)


class _TorchAclnn(_TorchKernel):
    def __call__(self, xRef):
        return torch._foreach_mul(xRef, self.scalar)


class ForeachMulScalarInplaceKernelSpec:
    golden = staticmethod(_kernel_golden)
    third_party: ClassVar = {"torch": _TorchKernel}
    tolerance = _TOLERANCE


class ForeachMulScalarInplaceAclnnSpec:
    @staticmethod
    def golden(xRef, scalar, **kwargs):
        return _multiply(xRef, scalar)

    third_party: ClassVar = {"torch": _TorchAclnn}
    tolerance = _TOLERANCE
