#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Index multi-path TestSpec and compatibility golden.

The kernel/GEIR path uses the snake-case ``index`` registration.  The public
``aclnnIndex`` path and its PyTorch dispatch path use the same Torch indexing
core with their own signatures.  Index is a pure gather, so every supported
dtype is compared bit-for-bit.
"""

import numpy as np
import torch


__spec__ = {
    "index": "IndexKernelSpec",
    "aclnnIndex": "IndexAclnnSpec",
    "torch.ops.aten.index.Tensor": "IndexTorchSpec",
}

__golden__ = {
    "kernel": {
        "index": "index_golden",
    },
}


_TOL = {
    "float64": {"standard": "binary_equal"},
    "float32": {"standard": "binary_equal"},
    "float16": {"standard": "binary_equal"},
    "bfloat16": {"standard": "binary_equal"},
    "complex64": {"standard": "binary_equal"},
    "int8": {"standard": "binary_equal"},
    "int16": {"standard": "binary_equal"},
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
    "uint8": {"standard": "binary_equal"},
    "bool": {"standard": "binary_equal"},
}


def _numpy_to_torch(value):
    if isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(value)
    if "bfloat16" in array.dtype.name:
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _torch_to_numpy(value):
    tensor = value.detach().cpu().contiguous()
    if tensor.dtype == torch.bfloat16:
        from ml_dtypes import bfloat16

        return tensor.view(torch.int16).numpy().view(bfloat16)
    return tensor.numpy()


def _as_tensor_list(values):
    if values is None:
        return []
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]


def _mask_values(indexed_sizes):
    if isinstance(indexed_sizes, str):
        text = indexed_sizes.strip().strip("[]()")
        return [] if not text else [int(value.strip()) for value in text.split(",")]
    if isinstance(indexed_sizes, torch.Tensor):
        return [
            int(value) for value in indexed_sizes.detach().cpu().reshape(-1).tolist()
        ]
    return [int(value) for value in np.asarray(indexed_sizes).reshape(-1).tolist()]


def _kernel_index_list(x, indexed_sizes, indices, static_mask=None):
    mask = static_mask if static_mask is not None else _mask_values(indexed_sizes)
    if len(mask) > x.dim():
        raise ValueError("indexed_sizes length must not exceed the rank of x")
    if any(value not in (0, 1) for value in mask):
        raise ValueError("indexed_sizes values must be 0 or 1")

    index_tensors = [_numpy_to_torch(value) for value in _as_tensor_list(indices)]
    result = []
    index_pos = 0
    for value in mask:
        if value == 0:
            result.append(None)
            continue
        if index_pos >= len(index_tensors):
            raise ValueError("indexed_sizes contains more indexed axes than indices")
        result.append(index_tensors[index_pos])
        index_pos += 1
    if index_pos != len(index_tensors):
        raise ValueError("indices contains more tensors than indexed axes")
    result.extend([None] * (x.dim() - len(mask)))
    return result


def _compute(x, indices):
    """Single Torch semantic core shared by kernel, ACLNN, and e2e adapters."""
    if not any(isinstance(index, torch.Tensor) for index in indices):
        return [torch.clone(x)]
    return [torch.ops.aten.index.Tensor(x, indices)]


def _kernel_golden(x, indexed_sizes, indexed_strides, indices, **kwargs):
    del indexed_strides, kwargs
    x_tensor = _numpy_to_torch(x)
    index_list = _kernel_index_list(x_tensor, indexed_sizes, indices)
    return [_torch_to_numpy(output) for output in _compute(x_tensor, index_list)]


class _IndexKernelCompose:
    """GPU competitor adapter for the four-input Index kernel signature."""

    def __init__(self, indexed_sizes=None, **kwargs):
        del kwargs
        self.static_mask = (
            None if indexed_sizes is None else _mask_values(indexed_sizes)
        )

    def __call__(self, x, indexed_sizes, indexed_strides, indices, **kwargs):
        del indexed_strides, kwargs
        index_list = _kernel_index_list(x, indexed_sizes, indices, self.static_mask)
        return _compute(x, index_list)


class IndexKernelSpec:
    """Kernel and GEIR: NumPy inputs and NumPy-list outputs."""

    @staticmethod
    def golden(x, indexed_sizes, indexed_strides, indices, **kwargs):
        return _kernel_golden(x, indexed_sizes, indexed_strides, indices, **kwargs)

    third_party = {"torch": _IndexKernelCompose}
    tolerance = _TOL


class IndexAclnnSpec:
    """aclnnIndex: ``self`` plus an optional TensorList of indices."""

    @staticmethod
    def golden(self, indices, **kwargs):
        del kwargs
        return _compute(self, _as_tensor_list(indices))

    # Reserved until TTK consumes third-party results for the ACLNN pathway.
    third_party = {"torch": "torch.ops.aten.index.Tensor"}
    tolerance = _TOL


class IndexTorchSpec:
    """PyTorch PrivateUse1 dispatch for aten::index.Tensor."""

    @staticmethod
    def golden(self, indices, **kwargs):
        del kwargs
        return _compute(self, _as_tensor_list(indices))

    # Reserved until TTK consumes third-party results for the e2e pathway.
    third_party = {"torch": "torch.ops.aten.index.Tensor"}
    tolerance = _TOL


def index_golden(x, indexed_sizes, indexed_strides, indices, **kwargs):
    """Compatibility entry; parameter names and order follow index_def.cpp."""
    return _kernel_golden(x, indexed_sizes, indexed_strides, indices, **kwargs)[0]
