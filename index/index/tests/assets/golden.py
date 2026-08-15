#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""IndexByTensor graph TestSpec and lower-Index compatibility golden.

IndexByTensor has no same-named ACLNN API.  Static eligible graphs lower to the
snake-case ``index`` kernel; other public graph shapes stay on the existing
fallback.  Indexing is a pure gather, so outputs are compared bit-for-bit.
"""

import numpy as np
import torch


__spec__ = {
    "index": "IndexKernelSpec",
    "index_by_tensor": "IndexByTensorSpec",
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
    # np.ascontiguousarray promotes a zero-dimensional array to shape (1,),
    # which changes Torch advanced-indexing semantics for scalar indices.
    # Preserve scalar rank and only copy arrays that are actually non-contiguous.
    array = np.asarray(value)
    if not array.flags.c_contiguous:
        array = np.ascontiguousarray(array)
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


def _restore_declared_index_shapes(indices, input_ori_shapes, input_position):
    """Undo TTK's scalar ``()`` to storage-shape ``(1,)`` normalization."""
    values = _as_tensor_list(indices)
    if not input_ori_shapes or len(input_ori_shapes) <= input_position:
        return values
    declared_shapes = input_ori_shapes[input_position]
    if not isinstance(declared_shapes, (list, tuple)):
        return values

    restored = []
    for value, shape in zip(values, declared_shapes):
        target = tuple(shape)
        if any(dim < 0 for dim in target):
            restored.append(value)
            continue
        expected_size = int(np.prod(target, dtype=np.int64)) if target else 1
        actual_size = (
            value.numel() if isinstance(value, torch.Tensor) else np.asarray(value).size
        )
        restored.append(
            value.reshape(target) if actual_size == expected_size else value
        )
    restored.extend(values[len(restored) :])
    return restored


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
    """Single Torch semantic core shared by Kernel and GEIR adapters."""
    if not any(isinstance(index, torch.Tensor) for index in indices):
        return [torch.clone(x)]
    return [torch.ops.aten.index.Tensor(x, indices)]


def _kernel_golden(x, indexed_sizes, indexed_strides, indices, **kwargs):
    del indexed_strides
    indices = _restore_declared_index_shapes(indices, kwargs.get("input_ori_shapes"), 3)
    x_tensor = _numpy_to_torch(x)
    index_list = _kernel_index_list(x_tensor, indexed_sizes, indices)
    return [_torch_to_numpy(output) for output in _compute(x_tensor, index_list)]


def _index_by_tensor_golden(x, indices, indices_mask, **kwargs):
    indices = _restore_declared_index_shapes(indices, kwargs.get("input_ori_shapes"), 1)
    x_tensor = _numpy_to_torch(x)
    index_list = _kernel_index_list(x_tensor, indices_mask, indices)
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


class _IndexByTensorCompose:
    """GPU competitor adapter for the public IndexByTensor signature."""

    def __init__(self, indices_mask=None, **kwargs):
        del kwargs
        self.indices_mask = [] if indices_mask is None else _mask_values(indices_mask)

    def __call__(self, x, indices, **kwargs):
        del kwargs
        index_list = _kernel_index_list(x, self.indices_mask, indices)
        return _compute(x, index_list)


class IndexByTensorSpec:
    """GEIR public path, including fusion-eligible and fallback cases."""

    @staticmethod
    def golden(x, indices, indices_mask=None, **kwargs):
        return _index_by_tensor_golden(x, indices, indices_mask, **kwargs)

    third_party = {"torch": _IndexByTensorCompose}
    tolerance = _TOL


def index_golden(x, indexed_sizes, indexed_strides, indices, **kwargs):
    """Compatibility entry; parameter names and order follow index_def.cpp."""
    return _kernel_golden(x, indexed_sizes, indexed_strides, indices, **kwargs)[0]
