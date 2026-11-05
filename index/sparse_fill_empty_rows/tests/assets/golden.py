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

__golden__ = {"kernel": {"sparse_fill_empty_rows": "sparse_fill_empty_rows_golden"}}
__input__ = {"kernel": {"sparse_fill_empty_rows": "sparse_fill_empty_rows_input"}}


def sparse_fill_empty_rows_input(
    indices, values, dense_shape, default_value, *, testcase_name="", **kwargs
):
    """Provide deterministic inputs for sparse fill regression cases."""
    if testcase_name == "golden_missing_first_row":
        return [
            np.array([[1, 0]], dtype=indices.dtype),
            np.array([5], dtype=values.dtype),
            np.array([3, 2], dtype=dense_shape.dtype),
            np.asarray(7, dtype=default_value.dtype),
        ]
    if testcase_name == "golden_unordered_duplicate_rows":
        return [
            np.array([[2, 1], [0, 0], [2, 0]], dtype=indices.dtype),
            np.array([9, 5, 6], dtype=values.dtype),
            np.array([4, 3], dtype=dense_shape.dtype),
            np.asarray(7, dtype=default_value.dtype),
        ]
    return [
        np.empty((0, 2), dtype=indices.dtype),
        np.empty((0,), dtype=values.dtype),
        np.array([2, 0], dtype=dense_shape.dtype),
        np.asarray(77, dtype=default_value.dtype),
    ]


def sparse_fill_empty_rows_golden(
    indices, values, dense_shape, default_value, **kwargs
):
    rows = int(dense_shape[0]) if dense_shape.size else 0
    if indices.shape[0] == 0 and np.any(dense_shape == 0):
        return [
            np.empty((0, indices.shape[1]), dtype=np.int64),
            np.empty((0,), dtype=values.dtype),
            np.ones((rows,), dtype=np.bool_),
            np.empty((0,), dtype=np.int64),
        ]

    row_indices = [[] for _ in range(rows)]
    for input_index, coordinate in enumerate(indices):
        row_indices[int(coordinate[0])].append(input_index)

    output_indices = []
    output_values = []
    reverse_index_map = np.empty((indices.shape[0],), dtype=np.int64)
    filled_rows = np.zeros((rows,), dtype=np.bool_)
    for row, input_indices in enumerate(row_indices):
        if input_indices:
            filled_rows[row] = True
            for input_index in input_indices:
                reverse_index_map[input_index] = len(output_values)
                output_indices.append(indices[input_index].tolist())
                output_values.append(values[input_index].item())
        else:
            output_indices.append([row] + [0] * (indices.shape[1] - 1))
            output_values.append(np.asarray(default_value).item())
    return [
        np.asarray(output_indices, dtype=np.int64).reshape((-1, indices.shape[1])),
        np.asarray(output_values, dtype=values.dtype),
        np.logical_not(filled_rows),
        reverse_index_map,
    ]
