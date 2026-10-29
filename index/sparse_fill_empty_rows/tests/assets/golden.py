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


def sparse_fill_empty_rows_input(indices, values, dense_shape, default_value, **kwargs):
    """Provide the empty sparse input for the zero-width dense-shape case."""
    return [
        np.empty((0, 2), dtype=indices.dtype),
        np.empty((0,), dtype=values.dtype),
        np.array([dense_shape[0], 0], dtype=dense_shape.dtype),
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

    filled_rows = set(indices[:, 0].tolist())
    empty_rows = [row for row in range(rows) if row not in filled_rows]
    output_indices = [row.tolist() for row in indices]
    output_values = values.tolist()
    reverse_index_map = np.empty((indices.shape[0],), dtype=np.int64)
    offsets = {}
    for row_index, coordinate in enumerate(indices):
        row = int(coordinate[0])
        offsets[row] = offsets.get(row, 0) + 1
        reverse_index_map[row_index] = (
            sum(
                max(1, sum(int(item[0]) == prior for item in indices))
                for prior in range(row)
            )
            + offsets[row]
            - 1
        )
    for row in empty_rows:
        output_indices.append([row] + [0] * (indices.shape[1] - 1))
        output_values.append(np.asarray(default_value).item())
    return [
        np.asarray(output_indices, dtype=np.int64).reshape((-1, indices.shape[1])),
        np.asarray(output_values, dtype=values.dtype),
        np.asarray([row not in filled_rows for row in range(rows)], dtype=np.bool_),
        reverse_index_map,
    ]
