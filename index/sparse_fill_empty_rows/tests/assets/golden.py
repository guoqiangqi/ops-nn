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
    """Use an empty sparse input and a dense shape with a zero-width dimension."""
    return [
        np.empty((0, 2), dtype=indices.dtype),
        np.empty((0,), dtype=values.dtype),
        np.array([2, 0], dtype=dense_shape.dtype),
        np.asarray(77, dtype=default_value.dtype),
    ]


def sparse_fill_empty_rows_golden(
    indices, values, dense_shape, default_value, **kwargs
):
    return [
        np.empty((0, 2), dtype=np.int64),
        np.empty((0,), dtype=values.dtype),
        np.ones((2,), dtype=np.bool_),
        np.empty((0,), dtype=np.int64),
    ]
