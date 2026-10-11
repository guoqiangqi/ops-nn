#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License"). Please refer to the License for details.
# This file is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
# implied, including but not limited to non-infringement, merchantability, or fitness for a particular purpose.
# See LICENSE in the root of the software repository for the full text of the License.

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


def sparse_fill_empty_rows_golden(indices, values, dense_shape, default_value, **kwargs):
    return [
        np.empty((0, 2), dtype=np.int64),
        np.empty((0,), dtype=values.dtype),
        np.ones((2,), dtype=np.bool_),
        np.empty((0,), dtype=np.int64),
    ]
