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
__golden__ = {
    "kernel": {
        "mat_mul_v3": "mat_mul_v3_golden"
    }
}

import torch
import numpy as np
import re
from ml_dtypes import bfloat16

DTYPE_TO_FRACTAL = {
    'float16': (16, 16),
    'bfloat16': (16, 16),
    'float32': (16, 8),
    'int8': (16, 32),
}

RESOLVE_DTYPE_MAP = {
    'bfloat16': bfloat16,
    'float16': np.float16,
    'float32': np.float32,
    'int8': np.int8,
    'int32': np.int32,
}


def _ceil_div(a, b):
    return (a + b - 1) // b


def _align(a, b):
    return _ceil_div(a, b) * b


def _fractal_shape(dtype_str):
    if dtype_str in DTYPE_TO_FRACTAL:
        return DTYPE_TO_FRACTAL[dtype_str]
    res = re.match(r'[^\d]+(\d+)', dtype_str)
    if res:
        bit_width = int(res[1])
        return 16, (32 * 8) // bit_width
    return 16, 16


def _gen_axes_for_transpose(offset, base):
    return [x for x in range(offset)] + [x + offset for x in base]


def _nz_to_nd(data, dtype_str, ori_shape=None):
    m0, n0 = _fractal_shape(dtype_str)
    batch_dims = data.shape[:-4]
    n1, m1 = data.shape[-4], data.shape[-3]
    padded_shape = list(batch_dims) + [m1 * m0, n1 * n0]
    array_trans = _gen_axes_for_transpose(len(data.shape) - 4, [1, 2, 0, 3])
    data = data.transpose(*array_trans).reshape(padded_shape)
    if ori_shape is not None:
        m_ori, n_ori = ori_shape[-2:]
        slices = [slice(None)] * len(batch_dims) + [slice(None, m_ori), slice(None, n_ori)]
        data = data[tuple(slices)]
    return data


def _nd_to_fractal_nz(data, trans_align_nd=False):
    ori_shape = data.shape
    m_ori, n_ori = ori_shape[-2:]
    batch_ori = ori_shape[:-2]
    batch_num = len(batch_ori)
    batch_padding = ((0, 0),) * batch_num
    dtype_str = data.dtype.name if hasattr(data.dtype, 'name') else str(data.dtype)
    m0, n0 = _fractal_shape(dtype_str)
    m1, n1 = _ceil_div(m_ori, m0), _ceil_div(n_ori, n0)
    padding_m = m1 * m0 - m_ori
    padding_n = n1 * n0 - n_ori
    data = np.pad(data, batch_padding + ((0, padding_m), (0, padding_n)), 'constant')
    if trans_align_nd:
        return data
    array_trans = _gen_axes_for_transpose(len(data.shape) - 2, [2, 0, 1, 3])
    data = data.reshape(batch_ori + (m1, m0, n1, n0)).transpose(*array_trans)
    return data


def _hf_32_input_generate(input_fp32):
    input_hf32 = input_fp32.view(np.int32)
    input_hf32 = np.right_shift(np.right_shift(input_hf32, 11) + 1, 1)
    input_hf32 = np.left_shift(input_hf32, 12)
    input_hf32 = input_hf32.view(np.float32)
    return input_hf32


def _get_safe(container, idx, out_of_range=None):
    if container is None or len(container) == 0:
        return out_of_range
    if len(container) == 1:
        return container[0]
    if idx >= len(container) or idx < -len(container):
        if out_of_range is not None:
            return out_of_range
    return container[idx]


def _resolve_output_dtype(output_dtypes):
    if not output_dtypes:
        return np.float32
    dtype_str = output_dtypes[0] if isinstance(output_dtypes, (list, tuple)) else output_dtypes
    if isinstance(dtype_str, str) and dtype_str in RESOLVE_DTYPE_MAP:
        return RESOLVE_DTYPE_MAP[dtype_str]
    try:
        return np.dtype(dtype_str)
    except Exception:
        return np.float32


def _to_float_tensor(arr, dtype_name):
    if dtype_name in ("float16", "bfloat16"):
        arr = torch.from_numpy(arr.astype(np.float32))
    elif dtype_name in ("float32",):
        arr = torch.from_numpy(arr)
    else:
        arr = torch.from_numpy(arr.astype(np.float32))
    return arr


def _get_dtype_name(arr):
    if arr is None:
        return None
    return arr.dtype.name if hasattr(arr.dtype, 'name') else str(arr.dtype)


def mat_mul_v3_golden(x1, x2, bias=None, offset_w=None, *,
                      transpose_x1: bool = False,
                      transpose_x2: bool = False,
                      offset_x: int = 0, **kwargs):
    input_formats = kwargs.get('input_formats', ())
    output_formats = kwargs.get('output_formats', ())
    impl_mode = kwargs.get('impl_mode', kwargs.get('opImplMode', None))
    enable_hf32 = kwargs.get('enable_hf32', None)
    output_dtypes = kwargs.get('output_dtypes')
    out_dtype = _resolve_output_dtype(output_dtypes) if output_dtypes else np.float32

    x1_dtype = _get_dtype_name(x1)
    x2_dtype = _get_dtype_name(x2)
    bias_dtype = _get_dtype_name(bias)

    format_x1 = _get_safe(input_formats, 0, 'ND')
    format_x2 = _get_safe(input_formats, 1, 'ND')
    format_bias = _get_safe(input_formats, 2, 'ND')
    format_out = _get_safe(output_formats, 0, 'ND')

    impl_mode_val = impl_mode if impl_mode is not None else None
    is_hf32 = impl_mode_val == 64 and x1_dtype == 'float32'

    input_ori_shapes = kwargs.get('input_ori_shapes', None)

    x1 = np.asarray(x1)
    x2 = np.asarray(x2)

    if format_x1 == 'FRACTAL_NZ':
        x1_ori = _get_safe(input_ori_shapes, 0, None) if input_ori_shapes else None
        x1 = _nz_to_nd(x1, x1_dtype, x1_ori)
    if format_x2 == 'FRACTAL_NZ':
        x2_ori = _get_safe(input_ori_shapes, 1, None) if input_ori_shapes else None
        x2 = _nz_to_nd(x2, x2_dtype, x2_ori)

    if is_hf32:
        x1 = _hf_32_input_generate(x1)
        x2 = _hf_32_input_generate(x2)

    if x1_dtype == 'float32':
        x1 = torch.from_numpy(x1.astype(np.float64))
        x2 = torch.from_numpy(x2.astype(np.float64))
    else:
        x1 = _to_float_tensor(x1, x1_dtype)
        x2 = _to_float_tensor(x2, x2_dtype)

    if transpose_x1:
        array_trans = _gen_axes_for_transpose(len(x1.shape) - 2, [1, 0])
        x1 = x1.permute(*array_trans)
    if transpose_x2:
        array_trans = _gen_axes_for_transpose(len(x2.shape) - 2, [1, 0])
        x2 = x2.permute(*array_trans)

    out = torch.matmul(x1, x2)

    if bias is not None:
        if x1_dtype == 'float32':
            bias_tensor = torch.from_numpy(np.asarray(bias).astype(np.float64))
        else:
            bias_tensor = torch.from_numpy(np.asarray(bias).astype(np.float32))

        out = out + bias_tensor

    out_np = out.numpy() if isinstance(out, torch.Tensor) else np.asarray(out)
    if format_out == 'FRACTAL_NZ':
        out_np = _nd_to_fractal_nz(out_np)

    out_np = out_np.astype(out_dtype)
    return out_np