#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""
TTK custom golden for situ_glu (SiTU gated linear unit).

Inputs (positional, in op-def order):
    x : numpy array (fp32), last dimension (or `dim`) must be even.
Attributes (via **kwargs):
    dim          : int   (default -1)  axis used to merge then split into gate/up
    beta         : float (default 1.0)
    linear_beta  : float (default 0.0)  when <= 0 the up path is used as-is
    activate_left: bool  (default True) True -> front half is the gate
Output:
    y : same dtype as x, shape = x with the cut axis halved. NON-inplace.

Reference (mirrors /opt/gjw/situ/situ.py::_situ):
    1. merge dims along `dim` -> [pre, cut]; cut must be even, h = cut // 2
    2. activate_left: gate = x[:, :h], up = x[:, h:]  else gate = x[:, h:], up = x[:, :h]
    3. situ_a = beta * tanh(gate / beta) * sigmoid(gate)
    4. if linear_beta > 0: up = linear_beta * tanh(up / linear_beta)
    5. y = situ_a * up
"""

import numpy as np


def _prod(seq):
    p = 1
    for v in seq:
        p *= int(v)
    return p


def __golden_situ_glu(*input_arrays, **kwargs):
    x = np.asarray(input_arrays[0])

    dim = int(kwargs.get("dim", -1))
    beta = float(kwargs.get("beta", 1.0))
    linear_beta = float(kwargs.get("linear_beta", 0.0))
    activate_left = bool(kwargs.get("activate_left", True))

    output_dtypes = kwargs.get("output_dtypes")
    if output_dtypes is not None and len(output_dtypes) > 0:
        target = str(output_dtypes[0])
    else:
        target = str(x.dtype)

    orig_shape = list(x.shape)
    ndim = len(orig_shape)
    dim_pos = dim % ndim

    pre = _prod(orig_shape[:dim_pos]) if dim_pos > 0 else 1
    cut = _prod(orig_shape[dim_pos:])

    xf = x.astype(np.float32).reshape(pre, cut)
    h = cut // 2

    if activate_left:
        gate = xf[:, :h]
        up = xf[:, h:]
    else:
        gate = xf[:, h:]
        up = xf[:, :h]

    with np.errstate(over="ignore", invalid="ignore"):
        situ_a = beta * np.tanh(gate / beta) * (1.0 / (1.0 + np.exp(-gate)))
        if linear_beta > 0.0:
            up = linear_beta * np.tanh(up / linear_beta)
        y = situ_a * up

    out_shape = list(orig_shape)
    out_shape[dim_pos] = out_shape[dim_pos] // 2
    y = y.astype(np.float32).reshape(out_shape)

    if target != "float32":
        y = y.astype(target)
    return [y]


__golden__ = {"kernel": {"situ_glu": "__golden_situ_glu"}}
