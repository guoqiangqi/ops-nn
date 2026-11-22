#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Torch TTK reference adapter; it does not register or implement a Torch op."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import rotate_dual_level_quant_kernel_golden as _kernel

_DST_TO_MX = {
    296: "float4_e2m1",
    23: "float8_e5m2",
    24: "float8_e4m3fn",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
}


def _mx_dtype(dst_dtype):
    if dst_dtype is None:
        return "float4_e2m1"
    name = str(dst_dtype).split(".")[-1]
    name = {"float4_e2m1fn": "float4_e2m1"}.get(name, name)
    if name in _kernel._MX_DTYPE_MAP:
        return name
    if dst_dtype in _DST_TO_MX:
        return _DST_TO_MX[dst_dtype]
    raise ValueError("Explicit FP4/FP8 dst_dtype required")


def _logical_output(value, golden):
    array = _kernel._as_numpy(value)
    # Only unpack when the byte count matches the logical FP4 shape; otherwise
    # let the shared compare report a clear shape/dtype mismatch.
    if (
        golden.dtype == np.dtype(_kernel.np_fp4_e2m1)
        and array.dtype == np.dtype(np.uint8)
        and array.shape[:-1] == golden.shape[:-1]
        and array.shape[-1] * 2 == golden.shape[-1]
    ):
        codes = np.empty(array.shape[:-1] + (array.shape[-1] * 2,), dtype=np.uint8)
        codes[..., 0::2], codes[..., 1::2] = array & 15, array >> 4
        return codes.view(_kernel.np_fp4_e2m1)
    if (
        array.dtype == golden.dtype
        and array.shape != golden.shape
        and array.size == golden.size
    ):
        return array.reshape(golden.shape)
    return array


class CannOpsNnRotateDualLevelQuantTestSpec:
    @staticmethod
    def golden(
        x,
        rotation,
        *,
        alpha=None,
        dst_dtype=None,
        axis=-1,
        round_mode="rint",
        scale_alg=0,
        dst_type_max=0.0,
        transpose_y=False,
        group_list=None,
        group_list_type=0,
        level0_block_size=512,
        level1_block_size=32,
        **kwargs,
    ):
        return _kernel.compute_rotate_dual_level_quant(
            x,
            rotation,
            alpha,
            group_list,
            group_list_type,
            _mx_dtype(dst_dtype),
            -1 if axis is None else axis,
            "rint" if round_mode is None else round_mode,
            0 if scale_alg is None else scale_alg,
            0.0 if dst_type_max is None else dst_type_max,
            False if transpose_y is None else transpose_y,
            level0_block_size,
            level1_block_size,
        )

    @staticmethod
    def compare(
        y,
        level0_scale,
        level1_scale,
        golden_y,
        golden_level0_scale,
        golden_level1_scale,
        *,
        compare_context=None,
        **kwargs,
    ):
        goldens = list(
            map(_kernel._as_numpy, (golden_y, golden_level0_scale, golden_level1_scale))
        )
        actual = [
            _logical_output(v, g)
            for v, g in zip((y, level0_scale, level1_scale), goldens)
        ]
        # Torch creates empty outputs; uncovered rows have no specified initial values.
        return _kernel.compare_outputs(
            *actual, *goldens, compare_context=compare_context, preserve_tail=False
        )


__spec__ = {
    "torch.ops.cann_ops_nn.rotate_dual_level_quant": "CannOpsNnRotateDualLevelQuantTestSpec"
}
