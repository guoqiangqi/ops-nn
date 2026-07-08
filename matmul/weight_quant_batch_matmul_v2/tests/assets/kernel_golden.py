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
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from golden_util import (
    core_golden,
    nz_to_nd,
    check_and_fix_unsigned_dtype_nan,
    get_input_range,
    change_antiquant_dtype,
    antiquant_scale_generate,
    quant_scale_generate,
)


class WeightQuantBatchMatmulV2TestSpec:
    def golden(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=None,
        quant_scale=None,
        quant_offset=None,
        bias=None,
        *,
        transpose_x: bool = False,
        transpose_weight: bool = False,
        antiquant_group_size: int = 0,
        dtype: int = -1,
        **kwargs,
    ):
        input_formats = kwargs.get("input_formats", ())
        input_ori_shapes = kwargs.get("input_ori_shapes", ())
        weight_format = input_formats[1] if len(input_formats) > 1 else "ND"
        if weight_format == "FRACTAL_NZ":
            ori_shape = input_ori_shapes[1] if len(input_ori_shapes) > 1 else None
            if ori_shape is not None and tuple(weight.shape) != tuple(ori_shape):
                weight = nz_to_nd(weight, ori_shape)

        return core_golden(
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            quant_scale,
            quant_offset,
            bias,
            transpose_x=transpose_x,
            transpose_weight=transpose_weight,
            antiquant_group_size=antiquant_group_size,
            dtype=dtype,
            **kwargs,
        )

    def customize_inputs(
        x,
        weight,
        antiquant_scale,
        antiquant_offset=None,
        quant_scale=None,
        quant_offset=None,
        bias=None,
        *,
        transpose_x: bool = False,
        transpose_weight: bool = False,
        antiquant_group_size: int = 0,
        dtype: int = -1,
        **kwargs,
    ):
        output_dtypes = kwargs.get("output_dtypes", ["float16"])
        input_ranges = kwargs.get("input_ranges", None)
        testcase_name = kwargs.get("testcase_name", "unknown")

        antiquant_scale = check_and_fix_unsigned_dtype_nan(
            antiquant_scale, 2, input_ranges, testcase_name
        )

        if antiquant_offset is not None:
            offset_range = get_input_range(input_ranges, 3)
            antiquant_offset = change_antiquant_dtype(
                antiquant_offset, x.dtype, offset_range
            )

        if antiquant_scale.dtype.name in ("uint64", "int64"):
            target_dtype = antiquant_scale.dtype
            antiquant_scale = antiquant_scale_generate(
                antiquant_scale, input_ranges, testcase_name
            )
            if target_dtype.name == "int64":
                antiquant_scale = antiquant_scale.astype(target_dtype)

        if output_dtypes[0] == "int8":
            quant_scale = quant_scale_generate(quant_scale.shape)

        return (
            x,
            weight,
            antiquant_scale,
            antiquant_offset,
            quant_scale,
            quant_offset,
            bias,
        )

    def pre_compare(*outputs, **kwargs):
        return list(outputs)

    tolerance = {
        "float32": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 5.0,
            "rmse_rtol": 2.0,
            "small_value": 1e-6,
            "small_value_atol": 1e-9,
        },
        "float16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
        "bfloat16": {
            "standard": "BenchmarkCompareStandard",
            "avg_re_rtol": 2.0,
            "max_re_rtol": 10.0,
            "rmse_rtol": 2.0,
            "small_value": 0.001,
            "small_value_atol": 1e-5,
        },
        "int32": {"standard": "BinaryMatch"},
        "int8": {"standard": "IsClose", "rtol": 0, "atol": 1},
    }


__spec__ = {
    "weight_quant_batch_matmul_v2": WeightQuantBatchMatmulV2TestSpec,
}
