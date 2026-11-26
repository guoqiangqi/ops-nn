#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import re
from math import isfinite
from pathlib import Path

import numpy as np


SHAPE_LIST_PATTERN = re.compile(
    r"\{\s*\{\s*\d+(?:\s*,\s*\d+)*\s*\}"
    r"(?:\s*,\s*\{\s*\d+(?:\s*,\s*\d+)*\s*\})*\s*\}"
)
SHAPE_PATTERN = re.compile(r"\{\s*([\d\s,]+)\s*\}")
GENERATED_FILE_PATTERN = re.compile(r"(?:input|golden)_t\d+\.bin")


def parse_str_to_shape_list(shape_str):
    if not isinstance(shape_str, str) or not shape_str.strip():
        raise ValueError("shape list must be a non-empty string")
    shape_str = shape_str.strip()
    if SHAPE_LIST_PATTERN.fullmatch(shape_str) is None:
        raise ValueError("shape list must use the form '{{2, 3}, {4}}'")

    shape_list = []
    for match in SHAPE_PATTERN.finditer(shape_str[1:-1]):
        shape = [int(value.strip()) for value in match.group(1).split(",")]
        if any(dimension <= 0 for dimension in shape):
            raise ValueError("shape dimensions must be positive integers")
        shape_list.append(shape)
    if not shape_list:
        raise ValueError("shape list must contain at least one shape")
    return shape_list


def validate_inputs(shape_str, scale_value, tiling_key):
    if tiling_key not in {"1", "2", "3"}:
        raise ValueError("tiling_key must be 1 (float32), 2 (float16), or 3 (bfloat16)")
    try:
        scale = float(scale_value)
    except ValueError as error:
        raise ValueError("scale_value must be a finite number") from error
    if not isfinite(scale):
        raise ValueError("scale_value must be a finite number")
    return parse_str_to_shape_list(shape_str), scale


def clean_generated_data_files(directory=Path(".")):
    for path in directory.iterdir():
        if path.is_file() and GENERATED_FILE_PATTERN.fullmatch(path.name):
            path.unlink()


def gen_data_and_golden(shape_str, scale_value="2", tiling_key="1"):
    shape_list, scale = validate_inputs(shape_str, scale_value, tiling_key)
    if tiling_key == "2":
        d_type = np.float16
    elif tiling_key == "3":
        from ml_dtypes import bfloat16

        d_type = bfloat16
    else:
        d_type = np.float32

    generated_data = {}
    for index, shape in enumerate(shape_list):
        tmp_input = np.random.rand(*shape) * 100
        tmp_input = tmp_input.astype(d_type)
        tmp_golden = tmp_input.astype(np.float32) * scale
        generated_data[f"input_t{index}.bin"] = tmp_input
        generated_data[f"golden_t{index}.bin"] = tmp_golden.astype(d_type)
    return generated_data


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage: gen_data.py '<shape list>' <scale_value> <tiling_key>",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        generated_data = gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
        clean_generated_data_files()
        for name, values in generated_data.items():
            values.tofile(name)
    except (OSError, ValueError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(1) from error
