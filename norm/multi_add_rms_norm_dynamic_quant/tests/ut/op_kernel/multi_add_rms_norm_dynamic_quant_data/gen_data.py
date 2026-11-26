#!/usr/bin/python
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import re
import sys
from pathlib import Path

import ml_dtypes
import numpy as np


DTYPE_MAP = {
    "float16": np.float16,
    "int32": np.int32,
    "bfloat16_t": ml_dtypes.bfloat16,
}
SHAPE_GROUP_PATTERN = r"\{\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\}"
SHAPE_LIST_PATTERNS = (
    re.compile(rf"\s*{SHAPE_GROUP_PATTERN}(?:\s*,\s*{SHAPE_GROUP_PATTERN})*\s*"),
    re.compile(
        rf"\s*\{{\s*{SHAPE_GROUP_PATTERN}(?:\s*,\s*{SHAPE_GROUP_PATTERN})*\s*\}}\s*"
    ),
)
GENERATED_X1_FILE_PATTERN = re.compile(r"(?:float16|int32|bfloat16_t)_x1_\d+\.bin")


def parse_str_to_shape_list(shape_str):
    if not any(pattern.fullmatch(shape_str) for pattern in SHAPE_LIST_PATTERNS):
        raise ValueError(f"Invalid shape: {shape_str}")

    shape_str_arr = re.findall(r"\{([^{}]+)\}", shape_str)
    return [[int(dim.strip()) for dim in shape.split(",")] for shape in shape_str_arr]


def gen_data_and_golden(nd_shape_str, length, d_type="float16"):
    np_type = DTYPE_MAP[d_type]
    nd_shape_list = parse_str_to_shape_list(nd_shape_str)

    for i in range(0, int(length)):
        x1 = np.array(nd_shape_list).astype(np_type)
        x1.tofile(f"{d_type}_x1_{i}.bin")
    x2 = np.array(nd_shape_list).astype(np_type)
    x2.tofile("x2.bin")
    gamma = np.array(nd_shape_list[-1:]).astype(np_type)
    gamma.tofile("gamma.bin")
    smooth1 = np.array(nd_shape_list[-1:]).astype(np_type)
    smooth1.tofile("smooth1.bin")
    smooth2 = np.array(nd_shape_list[-1:]).astype(np_type)
    smooth2.tofile("smooth2.bin")

    # todogen golden


def validate_args(args):
    if len(args) != 4:
        raise ValueError("Usage: gen_data.py <shape> <length> <dtype>")

    nd_shape_str, length_str, d_type = args[1:]
    if d_type not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype: {d_type}")

    length = int(length_str)
    if length <= 0:
        raise ValueError("length must be greater than zero")

    shape_list = parse_str_to_shape_list(nd_shape_str)
    if not shape_list:
        raise ValueError("shape must contain at least one dimension")

    return nd_shape_str, length, d_type


def cleanup_generated_files():
    for path in Path.cwd().glob("*_x1_*.bin"):
        if path.is_file() and GENERATED_X1_FILE_PATTERN.fullmatch(path.name):
            path.unlink()


if __name__ == "__main__":
    try:
        shape, length, d_type = validate_args(sys.argv)
    except ValueError as err:
        print(err, file=sys.stderr)
        sys.exit(1)

    cleanup_generated_files()
    gen_data_and_golden(shape, length, d_type)
