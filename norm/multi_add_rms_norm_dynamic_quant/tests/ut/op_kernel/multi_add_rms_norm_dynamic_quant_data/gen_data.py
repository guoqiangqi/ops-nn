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

import sys
import os
import numpy as np
import re
import ml_dtypes

SHAPE_LIST_PATTERN = re.compile(r"\s*(?:\{\s*\d+(?:\s*,\s*\d+)*\}\s*)+\Z")
GENERATED_FILE_PATTERN = re.compile(
    r"^(?:(?:float16|int32|bfloat16_t)_x1_\d+\.bin|x2\.bin|gamma\.bin|smooth1\.bin|smooth2\.bin)$"
)


def parse_str_to_shape_list(shape_str):
    if not SHAPE_LIST_PATTERN.fullmatch(shape_str):
        raise ValueError(
            "shape must contain one or more brace-delimited integer dimensions"
        )

    shape_str_arr = re.findall(r"\{([^{}]+)\}", shape_str)
    shape_list = [
        [int(dim.strip()) for dim in shape.split(",")] for shape in shape_str_arr
    ]
    if any(dim <= 0 for shape in shape_list for dim in shape):
        raise ValueError("shape dimensions must be positive")
    return shape_list


def remove_generated_files():
    for filename in os.listdir("."):
        if GENERATED_FILE_PATTERN.fullmatch(filename) and os.path.isfile(filename):
            os.remove(filename)


def gen_data_and_golden(nd_shape_str, length, d_type="float16"):
    d_type_dict = {
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": ml_dtypes.bfloat16,
    }
    if d_type not in d_type_dict:
        supported_dtypes = ", ".join(sorted(d_type_dict))
        raise ValueError(
            f"unsupported dtype: {d_type}. Expected one of: {supported_dtypes}"
        )
    np_type = d_type_dict[d_type]
    nd_shape_list = parse_str_to_shape_list(nd_shape_str)
    try:
        length = int(length)
    except ValueError as error:
        raise ValueError("length must be a positive integer") from error
    if length <= 0:
        raise ValueError("length must be a positive integer")
    remove_generated_files()

    for i in range(length):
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


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Expected 3 arguments: shape, length, and dtype.", file=sys.stderr)
        sys.exit(2)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
    except ValueError as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        sys.exit(2)
