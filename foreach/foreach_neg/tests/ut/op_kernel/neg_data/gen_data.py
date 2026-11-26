#!/usr/bin/env python3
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

import numpy as np


SHAPE_LIST_PATTERN = re.compile(
    r"\{\s*\{\s*\d+(?:\s*,\s*\d+)*\s*\}"
    r"(?:\s*,\s*\{\s*\d+(?:\s*,\s*\d+)*\s*\})*\s*\}"
)
SHAPE_PATTERN = re.compile(r"\{\s*([\d\s,]+)\s*\}")
GENERATED_FILE_PATTERN = re.compile(
    r"(?:float32|float16|int32|int16|int8|uint8|bfloat16_t)_"
    r"(?:input|golden)_t_foreach_neg_\d+\.bin"
)


def parse_str_to_shape_list(shape_str):
    if not isinstance(shape_str, str) or not shape_str.strip():
        raise ValueError("shape list must be a non-empty string")

    shape_str = shape_str.strip()
    if SHAPE_LIST_PATTERN.fullmatch(shape_str) is None:
        raise ValueError("shape list must use the form '{{2, 3}, {4}}'")

    shape_list = []
    for match in SHAPE_PATTERN.finditer(shape_str[1:-1]):
        shape = [int(value.strip()) for value in match.group(1).split(",")]
        if any(dim <= 0 for dim in shape):
            raise ValueError("shape dimensions must be positive integers")
        shape_list.append(shape)

    if not shape_list:
        raise ValueError("shape list must contain at least one shape")
    return shape_list


def validate_inputs(shape_str, d_type):
    supported_types = {
        "float32",
        "float16",
        "int32",
        "int16",
        "int8",
        "uint8",
        "bfloat16_t",
    }
    if d_type not in supported_types:
        raise ValueError(f"unsupported dtype: {d_type}")
    return parse_str_to_shape_list(shape_str)


def clean_generated_data_files(directory=Path(".")):
    for path in directory.iterdir():
        if path.is_file() and GENERATED_FILE_PATTERN.fullmatch(path.name):
            path.unlink()


def gen_data_and_golden(shape_str, d_type="float32"):
    shape_list = validate_inputs(shape_str, d_type)
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "int16": np.int16,
        "int8": np.int8,
        "uint8": np.uint8,
    }
    np_type = d_type_dict.get(d_type)
    edge_value_dict = {
        "int16": [-32768, -32767, -1, 0, 1, 32767],
        "int8": [-128, -127, -1, 0, 1, 127],
        "uint8": [0, 1, 2, 127, 128, 255],
    }

    for index, shape in enumerate(shape_list):
        if d_type == "bfloat16_t":
            tmp_input = (np.random.rand(*shape) * 2 - 1).astype(np.float32)
            input_bits = tmp_input.view(np.uint32)
            rounding_bias = np.uint32(0x7FFF) + ((input_bits >> 16) & 1)
            input_data = ((input_bits + rounding_bias) >> 16).astype(np.uint16)
            golden_data = input_data ^ np.uint16(0x8000)
        elif d_type in ("int32", "int16", "int8"):
            tmp_input = np.random.randint(-100, 100, size=shape).astype(np_type)
        elif d_type == "uint8":
            tmp_input = np.random.randint(0, 100, size=shape).astype(np_type)
        else:
            tmp_input = np.random.rand(*shape) * 2 - 1

        if d_type != "bfloat16_t":
            if d_type in edge_value_dict:
                flat_input = tmp_input.reshape(-1)
                edge_values = np.array(edge_value_dict[d_type], dtype=np_type)
                edge_count = min(flat_input.size, edge_values.size)
                flat_input[:edge_count] = edge_values[:edge_count]

            input_data = tmp_input.astype(np_type)
            golden_data = (-tmp_input).astype(np_type)

        input_data.tofile(f"{d_type}_input_t_foreach_neg_{index}.bin")
        golden_data.tofile(f"{d_type}_golden_t_foreach_neg_{index}.bin")


def main():
    if len(sys.argv) != 3:
        print("Usage: gen_data.py '<shape list>' <dtype>", file=sys.stderr)
        return 2

    shape_str, d_type = sys.argv[1:]
    try:
        validate_inputs(shape_str, d_type)
        clean_generated_data_files()
        gen_data_and_golden(shape_str, d_type)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
