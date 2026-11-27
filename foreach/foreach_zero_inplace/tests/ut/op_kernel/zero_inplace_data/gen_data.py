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

import sys
import os
import random
import re
import struct


GENERATED_FILE_PATTERN = re.compile(
    r"(?:float32|float16|int16|int32|bfloat16_t)_"
    r"(?:input|golden|output)_t_foreach_zero_inplace_\d+\.bin"
)


def parse_str_to_shape_list(shape_str):
    shape_matches = list(re.finditer(r"\{([^{}]*)\}", shape_str))
    if not shape_matches or shape_str.count("{") != shape_str.count("}"):
        raise ValueError(f"Invalid shape string: {shape_str}")

    shape_list = []
    for match in shape_matches:
        dimensions = [value.strip() for value in match.group(1).split(",")]
        if any(not re.fullmatch(r"[0-9]+", value) for value in dimensions):
            raise ValueError(f"Invalid shape string: {shape_str}")
        single_shape = [int(value) for value in dimensions]
        if any(dimension <= 0 for dimension in single_shape):
            raise ValueError(f"Invalid shape string: {shape_str}")
        shape_list.append(single_shape)

    remainder = re.sub(r"\{[^{}]*\}", "", shape_str)
    if remainder.strip(" \t\r\n,{}"):
        raise ValueError(f"Invalid shape string: {shape_str}")
    return shape_list


def cleanup_generated_files():
    for file_name in os.listdir("."):
        if GENERATED_FILE_PATTERN.fullmatch(file_name) and os.path.isfile(file_name):
            os.remove(file_name)


def gen_data_and_golden(shape_str, d_type="float32"):
    type_info = {
        "float32": ("float32", 4),
        "float16": ("float16", 2),
        "int16": ("int16", 2),
        "int32": ("int32", 4),
        "bfloat16_t": ("bfloat16", 2),
    }
    if d_type not in type_info:
        raise ValueError(f"Unsupported dtype: {d_type}")

    shape_list = parse_str_to_shape_list(shape_str)
    if not shape_list:
        raise ValueError("No valid shapes were provided")
    cleanup_generated_files()
    rng = random.Random(0)
    for index, shape in enumerate(shape_list):
        element_count = 1
        for dimension in shape:
            element_count *= dimension

        values = [rng.uniform(-1.0, 1.0) for _ in range(element_count)]
        input_data = b"".join(pack_value(d_type, value) for value in values)
        golden_data = b"".join(pack_value(d_type, 0) for _ in values)

        with open(
            f"{d_type}_input_t_foreach_zero_inplace_{index}.bin", "wb"
        ) as input_file:
            input_file.write(input_data)
        with open(
            f"{d_type}_golden_t_foreach_zero_inplace_{index}.bin", "wb"
        ) as golden_file:
            golden_file.write(golden_data)


def pack_value(d_type, value):
    if d_type == "float32":
        return struct.pack("<f", value)
    if d_type == "float16":
        return struct.pack("<e", value)
    if d_type == "int32":
        return struct.pack("<i", int(value * 1000))
    if d_type == "int16":
        return struct.pack("<h", int(value * 100))
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", bits >> 16)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2])
