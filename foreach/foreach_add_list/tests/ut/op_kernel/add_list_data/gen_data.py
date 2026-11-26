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
import re
import sys
from pathlib import Path

import numpy as np


def parse_str_to_shape_list(shape_str):
    normalized = shape_str.strip()
    if normalized.startswith("{{") and normalized.endswith("}}"):
        normalized = normalized[1:-1]

    matches = list(re.finditer(r"\{([^{}]*)\}", normalized))
    if not matches:
        raise ValueError("shape_str must contain at least one shape")

    shape_list = []
    previous_end = 0
    for match in matches:
        separator = normalized[previous_end : match.start()]
        if shape_list and not re.fullmatch(r"\s*,\s*", separator):
            raise ValueError("shapes must be separated by commas")
        if not shape_list and separator and not separator.isspace():
            raise ValueError("shape_str contains invalid text before the first shape")

        dimensions = match.group(1)
        if not re.fullmatch(r"\s*\d+\s*(?:,\s*\d+\s*)*", dimensions):
            raise ValueError(
                "each shape must contain comma-separated positive dimensions"
            )
        shape = [int(value.strip()) for value in dimensions.split(",")]
        if any(dimension <= 0 for dimension in shape):
            raise ValueError("shape dimensions must be positive")
        shape_list.append(shape)
        previous_end = match.end()

    if normalized[previous_end:].strip():
        raise ValueError("shape_str contains invalid text after the last shape")
    return shape_list


def gen_data_and_golden(shape_str, scale_value=2.0, d_type="float32"):
    scale_value = float(scale_value)
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "int16": np.int16,
        "int8": np.int8,
        "uint8": np.uint8,
    }
    shape_list = parse_str_to_shape_list(shape_str)
    if d_type == "bfloat16_t":
        from ml_dtypes import bfloat16

        np_type = bfloat16
    elif d_type in d_type_dict:
        np_type = d_type_dict[d_type]
    else:
        raise ValueError(f"unsupported data type: {d_type}")

    for generated_file in Path(".").glob("*_t_foreach_add*.bin"):
        if generated_file.is_file():
            generated_file.unlink()

    if d_type == "bfloat16_t":
        scalar = np.array(scale_value).astype(np.float32)
    else:
        scalar = np.array(scale_value).astype(np_type)
    for index, shape in enumerate(shape_list):
        if d_type in ["int32", "int16", "int8", "uint8"]:
            max_val = 10 if d_type != "uint8" else 5
            min_val = -10 if d_type != "uint8" else 0
            tmp_input_1 = np.random.randint(min_val, max_val, size=shape).astype(
                np.float32
            )
            tmp_input_2 = np.random.randint(min_val, max_val, size=shape).astype(
                np.float32
            )
            tmp_golden = (tmp_input_1 + tmp_input_2 * scale_value).astype(np_type)
        else:
            tmp_input_1 = np.random.rand(*shape) * 100
            tmp_input_2 = np.random.rand(*shape) * 100
            tmp_golden = (
                tmp_input_1.astype(np_type) + tmp_input_2.astype(np_type) * scalar
            )
        tmp_input_1.astype(np_type).tofile(f"{d_type}_input_t_foreach_add{index}_1.bin")
        tmp_input_2.astype(np_type).tofile(f"{d_type}_input_t_foreach_add{index}_2.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_add{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        sys.exit(1)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
    except (ImportError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
