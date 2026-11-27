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


def parse_str_to_shape_list(shape_str):
    shape_pattern = re.compile(r"\{\s*(\d+(?:\s*,\s*\d+)*)\s*\}")
    matches = list(shape_pattern.finditer(shape_str))
    if not matches:
        raise ValueError("shape_str must contain at least one shape")

    remainder = shape_pattern.sub("", shape_str)
    if remainder.strip(" \t\r\n,{}"):
        raise ValueError("shape_str contains invalid text")

    brace_depth = 0
    for character in remainder:
        if character == "{":
            brace_depth += 1
        elif character == "}":
            brace_depth -= 1
            if brace_depth < 0:
                raise ValueError("shape_str contains unmatched braces")
    if brace_depth != 0:
        raise ValueError("shape_str contains unmatched braces")

    return [
        [int(value.strip()) for value in match.group(1).split(",")] for match in matches
    ]


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    shape_list = parse_str_to_shape_list(shape_str)
    if d_type == "bfloat16_t":
        import tensorflow as tf

        np_type = tf.bfloat16.as_numpy_dtype
    elif d_type in d_type_dict:
        np_type = d_type_dict[d_type]
    else:
        raise ValueError(f"unsupported data type: {d_type}")

    generated_file_pattern = re.compile(
        r"(?:float32|float16|bfloat16_t)_(?:input|golden)_t_foreach_atan_\d+\.bin"
    )
    for generated_file in Path.cwd().iterdir():
        if generated_file.is_file() and generated_file_pattern.fullmatch(
            generated_file.name
        ):
            generated_file.unlink()

    for index, shape in enumerate(shape_list):
        tmp_input = (np.random.rand(*shape) * 2 - 1).astype(np_type)
        tmp_golden = np.arctan(tmp_input.astype(np_type))

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_atan_{index}.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_atan_{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        sys.exit(1)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[2])
    except (ImportError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
