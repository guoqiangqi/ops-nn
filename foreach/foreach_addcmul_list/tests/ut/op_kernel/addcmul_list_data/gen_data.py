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
        if not shape_list and not separator.isspace() and separator:
            raise ValueError("shape_str contains invalid text between shapes")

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


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
    }
    shape_list = parse_str_to_shape_list(shape_str)

    if d_type == "bfloat16_t":
        import tensorflow as tf

        np_type = tf.bfloat16.as_numpy_dtype
    elif d_type in d_type_dict:
        np_type = d_type_dict[d_type]
    else:
        raise ValueError(f"unsupported data type: {d_type}")

    for generated_file in Path(".").glob("*_t_foreach_addcmul*.bin"):
        if generated_file.is_file():
            generated_file.unlink()

    for index, shape in enumerate(shape_list):
        tmp_input = np.ones(shape) * 10
        tmp_input = tmp_input.astype(np_type)
        tmp_tensor1 = np.ones(shape) * 10
        tmp_tensor1 = tmp_tensor1.astype(np_type)
        tmp_tensor2 = np.ones(shape) * 10
        tmp_tensor2 = tmp_tensor2.astype(np_type)
        tmp_golden = np.ones(shape) * 10
        tmp_golden = tmp_golden.astype(np_type)

        scalar = np.full(shape, 3, dtype=np_type)
        scalar = scalar.astype(np_type)

        for i in range(len(tmp_golden)):
            tmp_golden[i] = (
                tmp_input[i] + tmp_tensor1[i] * tmp_tensor2[i] * scalar[index]
            )

        tmp_golden = tmp_golden.astype(np_type)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_addcmul{index}.bin")
        tmp_tensor1.astype(np_type).tofile(
            f"{d_type}_tensor1_t_foreach_addcmul{index}.bin"
        )
        tmp_tensor2.astype(np_type).tofile(
            f"{d_type}_tensor2_t_foreach_addcmul{index}.bin"
        )
        scalar.astype(np_type).tofile(f"{d_type}_scalar_t_foreach_addcmul{index}.bin")
        tmp_golden.astype(np_type).tofile(
            f"{d_type}_golden_t_foreach_addcmul{index}.bin"
        )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        sys.exit(1)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[2])
    except (ImportError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
