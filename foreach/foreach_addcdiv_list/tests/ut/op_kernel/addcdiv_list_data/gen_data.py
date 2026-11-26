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

import sys
import numpy as np
import re
from pathlib import Path


SHAPE_ENTRY_PATTERN = r"\{\s*\d+(?:\s*,\s*\d+)*\s*\}"
SHAPE_LIST_PATTERN = (
    r"\{\s*" + SHAPE_ENTRY_PATTERN + r"(?:\s*,\s*" + SHAPE_ENTRY_PATTERN + r")*\s*\}"
)
DTYPE_MAP = {
    "float32": np.float32,
    "float16": np.float16,
    "int32": np.int32,
}


def parse_str_to_shape_list(shape_str):
    if not isinstance(shape_str, str) or not (
        re.fullmatch(SHAPE_LIST_PATTERN, shape_str.strip())
        or re.fullmatch(SHAPE_ENTRY_PATTERN, shape_str.strip())
    ):
        raise ValueError(
            "shape must contain one or more brace-delimited positive dimensions"
        )

    shape_list = []
    for shape_text in re.findall(r"\{([^{}]+)\}", shape_str):
        shape = [int(value.strip()) for value in shape_text.split(",")]
        if any(dimension <= 0 for dimension in shape):
            raise ValueError("shape dimensions must be positive integers")
        shape_list.append(shape)
    return shape_list


def get_numpy_dtype(d_type):
    if d_type == "bfloat16_t":
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    try:
        return DTYPE_MAP[d_type]
    except KeyError as error:
        raise ValueError(f"Unsupported dtype: {d_type}") from error


def cleanup_generated_files():
    patterns = (
        "*_input_t_foreach_addcdiv[0-9]*.bin",
        "*_tensor1_t_foreach_addcdiv[0-9]*.bin",
        "*_tensor2_t_foreach_addcdiv[0-9]*.bin",
        "*_scalar_t_foreach_addcdiv[0-9]*.bin",
        "*_output_t_foreach_addcdiv[0-9]*.bin",
        "*_golden_t_foreach_addcdiv[0-9]*.bin",
    )
    for pattern in patterns:
        for path in Path(".").glob(pattern):
            if path.is_file() or path.is_symlink():
                path.unlink()


def gen_data_and_golden(shape_str, scalar_value=2.0, d_type="float32"):
    shape_list = parse_str_to_shape_list(shape_str)
    np_type = get_numpy_dtype(d_type)
    cleanup_generated_files()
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
                tmp_input[i] + tmp_tensor1[i] / tmp_tensor2[i] * scalar[index]
            )
        tmp_golden = tmp_golden.astype(np_type)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_addcdiv{index}.bin")
        tmp_tensor1.astype(np_type).tofile(
            f"{d_type}_tensor1_t_foreach_addcdiv{index}.bin"
        )
        tmp_tensor2.astype(np_type).tofile(
            f"{d_type}_tensor2_t_foreach_addcdiv{index}.bin"
        )
        scalar.astype(np_type).tofile(f"{d_type}_scalar_t_foreach_addcdiv{index}.bin")
        tmp_golden.astype(np_type).tofile(
            f"{d_type}_golden_t_foreach_addcdiv{index}.bin"
        )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        sys.exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
