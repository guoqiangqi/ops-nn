#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE. See LICENSE in the root of
# the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import re
from pathlib import Path

import numpy as np
import tensorflow as tf


SHAPE_PATTERN = re.compile(r"\(\s*\d+(?:\s*,\s*\d+)*\s*,?\s*\)")
GENERATED_FILE_PATTERN = re.compile(
    r"(?:float32|float16|bfloat16)_(?:input|golden)_t_mish\.bin"
)


def parse_str_to_shape_list(shape_str):
    if (
        not isinstance(shape_str, str)
        or SHAPE_PATTERN.fullmatch(shape_str.strip()) is None
    ):
        raise ValueError("shape must be a parenthesized list of dimensions")
    shape_text = shape_str.strip()[1:-1].strip().rstrip(",")
    shape_list = [int(value.strip()) for value in shape_text.split(",")]
    if any(dim <= 0 for dim in shape_list):
        raise ValueError("shape dimensions must be positive integers")
    return np.array(shape_list)


def validate_inputs(shape_str, d_type):
    if d_type not in {"float32", "float16", "bfloat16"}:
        raise ValueError(f"unsupported dtype: {d_type}")
    return parse_str_to_shape_list(shape_str)


def clean_generated_data_files(directory=Path(".")):
    for path in directory.iterdir():
        if path.is_file() and GENERATED_FILE_PATTERN.fullmatch(path.name):
            path.unlink()


def mish(x):
    return x * tf.tanh(tf.math.softplus(x))


def gen_data_and_golden(shape_str, d_type="float32"):
    shape = validate_inputs(shape_str, d_type)
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    size = np.prod(shape)
    tmp_input = np.random.choice([0, 0.5, 1, 65504, np.nan, np.inf], size=size)
    tmp_input = tmp_input.reshape(shape).astype(np_type)
    tmp_golden = mish(tmp_input)

    tmp_input.astype(np_type).tofile(f"{d_type}_input_t_mish.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_mish.bin")


def main():
    if len(sys.argv) != 3:
        print("Usage: gen_data.py '<shape>' <dtype>", file=sys.stderr)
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
