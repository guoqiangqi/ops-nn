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
import re
from pathlib import Path

import numpy as np
import tensorflow as tf
import torch


SHAPE_LIST_PATTERN = re.compile(
    r"\{\s*\{\s*\d+(?:\s*,\s*\d+)*\s*\}"
    r"(?:\s*,\s*\{\s*\d+(?:\s*,\s*\d+)*\s*\})*\s*\}"
)
SHAPE_PATTERN = re.compile(r"\{\s*([\d\s,]+)\s*\}")
GENERATED_FILE_PATTERN = re.compile(
    r"(?:float32|float16|bfloat16_t)_"
    r"(?:input|golden)_t_foreach_acos_\d+\.bin"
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
    supported_types = {"float32", "float16", "bfloat16_t"}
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
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    for index, shape in enumerate(shape_list):
        tmp_input = np.random.uniform(-0.5, 0.5, size=shape).astype(np_type)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_acos_{index}.bin")

        # 参考数学由直接竞品 torch._foreach_acos 承担（GOLDEN.05 直接竞品优先、禁 NumPy 计算）
        if d_type == "bfloat16_t":
            x_torch = torch.from_numpy(tmp_input.view(np.uint16)).view(torch.bfloat16)
            golden_torch = torch._foreach_acos([x_torch])[0]
            tmp_golden = golden_torch.view(torch.uint16).numpy().view(np_type)
        else:
            x_torch = torch.from_numpy(tmp_input)
            tmp_golden = torch._foreach_acos([x_torch])[0].numpy().astype(np_type)

        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_acos_{index}.bin")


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
