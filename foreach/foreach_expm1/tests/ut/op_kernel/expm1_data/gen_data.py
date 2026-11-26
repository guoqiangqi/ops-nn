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


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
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

    for generated_file in Path(".").glob("*_t_foreach_expm1_*.bin"):
        if generated_file.is_file():
            generated_file.unlink()

    for index, shape in enumerate(shape_list):
        if d_type == "uint8":
            tmp_input = np.random.randint(0, 5, size=shape).astype(np.float32)
        elif d_type in ["int16", "int8"]:
            tmp_input = np.random.randint(-5, 5, size=shape).astype(np.float32)
        else:
            tmp_input = np.random.rand(*shape) * 2 - 1

        if d_type in ["int16", "int8", "uint8"]:
            # 整进浮出: 整数输入提升float32计算, 输出与golden均为float32
            np.expm1(tmp_input).astype(np.float32).tofile(
                f"float32_golden_t_foreach_expm1_{index}.bin"
            )
            # 输出buffer复用float32输入模板分配, 占位输入文件内容无关(kernel全量覆写)
            np.zeros(shape, np.float32).tofile(
                f"float32_input_t_foreach_expm1_{index}.bin"
            )
        else:
            tmp_golden = np.exp(tmp_input.astype(np_type)) - 1
            tmp_golden = tmp_golden.astype(np_type)
            tmp_golden.tofile(f"{d_type}_golden_t_foreach_expm1_{index}.bin")

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_expm1_{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        sys.exit(1)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[2])
    except (ImportError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
