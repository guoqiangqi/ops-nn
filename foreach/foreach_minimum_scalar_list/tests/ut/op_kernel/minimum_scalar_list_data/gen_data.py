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
import numpy as np
import re
import tensorflow as tf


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
    generated_file_pattern = re.compile(
        r"(?:float32|float16|int32|bfloat16_t)_(?:input|golden|output)_t_foreach_minimum\d+\.bin"
    )
    for file_name in os.listdir("."):
        if generated_file_pattern.fullmatch(file_name) and os.path.isfile(file_name):
            os.remove(file_name)


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    if not shape_list:
        raise ValueError("No valid shapes were provided")
    cleanup_generated_files()
    for index, shape in enumerate(shape_list):
        tmp_input = np.random.rand(*shape) * 2 - 1
        tmp_golden = np.minimum(tmp_input, index)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_minimum{index}.bin")
        tmp_golden.astype(np_type).tofile(
            f"{d_type}_golden_t_foreach_minimum{index}.bin"
        )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[3])
