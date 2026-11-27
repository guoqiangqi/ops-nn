#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
from pathlib import Path
import numpy as np
import re
import tensorflow as tf


GENERATED_BIN_PATTERN = re.compile(
    r"(?:float32|float16|int32|bfloat16_t)_"
    r"(?:input_t_foreach_lerp_scalar\d+_[12]|(?:golden|output)_t_foreach_lerp_scalar\d+)\.bin"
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


def cleanup_generated_bin_files():
    for file_path in Path.cwd().glob("*.bin"):
        if GENERATED_BIN_PATTERN.fullmatch(file_path.name):
            file_path.unlink()


def gen_data_and_golden(shape_str, scale_value=2.0, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    if d_type not in d_type_dict:
        raise ValueError(f"Unsupported dtype: {d_type}")
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    if not shape_list:
        raise ValueError("No valid shapes were provided")
    if d_type == "bfloat16_t":
        scalar = np.array([scale_value for i in range(len(shape_list))]).astype(
            np.float32
        )
    else:
        scalar = np.array([scale_value for i in range(len(shape_list))]).astype(np_type)
    cleanup_generated_bin_files()
    for index, shape in enumerate(shape_list):
        tmp_tensor1 = np.ones(shape) * 10
        tmp_tensor1 = tmp_tensor1.astype(np_type)
        tmp_tensor2 = np.ones(shape) * 10
        tmp_tensor2 = tmp_tensor2.astype(np_type)
        tmp_golden = np.ones(shape) * 10
        tmp_golden = tmp_golden.astype(np_type)

        if -0.5 < scalar[index] < 0.5:
            for i in range(len(tmp_golden)):
                tmp_golden[i] = tmp_tensor1[i] + scalar[index] * (
                    tmp_tensor2[i] - tmp_tensor1[i]
                )
        else:
            for i in range(len(tmp_golden)):
                tmp_golden[i] = tmp_tensor2[i] - (tmp_tensor2[i] - tmp_tensor1[i]) * (
                    1 - scalar[index]
                )

        tmp_golden = tmp_golden.astype(np_type)

        tmp_tensor1.astype(np_type).tofile(
            f"{d_type}_input_t_foreach_lerp_scalar{index}_1.bin"
        )
        tmp_tensor2.astype(np_type).tofile(
            f"{d_type}_input_t_foreach_lerp_scalar{index}_2.bin"
        )
        tmp_golden.astype(np_type).tofile(
            f"{d_type}_golden_t_foreach_lerp_scalar{index}.bin"
        )


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
