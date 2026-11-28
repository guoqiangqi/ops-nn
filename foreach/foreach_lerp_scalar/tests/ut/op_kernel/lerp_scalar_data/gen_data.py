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
import os
import glob
import numpy as np
import re
import tensorflow as tf

SUPPORTED_DTYPES = ("float32", "float16", "int32", "bfloat16_t")


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def validate_inputs(shape_str, scale_value, d_type):
    if d_type not in SUPPORTED_DTYPES:
        raise ValueError(f"Unsupported dtype: {d_type}")
    try:
        scale_value = float(scale_value)
    except ValueError as error:
        raise ValueError(f"Invalid scale value: {scale_value}") from error
    if not parse_str_to_shape_list(shape_str):
        raise ValueError(f"Invalid shape string: {shape_str}")
    return scale_value


def clear_generated_files():
    patterns = []
    for d_type in SUPPORTED_DTYPES:
        patterns.extend(
            [
                f"{d_type}_input_t_foreach_lerp_scalar*_1.bin",
                f"{d_type}_input_t_foreach_lerp_scalar*_2.bin",
                f"{d_type}_golden_t_foreach_lerp_scalar*.bin",
                f"{d_type}_output_t_foreach_lerp_scalar*.bin",
            ]
        )
    for pattern in patterns:
        for file_path in glob.glob(pattern):
            os.remove(file_path)


def gen_data_and_golden(shape_str, scale_value=2.0, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    if d_type == "bfloat16_t":
        scalar = np.array([scale_value for i in range(len(shape_list))]).astype(
            np.float32
        )
    else:
        scalar = np.array([scale_value for i in range(len(shape_list))]).astype(np_type)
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
    shape_str, scale_value, d_type = sys.argv[1:]
    scale_value = validate_inputs(shape_str, scale_value, d_type)
    clear_generated_files()
    gen_data_and_golden(shape_str, scale_value, d_type)
