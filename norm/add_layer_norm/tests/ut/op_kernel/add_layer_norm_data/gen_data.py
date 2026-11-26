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


SHAPE_PATTERN = re.compile(r"\(\s*\d+(?:\s*,\s*\d+)*\s*,?\s*\)")
GENERATED_FILE_PATTERN = re.compile(
    r"(?:float32|float16|bfloat16_t)_"
    r"(?:input_(?:x1|x2|bias|gamma|beta)|golden_(?:y|mean|rstd|x))\.bin"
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
    return np.array(shape_list), shape_list


def validate_inputs(input_x_shape_str, input_gamma_shape_str, d_type):
    if d_type not in {"float32", "float16", "bfloat16_t"}:
        raise ValueError(f"unsupported dtype: {d_type}")
    input_x_shape, input_x_dims = parse_str_to_shape_list(input_x_shape_str)
    input_gamma_shape, input_gamma_dims = parse_str_to_shape_list(input_gamma_shape_str)
    if len(input_gamma_dims) > len(input_x_dims):
        raise ValueError("gamma shape cannot have more dimensions than input shape")
    for gamma_dim, input_dim in zip(reversed(input_gamma_dims), reversed(input_x_dims)):
        if gamma_dim not in (1, input_dim):
            raise ValueError(
                "gamma shape must be broadcast-compatible with input shape"
            )
    return input_x_shape, input_gamma_shape


def clean_generated_data_files(directory=Path(".")):
    for path in directory.iterdir():
        if path.is_file() and GENERATED_FILE_PATTERN.fullmatch(path.name):
            path.unlink()


def add_layer_norm(
    input_x1,
    input_x2,
    input_gamma,
    input_beta,
    input_bias,
    epsilon=1e-05,
    output_x=True,
):
    x1 = input_x1.astype(np.float32)
    x2 = input_x2.astype(np.float32)
    gamma = input_gamma.astype(np.float32)
    beta = input_beta.astype(np.float32)
    if input_bias is None:
        x = x1 + x2
    else:
        bias = input_bias.astype(np.float32)
        x = x1 + x2 + bias
        reduce_axis = -1
        input_mean = np.mean(x, reduce_axis, keepdims=True)
        input_var = np.mean(np.power((x - input_mean), 2), reduce_axis, keepdims=True)
        input_rstd = 1.0 / np.sqrt(input_var + epsilon)
        y = np.subtract(x, input_mean) * input_rstd
        y = y * gamma + beta
        if input_x1.dtype != input_x2.dtype:
            out_dtype = np.float32
        else:
            out_dtype = input_x1.dtype
        if output_x:
            return y.astype(out_dtype), input_mean, input_rstd, x.astype(out_dtype)
        else:
            return y.astype(out_dtype), input_mean, input_rstd


def gen_data_and_golden(input_x_shape_str, input_gamma_shape_str, d_type="float32"):
    input_x_shape, input_gamma_shape = validate_inputs(
        input_x_shape_str, input_gamma_shape_str, d_type
    )
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    input_x_size = np.prod(input_x_shape)
    input_gamma_size = np.prod(input_gamma_shape)
    tmp_input_x1 = np.random.random(input_x_size).reshape(input_x_shape).astype(np_type)
    tmp_input_x2 = np.random.random(input_x_size).reshape(input_x_shape).astype(np_type)
    tmp_input_bias = (
        np.random.random(input_x_size).reshape(input_x_shape).astype(np_type)
    )

    tmp_input_gamma = (
        np.random.random(input_gamma_size).reshape(input_gamma_shape).astype(np_type)
    )
    tmp_input_beta = (
        np.random.random(input_gamma_size).reshape(input_gamma_shape).astype(np_type)
    )

    y_golden, mean_golden, rstd_golden, x_golden = add_layer_norm(
        tmp_input_x1, tmp_input_x2, tmp_input_gamma, tmp_input_beta, tmp_input_bias
    )
    tmp_y_golden = np.array(y_golden).astype(np_type)
    tmp_mean_golden = np.array(mean_golden).astype(np.float32)
    tmp_rstd_golden = np.array(rstd_golden).astype(np.float32)
    tmp_x_golden = np.array(x_golden).astype(np_type)

    # input
    tmp_input_x1.astype(np_type).tofile(f"{d_type}_input_x1.bin")
    tmp_input_x2.astype(np_type).tofile(f"{d_type}_input_x2.bin")
    tmp_input_bias.astype(np_type).tofile(f"{d_type}_input_bias.bin")
    tmp_input_gamma.astype(np_type).tofile(f"{d_type}_input_gamma.bin")
    tmp_input_beta.astype(np_type).tofile(f"{d_type}_input_beta.bin")
    # golden out
    tmp_y_golden.astype(np_type).tofile(f"{d_type}_golden_y.bin")
    tmp_mean_golden.astype(np.float32).tofile(f"{d_type}_golden_mean.bin")
    tmp_rstd_golden.astype(np.float32).tofile(f"{d_type}_golden_rstd.bin")
    tmp_x_golden.astype(np_type).tofile(f"{d_type}_golden_x.bin")


def main():
    if len(sys.argv) != 4:
        print(
            "Usage: gen_data.py '<input shape>' '<gamma shape>' <dtype>",
            file=sys.stderr,
        )
        return 2

    input_x_shape_str, input_gamma_shape_str, d_type = sys.argv[1:]
    try:
        validate_inputs(input_x_shape_str, input_gamma_shape_str, d_type)
        clean_generated_data_files()
        gen_data_and_golden(input_x_shape_str, input_gamma_shape_str, d_type)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
