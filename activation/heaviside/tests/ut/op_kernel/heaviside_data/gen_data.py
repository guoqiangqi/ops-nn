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
import numpy as np
from pathlib import Path
import tensorflow as tf
import torch


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip("(").strip(")")
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list


def clean_generated_bin_files():
    for d_type in ("float32", "float16", "bfloat16_t"):
        for suffix in ("input_heaviside", "values_heaviside", "golden_heaviside"):
            output_file = Path(f"{d_type}_{suffix}.bin")
            if output_file.is_file() or output_file.is_symlink():
                output_file.unlink()


def gen_data_and_golden(input_shape_str, output_size_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    input_shape, _ = parse_str_to_shape_list(input_shape_str)
    parse_str_to_shape_list(output_size_str)

    size = np.prod(input_shape)
    tmp_input = np.random.random(size).reshape(input_shape).astype(np_type)
    input_tensor = torch.tensor(tmp_input.astype(np.float32), dtype=torch.float32)
    tmp_values = np.random.random(size).reshape(input_shape).astype(np_type)
    values_tensor = torch.tensor(tmp_values.astype(np.float32), dtype=torch.float32)

    output_golden = torch.heaviside(input_tensor, values_tensor)
    tmp_golden = np.array(output_golden).astype(np_type)

    generated_data = {
        f"{d_type}_input_heaviside.bin": tmp_input.astype(np_type),
        f"{d_type}_values_heaviside.bin": tmp_values.astype(np_type),
        f"{d_type}_golden_heaviside.bin": tmp_golden,
    }

    clean_generated_bin_files()
    for output_file, data in generated_data.items():
        data.tofile(output_file)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4, actually is ", len(sys.argv))
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
