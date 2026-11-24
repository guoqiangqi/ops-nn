#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
import sys
import os
import numpy as np
import re
import tensorflow as tf
import torch


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def cleanup_generated_bin_files(d_type_dict):
    dtype_pattern = "|".join(re.escape(d_type) for d_type in d_type_dict)
    output_pattern = re.compile(
        rf"(?:{dtype_pattern})_(?:input|golden|output)_t_foreach_pow\d+\.bin"
    )
    for file_name in os.listdir("."):
        if output_pattern.fullmatch(file_name):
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
        raise ValueError("No shapes found in shape string")

    generated_data = []
    for index, shape in enumerate(shape_list):
        tmp_input = np.random.rand(*shape) * 2 - 1
        tmp_golden = torch.pow(3, torch.tensor(tmp_input)).numpy()
        generated_data.append(
            (index, tmp_input.astype(np_type), tmp_golden.astype(np_type))
        )

    cleanup_generated_bin_files(d_type_dict)
    for index, tmp_input, tmp_golden in generated_data:
        tmp_input.tofile(f"{d_type}_input_t_foreach_pow{index}.bin")
        tmp_golden.tofile(f"{d_type}_golden_t_foreach_pow{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 3.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[3])
