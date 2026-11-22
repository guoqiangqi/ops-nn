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
from pathlib import Path
import numpy as np
import re


def _clean_bin_files():
    for bin_file in Path(".").glob("*.bin"):
        if bin_file.is_file():
            bin_file.unlink()


def _get_bfloat16_dtype():
    from ml_dtypes import bfloat16

    return bfloat16


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def gen_data_and_golden(shape_str, scale_value=2.0, d_type="float32"):
    scale_value = float(scale_value)
    if d_type == "bfloat16_t":
        np_type = _get_bfloat16_dtype()
    else:
        d_type_dict = {
            "float32": np.float32,
            "float16": np.float16,
            "int32": np.int32,
            "int16": np.int16,
            "int8": np.int8,
            "uint8": np.uint8,
        }
        if d_type not in d_type_dict:
            raise ValueError(f"Unsupported dtype: {d_type!r}")
        np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    if not shape_list or any(
        not shape or any(dim <= 0 for dim in shape) for shape in shape_list
    ):
        raise ValueError(f"Invalid shape_str: {shape_str!r}")
    _clean_bin_files()
    if d_type == "bfloat16_t":
        scalar = np.array(scale_value).astype(np.float32)
    else:
        scalar = np.array(scale_value).astype(np_type)
    for index, shape in enumerate(shape_list):
        if d_type in ["int32", "int16", "int8", "uint8"]:
            max_val = 10 if d_type != "uint8" else 5
            min_val = -10 if d_type != "uint8" else 0
            tmp_input_1 = np.random.randint(min_val, max_val, size=shape).astype(
                np.float32
            )
            tmp_input_2 = np.random.randint(min_val, max_val, size=shape).astype(
                np.float32
            )
            tmp_golden = (tmp_input_1 + tmp_input_2 * scale_value).astype(np_type)
        else:
            tmp_input_1 = np.random.rand(*shape) * 100
            tmp_input_2 = np.random.rand(*shape) * 100
            tmp_golden = (
                tmp_input_1.astype(np_type) + tmp_input_2.astype(np_type) * scalar
            )
        tmp_input_1.astype(np_type).tofile(f"{d_type}_input_t_foreach_add{index}_1.bin")
        tmp_input_2.astype(np_type).tofile(f"{d_type}_input_t_foreach_add{index}_2.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_add{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3])
