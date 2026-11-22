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


def gen_data_and_golden(shape_str, d_type="float32"):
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
    for index, shape in enumerate(shape_list):
        rng = np.random.default_rng(20260715 + index)
        if d_type == "int16":
            tmp_input_1 = rng.integers(-32768, 32768, size=shape, dtype=np.int16)
            tmp_input_2 = rng.integers(-32768, 32768, size=shape, dtype=np.int16)
        elif d_type == "int8":
            tmp_input_1 = rng.integers(-128, 128, size=shape, dtype=np.int8)
            tmp_input_2 = rng.integers(-128, 128, size=shape, dtype=np.int8)
        elif d_type == "uint8":
            tmp_input_1 = rng.integers(0, 256, size=shape, dtype=np.uint8)
            tmp_input_2 = rng.integers(0, 256, size=shape, dtype=np.uint8)
        elif d_type == "int32":
            tmp_input_1 = rng.integers(-1000, 1001, size=shape, dtype=np.int32)
            tmp_input_2 = rng.integers(-1000, 1001, size=shape, dtype=np.int32)
        else:
            tmp_input_1 = rng.uniform(-10.0, 10.0, size=shape).astype(np_type)
            tmp_input_2 = rng.uniform(-10.0, 10.0, size=shape).astype(np_type)

        tmp_golden = tmp_input_1.astype(np_type) * tmp_input_2.astype(np_type)

        tmp_input_1.astype(np_type).tofile(f"{d_type}_input_t_foreach_mul{index}_1.bin")
        tmp_input_2.astype(np_type).tofile(f"{d_type}_input_t_foreach_mul{index}_2.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_mul{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2])
