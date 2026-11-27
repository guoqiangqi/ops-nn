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
import numpy as np
import re
from pathlib import Path


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
    }
    if d_type == "bfloat16_t":
        import tensorflow as tf

        np_type = tf.bfloat16.as_numpy_dtype
    else:
        try:
            np_type = d_type_dict[d_type]
        except KeyError as exc:
            raise ValueError(f"Unsupported dtype: {d_type}") from exc

    shape_list = parse_str_to_shape_list(shape_str)
    if not shape_list or any(
        not shape or any(dim <= 0 for dim in shape) for shape in shape_list
    ):
        raise ValueError(f"Invalid shape string: {shape_str}")

    for old_file in Path(".").glob(f"{d_type}_*foreach_mul*.bin"):
        old_file.unlink()

    for index, shape in enumerate(shape_list):
        if d_type == "int32":
            tmp_input = np.random.randint(-2, 3, size=shape, dtype=np.int32)
            if tmp_input.size > 0:
                tmp_input.flat[0] = -1
            if tmp_input.size > 1:
                tmp_input.flat[1] = 1
        else:
            tmp_input = (np.random.rand(*shape) * 2 - 1).astype(np_type)
        tmp_golden = tmp_input * 3

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_mul{index}.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_mul{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: gen_data.py <shape> <scalar> <dtype>", file=sys.stderr)
        sys.exit(2)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[3])
    except (ImportError, ValueError) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
