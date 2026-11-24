#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import os
import numpy as np


def clean_generated_bin_files():
    fixed_names = {"indice.bin", "updates.bin", "mask.bin"}
    indexed_prefixes = ("var", "golden", "output")
    for file_name in os.listdir("."):
        is_indexed_output = any(
            file_name.startswith(f"{prefix}_")
            and file_name.endswith(".bin")
            and file_name[len(prefix) + 1 : -4].isdigit()
            for prefix in indexed_prefixes
        )
        if (file_name in fixed_names or is_indexed_output) and os.path.isfile(
            file_name
        ):
            os.remove(file_name)


def gen_data_and_golden(var_shape, update_shape):
    var_shape_list = list(map(int, var_shape[1:-1].split(",")))
    update_shape_list = list(map(int, update_shape[1:-1].split(",")))
    if len(var_shape_list) != 4 or len(update_shape_list) != 4:
        raise ValueError("var_shape and update_shape must each contain four values")
    if any(value <= 0 for value in var_shape_list + update_shape_list):
        raise ValueError("all shape dimensions must be positive integers")
    if var_shape_list[0] != update_shape_list[0]:
        raise ValueError("var_shape and update_shape batch sizes must match")
    if any(
        update_dim > var_dim
        for update_dim, var_dim in zip(update_shape_list[1:], var_shape_list[1:])
    ):
        raise ValueError("update_shape dimensions must fit within var_shape")

    clean_generated_bin_files()
    var_list = []
    for i in range(int(var_shape_list[0])):
        var = np.random.uniform(
            i, i, [var_shape_list[1], var_shape_list[2], var_shape_list[3]]
        ).astype(np.float16)
        var.tofile(f"./var_{i}.bin")
        var_list.append(var)
    indice = np.random.uniform(0, 0, [var_shape_list[0]]).astype(np.int32)
    indice.tofile("./indice.bin")
    updates = np.random.uniform(1, 2, update_shape_list).astype(np.float16)
    updates.tofile("./updates.bin")
    mask = np.random.uniform(0, 2, [var_shape_list[0]]).astype(np.uint8)
    mask.tofile("./mask.bin")

    for i in range(var_shape_list[0]):
        if mask[i] == 1:
            for j in range(update_shape_list[1]):
                for row_idx in range(update_shape_list[2]):
                    for col_idx in range(update_shape_list[3]):
                        var_list[i][j][row_idx][indice[i] + col_idx] = updates[i][j][
                            row_idx
                        ][col_idx]
        var_list[i].tofile(f"./golden_{i}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2])
    exit(0)
