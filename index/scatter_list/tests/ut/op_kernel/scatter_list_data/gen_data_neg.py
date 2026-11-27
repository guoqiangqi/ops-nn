#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import re
import sys

import numpy as np


GENERATED_BIN_FILE_PATTERN = re.compile(
    r"(?:var|golden|output)_\d+\.bin|(?:indice|updates|mask)\.bin"
)


def cleanup_generated_bin_files():
    for filename in os.listdir("."):
        if GENERATED_BIN_FILE_PATTERN.fullmatch(filename):
            os.remove(filename)


def parse_shape(value, name):
    value = value.strip()
    if not value.startswith("[") or not value.endswith("]"):
        raise ValueError(f"{name} must be a bracketed list of four dimensions.")

    try:
        dimensions = [int(item.strip()) for item in value[1:-1].split(",")]
    except ValueError as exc:
        raise ValueError(f"{name} must contain integer dimensions.") from exc

    if len(dimensions) != 4 or any(dimension <= 0 for dimension in dimensions):
        raise ValueError(f"{name} must contain four positive dimensions.")
    return dimensions


def validate_shapes(var_shape, update_shape):
    if var_shape[:3] != update_shape[:3]:
        raise ValueError("The first three dimensions must match.")
    if update_shape[3] > var_shape[3]:
        raise ValueError("The update width must not exceed the variable width.")


def gen_data_and_golden(var_shape, update_shape):
    var_list = []
    generated_files = {}
    rng = np.random.default_rng(0)
    var_shape_list = var_shape
    update_shape_list = update_shape
    for i in range(int(var_shape_list[0])):
        var = rng.uniform(
            i, i, [var_shape_list[1], var_shape_list[2], var_shape_list[3]]
        ).astype(np.float16)
        generated_files[f"var_{i}.bin"] = var.copy()
        var_list.append(var)
    indice = rng.uniform(0, 0, [var_shape_list[0]]).astype(np.int32)
    generated_files["indice.bin"] = indice
    updates = rng.uniform(1, 2, update_shape_list).astype(np.float16)
    generated_files["updates.bin"] = updates
    mask = np.zeros(var_shape_list[0], dtype=np.uint8)
    mask[::2] = 1
    generated_files["mask.bin"] = mask

    for i in range(var_shape_list[0]):
        if mask[i] == 1:
            for j in range(update_shape_list[1]):
                for axis2_idx in range(update_shape_list[2]):
                    for k in range(update_shape_list[3]):
                        var_list[i][j][axis2_idx][indice[i] + k] = updates[i][j][
                            axis2_idx
                        ][k]
        generated_files[f"golden_{i}.bin"] = var_list[i]

    cleanup_generated_bin_files()
    for filename, data in generated_files.items():
        data.tofile(f"./{filename}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        sys.exit(1)
    try:
        var_shape = parse_shape(sys.argv[1], "var_shape")
        update_shape = parse_shape(sys.argv[2], "update_shape")
        validate_shapes(var_shape, update_shape)
    except ValueError as exc:
        print(exc)
        sys.exit(1)
    gen_data_and_golden(var_shape, update_shape)
    sys.exit(0)
