#!/usr/bin/python3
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


def parse_dimensions(args):
    try:
        dimensions = [int(value) for value in args]
    except ValueError as exc:
        raise ValueError("B, N, S1, S2 and D must be integers.") from exc

    if any(value <= 0 for value in dimensions):
        raise ValueError("B, N, S1, S2 and D must be positive.")
    if dimensions[3] > dimensions[2]:
        raise ValueError("S2 must not be greater than S1.")
    return dimensions


def gen_data_and_golden(B, N, S1, S2, D):
    var_list = []
    generated_files = {}
    rng = np.random.default_rng(0)
    for i in range(int(B)):
        var = rng.integers(-128, 128, [int(N), int(S1), int(D)], dtype=np.int16).astype(
            np.int8
        )
        boundary_values = np.array([-128, -1, 0, 1, 127], dtype=np.int8)
        var.flat[: min(var.size, boundary_values.size)] = boundary_values[
            : min(var.size, boundary_values.size)
        ]
        generated_files[f"var_{i}.bin"] = var.copy()
        var_list.append(var)
    indice = rng.integers(0, int(S1) - int(S2) + 1, [int(B)], dtype=np.int32)
    generated_files["indice.bin"] = indice
    update_shape = [int(B), int(N), int(S2), int(D)]
    update_count = int(np.prod(update_shape))
    updates = (
        np.arange(update_count, dtype=np.uint8).view(np.int8).reshape(update_shape)
    )
    updates.flat[: min(updates.size, boundary_values.size)] = boundary_values[
        : min(updates.size, boundary_values.size)
    ]
    generated_files["updates.bin"] = updates
    mask = np.zeros(int(B), dtype=np.uint8)
    mask[::2] = 1
    generated_files["mask.bin"] = mask

    for i in range(int(B)):
        if mask[i] != 0:
            for j in range(int(N)):
                for k in range(int(S2)):
                    for d_idx in range(int(D)):
                        var_list[i][j][indice[i] + k][d_idx] = updates[i][j][k][d_idx]
        generated_files[f"golden_{i}.bin"] = var_list[i]

    cleanup_generated_bin_files()
    for filename, data in generated_files.items():
        data.tofile(f"./{filename}")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Param num must be 6.")
        sys.exit(1)
    try:
        dimensions = parse_dimensions(sys.argv[1:])
    except ValueError as exc:
        print(exc)
        sys.exit(1)
    gen_data_and_golden(*dimensions)
    sys.exit(0)
