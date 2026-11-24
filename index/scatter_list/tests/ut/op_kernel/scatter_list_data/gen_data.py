#!/usr/bin/python3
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


def gen_data_and_golden(B, N, S1, S2, D):
    B, N, S1, S2, D = map(int, (B, N, S1, S2, D))
    if min(B, N, S1, S2, D) <= 0:
        raise ValueError("B, N, S1, S2, and D must be positive integers")
    if S2 > S1:
        raise ValueError("S2 must not exceed S1")

    clean_generated_bin_files()
    var_list = []
    for i in range(B):
        var = np.random.uniform(0, 1, [N, S1, D]).astype(np.int8)
        var.tofile(f"./var_{i}.bin")
        var_list.append(var)
    indice = np.random.uniform(0, S1 - S2 + 1, [B]).astype(np.int32)
    indice.tofile("./indice.bin")
    updates = np.random.uniform(1, 2, [B, N, S2, D]).astype(np.int8)
    updates.tofile("./updates.bin")
    mask = np.random.uniform(0, 2, [B]).astype(np.uint8)
    mask.tofile("./mask.bin")

    for i in range(int(B)):
        if mask[i] != 0:
            for j in range(int(N)):
                for k in range(int(S2)):
                    for col_idx in range(D):
                        var_list[i][j][indice[i] + k][col_idx] = updates[i][j][k][
                            col_idx
                        ]
        var_list[i].tofile(f"./golden_{i}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Param num must be 6.")
        exit(1)
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    exit(0)
