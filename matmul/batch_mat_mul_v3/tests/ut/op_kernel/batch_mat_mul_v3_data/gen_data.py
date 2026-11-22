# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# /

#!/usr/bin/python3

import sys
from pathlib import Path
import numpy as np


def _clean_bin_files():
    for bin_file in Path(".").glob("*.bin"):
        if bin_file.is_file():
            bin_file.unlink()


def gen_matmul_v3_data(matrix_b, matrix_m, matrix_k, matrix_n):
    if (
        int(matrix_b) <= 0
        or int(matrix_m) <= 0
        or int(matrix_k) <= 0
        or int(matrix_n) <= 0
    ):
        raise ValueError("Matrix dimensions must be positive")
    _clean_bin_files()
    shape_a = np.random.uniform(
        -1, 1, [int(matrix_b), int(matrix_m), int(matrix_k)]
    ).astype(np.float16)
    shape_b = np.random.uniform(
        -1, 1, [int(matrix_b), int(matrix_k), int(matrix_n)]
    ).astype(np.float16)
    shape_output = np.random.uniform(
        -1, 1, [int(matrix_b), int(matrix_m), int(matrix_n)]
    ).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_output.bin")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print(
            "Usage: python gen_data.py <matrix_b> <matrix_m> <matrix_k> <matrix_n>",
            file=sys.stderr,
        )
        sys.exit(1)
    matrix_b, matrix_m, matrix_k, matrix_n = [int(p) for p in sys.argv[1:]]
    gen_matmul_v3_data(matrix_b, matrix_m, matrix_k, matrix_n)
