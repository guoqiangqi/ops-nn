# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#!/usr/bin/python3

import sys
from pathlib import Path
import numpy as np


def _clean_bin_files():
    for bin_file in Path(".").glob("*.bin"):
        if bin_file.is_file():
            bin_file.unlink()


def gen_gemm_v2_data(m, k, n):
    if int(m) <= 0 or int(k) <= 0 or int(n) <= 0:
        raise ValueError("Matrix dimensions must be positive")
    _clean_bin_files()
    shape_a = np.random.uniform(-1, 1, [int(m), int(k)]).astype(np.float16)
    shape_b = np.random.uniform(-1, 1, [int(k), int(n)]).astype(np.float16)
    shape_output = np.random.uniform(-1, 1, [int(m), int(n)]).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_c.bin")
    shape_output.tofile("shape_output.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Usage: python gen_data.py <m> <k> <n>", file=sys.stderr)
        sys.exit(1)
    m, k, n = [int(p) for p in sys.argv[1:]]
    gen_gemm_v2_data(m, k, n)
