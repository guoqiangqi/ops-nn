#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys

import numpy as np


def main():
    if len(sys.argv) != 2 or sys.argv[1] != "float32":
        print("Usage: compare_data.py float32")
        return 1

    try:
        output = np.fromfile("output.bin", dtype=np.float32)
        golden = np.fromfile("golden.bin", dtype=np.float32)
    except OSError as exc:
        print(f"FAILED! Unable to read comparison data: {exc}")
        return 1

    if output.size == 0 or output.shape != golden.shape:
        print(
            f"FAILED! Output and golden shapes differ or are empty: {output.shape} vs {golden.shape}"
        )
        return 1

    matches = np.isclose(output, golden, rtol=1e-4, atol=1e-5)
    diff_indices = np.flatnonzero(~matches)
    if diff_indices.size:
        print(f"FAILED! {diff_indices.size} output values differ from golden.")
        for index in diff_indices[:5]:
            print(f"index: {index}, output: {output[index]}, golden: {golden[index]}")
        return 1

    print("PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
