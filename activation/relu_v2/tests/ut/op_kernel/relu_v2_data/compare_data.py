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

import numpy as np


def compare_data(dtype):
    dtype_map = {"float16": np.float16, "float32": np.float32}
    if dtype not in dtype_map:
        print(f"Unsupported dtype: {dtype}")
        return False

    try:
        output = np.fromfile("output.bin", dtype=dtype_map[dtype])
        golden = np.fromfile("golden.bin", dtype=dtype_map[dtype])
        mask = np.fromfile("mask.bin", dtype=np.uint8)
        golden_mask = np.fromfile("golden_mask.bin", dtype=np.uint8)
    except OSError as exc:
        print(f"Failed to read comparison data: {exc}")
        return False

    if any(data.size == 0 for data in (output, golden, mask, golden_mask)):
        print("Output and golden files must not be empty.")
        return False
    if output.size != golden.size or mask.size != golden_mask.size:
        print("Output and golden file sizes do not match.")
        return False

    tolerance = 1e-3 if dtype == "float16" else 1e-4
    diff_indices = np.flatnonzero(
        ~np.isclose(output, golden, rtol=tolerance, atol=tolerance, equal_nan=True)
    )
    mask_diff_indices = np.flatnonzero(mask != golden_mask)
    if diff_indices.size or mask_diff_indices.size:
        print("Output or mask does not match golden.")
        for index in diff_indices[:5]:
            print(
                f"output index: {index}, output: {output[index]}, "
                f"golden: {golden[index]}"
            )
        for index in mask_diff_indices[:5]:
            print(
                f"mask index: {index}, output: {mask[index]}, "
                f"golden: {golden_mask[index]}"
            )
        return False

    print("Output and mask match golden.")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python compare_data.py <float16|float32>")
        sys.exit(1)
    sys.exit(0 if compare_data(sys.argv[1]) else 1)
