#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 联通（广东）产业互联网有限公司.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import os
import sys

import numpy as np


curr_dir = os.path.dirname(os.path.realpath(__file__))
TOLERANCE = {
    "float16": (1e-3, 1e-3),
    "float32": (1e-4, 1e-4),
    "bfloat16_t": (1e-2, 1e-3),
}


def read_data(path, dtype):
    np_dtype = {"float16": np.float16, "float32": np.float32, "bfloat16_t": np.uint16}[
        dtype
    ]
    if os.path.getsize(path) % np.dtype(np_dtype).itemsize:
        raise ValueError(f"incomplete {dtype} element in {path}")
    data = np.fromfile(path, np_dtype)
    if dtype == "bfloat16_t":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    return data


def compare_data(dtype):
    if dtype not in TOLERANCE:
        raise ValueError(f"unsupported dtype: {dtype}")
    gold = os.path.join(curr_dir, f"{dtype}_golden_silu_mul.bin")
    out = os.path.join(curr_dir, f"{dtype}_output_silu_mul.bin")
    if not os.path.isfile(gold) or not os.path.isfile(out):
        print("FAILED: missing golden or output file")
        return False
    tmp_gold = read_data(gold, dtype)
    tmp_out = read_data(out, dtype)
    if tmp_gold.size == 0 or tmp_out.shape != tmp_gold.shape:
        print("FAILED: output and golden sizes must match and be nonzero")
        return False
    rtol, atol = TOLERANCE[dtype]
    matches = np.isclose(tmp_out, tmp_gold, rtol=rtol, atol=atol, equal_nan=True)
    diff_idx = np.flatnonzero(~matches)
    if len(diff_idx) == 0:
        print("PASSED!")
        return True
    print("FAILED!")
    for idx in diff_idx[:5]:
        print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
    return False


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("FAILED: expected a dtype argument")
        sys.exit(1)
    try:
        sys.exit(0 if compare_data(sys.argv[1]) else 1)
    except (OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
