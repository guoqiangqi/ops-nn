#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import glob
import os
import sys

import numpy as np


curr_dir = os.path.dirname(os.path.realpath(__file__))
PRECISION = {
    "float16": 1 / 1000,
    "float32": 1 / 10000,
    "bfloat16_t": 1 / 10,
    "float64": 1 / 100,
}
EXACT_DTYPES = {
    "int8_t",
    "uint8_t",
    "int16_t",
    "uint16_t",
    "int32_t",
    "uint32_t",
    "int64_t",
    "uint64_t",
    "bool",
}
DTYPES = {
    "float16": np.float16,
    "float32": np.float32,
    "float64": np.float64,
    "bfloat16_t": np.uint16,
    "int8_t": np.int8,
    "uint8_t": np.uint8,
    "int16_t": np.int16,
    "uint16_t": np.uint16,
    "int32_t": np.int32,
    "uint32_t": np.uint32,
    "int64_t": np.int64,
    "uint64_t": np.uint64,
    "bool": np.bool_,
}


def read_data(path, dtype):
    np_dtype = DTYPES[dtype]
    if os.path.getsize(path) % np.dtype(np_dtype).itemsize:
        raise ValueError(f"incomplete {dtype} element in {path}")
    data = np.fromfile(path, np_dtype)
    if dtype == "bfloat16_t":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    return data


def compare_data(dtype):
    if dtype not in DTYPES:
        raise ValueError(f"unsupported dtype: {dtype}")
    goldens = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_golden_t_foreach_copy_*.bin"))
    )
    outputs = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_output_t_foreach_copy_*.bin"))
    )
    expected = [
        os.path.join(
            curr_dir,
            os.path.basename(gold).replace(
                "_golden_t_foreach_copy_", "_output_t_foreach_copy_", 1
            ),
        )
        for gold in goldens
    ]
    if not goldens or set(expected) != set(outputs):
        print("FAILED: expected matching golden and output files")
        return False

    data_same = True
    for gold, out in zip(goldens, expected):
        tmp_gold = read_data(gold, dtype)
        tmp_out = read_data(out, dtype)
        if tmp_gold.size == 0 or tmp_out.shape != tmp_gold.shape:
            print(f"FAILED: {os.path.basename(out)} sizes must match and be nonzero")
            data_same = False
            continue
        if dtype in EXACT_DTYPES:
            matches = np.equal(tmp_out, tmp_gold)
        else:
            matches = np.isclose(
                tmp_out, tmp_gold, rtol=PRECISION[dtype], atol=0, equal_nan=True
            )
        diff_idx = np.flatnonzero(~matches)
        if len(diff_idx) == 0:
            print(f"PASSED: {os.path.basename(out)}")
        else:
            print(f"FAILED: {os.path.basename(out)}")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("FAILED: expected a dtype argument")
        sys.exit(1)
    try:
        sys.exit(0 if compare_data(sys.argv[1]) else 1)
    except (OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
