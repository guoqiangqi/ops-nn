#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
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
PRECISION = {"float16": 1 / 1000, "float32": 1 / 10000, "bfloat16_t": 1 / 1000}


def read_data(path, d_type):
    np_dtype = {
        "float16": np.float16,
        "float32": np.float32,
        "bfloat16_t": np.uint16,
    }[d_type]
    if os.path.getsize(path) % np.dtype(np_dtype).itemsize:
        raise ValueError(f"incomplete {d_type} element in {path}")

    data = np.fromfile(path, np_dtype)
    if d_type == "bfloat16_t":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    return data


def compare_data(golden_file_lists, output_file_lists, d_type):
    if d_type not in PRECISION:
        raise ValueError(f"unsupported dtype: {d_type}")
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print("FAILED: expected matching golden and output files")
        return False

    outputs_by_name = {os.path.basename(path): path for path in output_file_lists}
    expected_outputs = [
        os.path.basename(path).replace(
            "_golden_t_foreach_norm_", "_output_t_foreach_norm_", 1
        )
        for path in golden_file_lists
    ]
    if set(expected_outputs) != set(outputs_by_name):
        print("FAILED: expected matching golden and output files")
        return False

    data_same = True
    for gold, output_name in zip(golden_file_lists, expected_outputs):
        out = outputs_by_name[output_name]
        tmp_gold = read_data(gold, d_type)
        tmp_out = read_data(out, d_type)
        if tmp_gold.size == 0 or tmp_out.shape != tmp_gold.shape:
            print(f"FAILED: {os.path.basename(out)} sizes must match and be nonzero")
            data_same = False
            continue

        diff_res = np.isclose(
            tmp_out, tmp_gold, rtol=PRECISION[d_type], atol=0, equal_nan=True
        )
        diff_idx = np.flatnonzero(~diff_res)
        if len(diff_idx) == 0:
            print(f"PASSED: {os.path.basename(out)}")
        else:
            print(f"FAILED: {os.path.basename(out)}")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_golden_t_foreach_norm_*.bin"))
    )
    output_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_output_t_foreach_norm_*.bin"))
    )
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("FAILED: expected a dtype argument")
        sys.exit(1)
    try:
        sys.exit(0 if process(sys.argv[1]) else 1)
    except (OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
