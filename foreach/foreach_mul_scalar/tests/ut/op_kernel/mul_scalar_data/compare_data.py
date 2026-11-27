#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))


def _read_data(path, d_type):
    if d_type == "bfloat16_t":
        # bfloat16 stores the high 16 bits of the corresponding float32 value.
        values = np.fromfile(path, np.uint16).astype(np.uint32)
        return (values << 16).view(np.float32)
    return np.fromfile(path, np_dtype_map[d_type])


np_dtype_map = {
    "float16": np.float16,
    "float32": np.float32,
    "int32": np.int32,
    "bfloat16_t": np.uint16,
}


def compare_data(golden_file_lists, output_file_lists, d_type):
    if d_type == "float16":
        precision = 1 / 1000
    elif d_type == "float32":
        precision = 1 / 10000
    elif d_type == "int32":
        precision = 0
    elif d_type == "bfloat16_t":
        precision = 1 / 10
    else:
        print(f"Unsupported dtype: {d_type}")
        return False

    golden_cases = {
        os.path.basename(path).replace(f"{d_type}_golden_t_foreach_mul", "", 1): path
        for path in golden_file_lists
    }
    output_cases = {
        os.path.basename(path).replace(f"{d_type}_output_t_foreach_mul", "", 1): path
        for path in output_file_lists
    }
    if not golden_cases or golden_cases.keys() != output_cases.keys():
        print("FAILED! Golden and output files do not match.")
        return False

    data_same = True
    for case in sorted(golden_cases):
        gold = golden_cases[case]
        out = output_cases[case]
        tmp_out = _read_data(out, d_type)
        tmp_gold = _read_data(gold, d_type)
        if tmp_out.shape != tmp_gold.shape:
            print(
                f"FAILED! Element count differs: {out} ({tmp_out.size}) vs {gold} ({tmp_gold.size})"
            )
            data_same = False
            continue
        if d_type == "int32":
            diff_res = tmp_out == tmp_gold
        else:
            diff_res = np.isclose(tmp_out, tmp_gold, precision, 0, True)
        diff_idx = np.where(np.logical_not(diff_res))[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + f"/{dtype}_golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + f"/{dtype}_output*.bin"))
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    result = compare_data(golden_file_lists, output_file_lists, d_type)
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: compare_data.py <dtype>", file=sys.stderr)
        sys.exit(2)
    sys.exit(0 if process(sys.argv[1]) else 1)
