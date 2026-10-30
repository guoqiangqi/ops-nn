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

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))

_NP_DTYPE = {
    "float16": np.float16,
    "float32": np.float32,
    "int32": np.int32,
    "bfloat16_t": np.uint16,
}
_EXACT_DTYPE = {"int32", "bfloat16_t"}


def compare_data(golden_file_lists, output_file_lists, d_type):
    if d_type not in _NP_DTYPE:
        print(f"FAILED! unsupported dtype: {d_type}")
        return False
    np_dtype = _NP_DTYPE[d_type]
    exact = d_type in _EXACT_DTYPE
    precision = 1 / 1000 if d_type == "float16" else 1 / 10000

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if tmp_out.shape != tmp_gold.shape:
            print(
                f"FAILED! shape mismatch: output {tmp_out.shape} vs golden {tmp_gold.shape}"
            )
            data_same = False
            continue
        if exact:
            diff_idx = np.where(tmp_out != tmp_gold)[0]
        else:
            diff_idx = np.where(~np.isclose(tmp_out, tmp_gold, precision, 0, True))[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(curr_dir + "/*golden*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + "/*output*.bin"))
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! file count mismatch: {len(golden_file_lists)} golden vs {len(output_file_lists)} output"
        )
        return False
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    sys.exit(0 if process(sys.argv[1]) else 1)
