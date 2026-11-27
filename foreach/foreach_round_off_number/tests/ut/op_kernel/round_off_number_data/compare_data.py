#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
import glob
import os
import sys

import numpy as np

curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file_lists, output_file_lists, d_type):
    np_dtype = np.float32
    if d_type == "float16":
        np_dtype = np.float16
        precision = 1 / 1000
    elif d_type in ("bfloat16", "bfloat16_t"):
        np_dtype = np.uint16
        precision = 0
    elif d_type == "float32":
        precision = 1 / 10000
    elif d_type == "int32":
        np_dtype = np.int32
        precision = 1 / 10000
    elif d_type == "int16":
        np_dtype = np.int16
        precision = 1 / 10000
    else:
        precision = 1 / 10

    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print(
            "FAILED! expected matching non-empty golden and output file lists, "
            f"got {len(golden_file_lists)} golden and {len(output_file_lists)} output files"
        )
        return False

    golden_names = [os.path.basename(path) for path in golden_file_lists]
    output_names = [os.path.basename(path) for path in output_file_lists]
    expected_output_names = [
        name.replace("golden", "output", 1) for name in golden_names
    ]
    if expected_output_names != output_names:
        print("FAILED! golden and output file names do not match")
        return False

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if tmp_out.size != tmp_gold.size:
            print(
                f"FAILED! file size mismatch: output {tmp_out.size}, golden {tmp_gold.size}"
            )
            data_same = False
            continue
        if d_type in ("bfloat16", "bfloat16_t", "int16", "int32"):
            diff_idx = np.where(tmp_out != tmp_gold)[0]
        else:
            diff_res = np.isclose(
                tmp_out, tmp_gold, rtol=0, atol=precision, equal_nan=True
            )
            diff_idx = np.where(~diff_res)[0]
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
    result = compare_data(golden_file_lists, output_file_lists, d_type)
    sys.exit(0 if result else 1)


if __name__ == "__main__":
    process(sys.argv[1])
