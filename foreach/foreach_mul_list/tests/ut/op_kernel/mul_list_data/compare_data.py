#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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


def compare_data(golden_file_lists, output_file_lists, d_type):
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! golden/output file count mismatch: "
            f"golden={len(golden_file_lists)}, output={len(output_file_lists)}"
        )
        return False

    np_dtype = np.float32
    if d_type == "float16":
        np_dtype = np.float16
        precision = 1 / 1000
    elif d_type == "float32":
        precision = 1 / 10000
    elif d_type == "int32":
        np_dtype = np.int32
        precision = 0
    elif d_type == "int16":
        np_dtype = np.int16
        precision = 0
    elif d_type == "int8":
        np_dtype = np.int8
        precision = 0
    elif d_type == "uint8":
        np_dtype = np.uint8
        precision = 0
    elif d_type == "bfloat16_t":
        import ml_dtypes

        np_dtype = ml_dtypes.bfloat16
        precision = 1 / 1000
    else:
        precision = 1 / 1000
    is_integer = np.issubdtype(np_dtype, np.integer)

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        expected_output = os.path.basename(gold).replace("_golden_", "_output_")
        if expected_output == os.path.basename(
            gold
        ) or expected_output != os.path.basename(out):
            print(f"FAILED! output file does not match golden file: {gold} / {out}")
            data_same = False
            continue

        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if tmp_out.size == 0 or tmp_gold.size == 0 or tmp_out.size != tmp_gold.size:
            print(
                f"FAILED! file: {out}, element count mismatch: "
                f"golden={tmp_gold.size}, output={tmp_out.size}"
            )
            data_same = False
            continue

        if is_integer:
            diff_res = tmp_out == tmp_gold
        else:
            diff_res = np.isclose(
                tmp_out.astype(np.float32),
                tmp_gold.astype(np.float32),
                precision,
                0,
                True,
            )
        diff_idx = np.flatnonzero(~diff_res)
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
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    sys.exit(0 if process(sys.argv[1]) else 1)
