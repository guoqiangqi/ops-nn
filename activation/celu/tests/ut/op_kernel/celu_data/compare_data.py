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


def compare_data(golden_file_lists, output_file_lists, d_type):
    np_dtype = np.float32
    if d_type == "float16":
        np_dtype = np.float16
        precision = 1 / 100
    elif d_type == "float32":
        precision = 1 / 10000
    else:
        precision = 1 / 100

    if not golden_file_lists or not output_file_lists:
        print("FAILED! no golden or output files found")
        return False
    if len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! file count mismatch: {len(golden_file_lists)} golden vs "
            f"{len(output_file_lists)} output"
        )
        return False

    input_file = os.path.join(curr_dir, "input_x.bin")
    if not os.path.isfile(input_file):
        print(f"FAILED! input file not found: {input_file}")
        return False

    itemsize = np.dtype(np_dtype).itemsize
    expected_bytes = os.path.getsize(input_file)
    if expected_bytes == 0 or expected_bytes % itemsize != 0:
        print(f"FAILED! invalid input file size: {expected_bytes} bytes")
        return False

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        try:
            golden_bytes = os.path.getsize(gold)
            output_bytes = os.path.getsize(out)
        except OSError as error:
            print(f"FAILED! unable to read file size: {error}")
            data_same = False
            continue

        if golden_bytes != expected_bytes or output_bytes != expected_bytes:
            print(
                f"FAILED! file size mismatch: expected {expected_bytes} bytes, "
                f"got {golden_bytes} golden and {output_bytes} output bytes"
            )
            data_same = False
            continue

        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if tmp_out.shape != tmp_gold.shape:
            print(
                f"FAILED! shape mismatch: {tmp_out.shape} output vs {tmp_gold.shape} golden"
            )
            data_same = False
            continue
        diff_res = np.isclose(tmp_out, tmp_gold, precision, 0, True)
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
