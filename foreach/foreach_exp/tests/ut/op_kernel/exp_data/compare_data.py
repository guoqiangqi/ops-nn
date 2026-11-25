#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See the License in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import glob
import os
import sys

import numpy as np

curr_dir = os.path.dirname(os.path.realpath(__file__))


def get_dtype_info(d_type):
    dtype_info = {
        "float16": (np.float16, 1 / 1000),
        "float32": (np.float32, 1 / 10000),
        "bfloat16_t": (np.uint16, 1 / 10),
        "int16": (np.int16, 0),
        "int8": (np.int8, 0),
        "uint8": (np.uint8, 0),
    }
    return dtype_info.get(d_type)


def compare_data(golden_file_lists, output_file_lists, d_type):
    dtype_info = get_dtype_info(d_type)
    if dtype_info is None:
        print(f"FAILED! unsupported dtype: {d_type}")
        return False

    np_dtype, precision = dtype_info
    item_size = np.dtype(np_dtype).itemsize
    if not golden_file_lists or not output_file_lists:
        print("FAILED!")
        print(
            f"no data files: golden {len(golden_file_lists)}, "
            f"output {len(output_file_lists)}"
        )
        return False

    if len(golden_file_lists) != len(output_file_lists):
        print("FAILED!")
        print(
            f"file count mismatch: golden {len(golden_file_lists)}, "
            f"output {len(output_file_lists)}"
        )
        return False

    expected_output_names = {
        os.path.basename(path).replace("golden", "output", 1)
        for path in golden_file_lists
    }
    actual_output_names = {os.path.basename(path) for path in output_file_lists}
    if expected_output_names != actual_output_names:
        print("FAILED!")
        print("output files do not match the golden files")
        return False

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        pair_valid = True
        for path in (gold, out):
            file_size = os.path.getsize(path)
            if file_size == 0 or file_size % item_size != 0:
                print("FAILED!")
                print(
                    f"invalid data size for {os.path.basename(path)}: "
                    f"{file_size} bytes (element size {item_size})"
                )
                data_same = False
                pair_valid = False
        if not pair_valid:
            continue

        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if d_type == "bfloat16_t":
            tmp_out = (tmp_out.astype(np.uint32) << 16).view(np.float32)
            tmp_gold = (tmp_gold.astype(np.uint32) << 16).view(np.float32)
        if tmp_out.shape != tmp_gold.shape:
            print("FAILED!")
            print(
                f"element count mismatch: output {tmp_out.shape}, "
                f"golden {tmp_gold.shape}"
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
    golden_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_golden*.bin"))
    )
    output_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_output*.bin"))
    )
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    return 0 if compare_data(golden_file_lists, output_file_lists, d_type) else 1


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: compare_data.py <dtype>")
        sys.exit(2)
    sys.exit(process(sys.argv[1]))
