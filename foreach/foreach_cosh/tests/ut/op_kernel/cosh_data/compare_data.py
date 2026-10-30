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


def _read_values(path, d_type):
    # bfloat16 has no numpy dtype; read the 16-bit words and widen to float32
    # instead of misreading them as float32 (which consumes 4 bytes per value).
    if d_type in ("bfloat16", "bf16"):
        raw = np.fromfile(path, np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32)
    np_dtype = {
        "float16": np.float16,
        "float32": np.float32,
        "float64": np.float64,
    }.get(d_type, np.float32)
    return np.fromfile(path, np_dtype).astype(np.float32)


def _precision(d_type):
    if d_type == "float16":
        return 1 / 1000
    if d_type == "float32":
        return 1 / 10000
    return 1 / 10


def compare_data(golden_file_lists, output_file_lists, d_type):
    precision = _precision(d_type)

    data_same = True
    if len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! file count mismatch: golden={len(golden_file_lists)} output={len(output_file_lists)}"
        )
        return False
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_out = _read_values(out, d_type)
        tmp_gold = _read_values(gold, d_type)
        if tmp_out.shape != tmp_gold.shape:
            print(
                f"FAILED! shape mismatch: output={tmp_out.shape} golden={tmp_gold.shape}"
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
    if not golden_file_lists or not output_file_lists:
        print("FAILED! no golden/output binaries found")
        return False
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    ok = process(sys.argv[1]) if len(sys.argv) > 1 else False
    # The UT calls this via system(); a non-zero exit is what makes the UT fail.
    sys.exit(0 if ok else 1)
