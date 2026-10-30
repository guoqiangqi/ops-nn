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
import glob
import os
import numpy as np

curr_dir = os.path.dirname(os.path.realpath(__file__))


def _read_file(path, d_type):
    if d_type == "bfloat16_t":
        # bfloat16 file stores raw 16-bit patterns; widen to float32 before compare.
        raw = np.fromfile(path, dtype=np.uint16)
        return (raw.astype(np.uint32) << 16).view(np.float32)
    if d_type == "float16":
        return np.fromfile(path, dtype=np.float16)
    if d_type == "int32":
        return np.fromfile(path, dtype=np.int32)
    return np.fromfile(path, dtype=np.float32)


def compare_data(golden_file_lists, output_file_lists, d_type):
    if len(golden_file_lists) != len(output_file_lists) or not golden_file_lists:
        print(f"FAILED: file count mismatch golden={len(golden_file_lists)} output={len(output_file_lists)}")
        return False

    precision = {"float16": 1e-3, "float32": 1e-4, "int32": 1e-4}.get(d_type, 1e-2)
    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        tmp_gold = _read_file(gold, d_type)
        tmp_out = _read_file(out, d_type)
        if tmp_gold.size == 0 or tmp_gold.shape != tmp_out.shape:
            print(f"FAILED: length/shape mismatch gold={tmp_gold.shape} out={tmp_out.shape}")
            return False
        diff_res = np.isclose(tmp_out, tmp_gold, rtol=precision, atol=precision, equal_nan=True)
        diff_idx = np.where(diff_res != True)[0]  # noqa: E712
        if diff_idx.size != 0:
            print(f"FAILED: {diff_idx.size}/{tmp_gold.size} elements differ in {os.path.basename(out)}; "
                  f"first index {diff_idx[0]}")
            data_same = False

    if data_same:
        print("PASSED!")
    return data_same


def get_file_lists(d_type):
    golden_file_lists = sorted(glob.glob(os.path.join(curr_dir, "*golden*.bin")))
    output_file_lists = sorted(glob.glob(os.path.join(curr_dir, "*output*.bin")))
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("usage: compare_data.py <dtype>")
        sys.exit(2)
    sys.exit(0 if process(sys.argv[1]) else 1)
