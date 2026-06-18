#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import sys
import numpy as np
import glob
import os
import struct

curr_dir = os.path.dirname(os.path.realpath(__file__))


def bfloat16_to_float32(data_bytes):
    """Convert bfloat16 bytes to float32 numpy array."""
    n = len(data_bytes) // 2
    result = np.zeros(n, dtype=np.float32)
    for i in range(n):
        bf16 = data_bytes[i*2:i*2+2]
        f32_bytes = b'\x00\x00' + bf16  # prepend zeros (little-endian: upper bytes)
        result[i] = struct.unpack('f', f32_bytes)[0]
    return result


def compare_data(golden_file_lists, output_file_lists, d_type):
    if d_type == "float16":
        np_dtype = np.float16
        rtol = 1e-2
        atol = 1e-3
    elif d_type == "float32":
        np_dtype = np.float32
        rtol = 1e-4
        atol = 1e-5
    elif d_type == "bfloat16":
        np_dtype = None  # handled specially
        rtol = 1e-2
        atol = 1e-2
    else:
        np_dtype = np.float32
        rtol = 1e-2
        atol = 1e-3

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        if d_type == "bfloat16":
            with open(out, "rb") as f:
                tmp_out = bfloat16_to_float32(f.read())
            with open(gold, "rb") as f:
                tmp_gold = bfloat16_to_float32(f.read())
        else:
            tmp_out = np.fromfile(out, np_dtype)
            tmp_gold = np.fromfile(gold, np_dtype)

        diff_res = np.isclose(tmp_out, tmp_gold, rtol=rtol, atol=atol)
        diff_idx = np.where(diff_res != True)[0]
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


if __name__ == '__main__':
    process(sys.argv[1])
