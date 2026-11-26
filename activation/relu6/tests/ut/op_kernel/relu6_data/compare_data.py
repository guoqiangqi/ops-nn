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
import math
import mmap
import os
import struct
import sys


curr_dir = os.path.dirname(os.path.realpath(__file__))
RTOL = {"float16": 1 / 100, "float32": 1 / 10000, "bfloat16": 1 / 100}
ITEMSIZE = {"float16": 2, "float32": 4, "int32": 4, "bfloat16": 2}
STRUCT_FORMAT = {"float16": "<e", "float32": "<f", "int32": "<i"}


def iter_data(path, dtype):
    if dtype == "bfloat16":
        with open(path, "rb") as stream:
            with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
                for (bits,) in struct.iter_unpack("<H", data):
                    yield struct.unpack("<f", struct.pack("<I", bits << 16))[0]
        return

    with open(path, "rb") as stream:
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
            for (value,) in struct.iter_unpack(STRUCT_FORMAT[dtype], data):
                yield value


def values_match(output, golden, dtype):
    if dtype == "int32" or output == golden:
        return output == golden
    if math.isnan(output) and math.isnan(golden):
        return True
    return abs(output - golden) <= RTOL[dtype] * abs(golden)


def compare_data(golden_file_lists, output_file_lists, dtype):
    if dtype not in ITEMSIZE:
        raise ValueError(f"unsupported dtype: {dtype}")
    if not golden_file_lists:
        print("FAILED: no golden files found")
        return False

    expected = {
        os.path.join(
            curr_dir,
            os.path.basename(gold).replace("golden", "output", 1),
        )
        for gold in golden_file_lists
    }
    if expected != set(output_file_lists):
        print("FAILED: expected matching golden and output files")
        return False

    data_same = True
    for gold in sorted(golden_file_lists):
        out = os.path.join(
            curr_dir,
            os.path.basename(gold).replace("golden", "output", 1),
        )
        gold_size = os.path.getsize(gold)
        out_size = os.path.getsize(out)
        if gold_size == 0 or out_size != gold_size:
            print(f"FAILED: {os.path.basename(out)} sizes must match and be nonzero")
            data_same = False
            continue
        if gold_size % ITEMSIZE[dtype]:
            raise ValueError(f"incomplete {dtype} element in {gold}")

        mismatches = []
        for index, (gold_value, output_value) in enumerate(
            zip(iter_data(gold, dtype), iter_data(out, dtype))
        ):
            if not values_match(output_value, gold_value, dtype):
                mismatches.append((index, output_value, gold_value))
        if not mismatches:
            print(f"PASSED: {os.path.basename(out)}")
        else:
            print(f"FAILED: {os.path.basename(out)}")
            for index, output_value, gold_value in mismatches[:5]:
                print(f"index: {index}, output: {output_value}, golden: {gold_value}")
            data_same = False

    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(glob.glob(os.path.join(curr_dir, "*golden*.bin")))
    output_file_lists = sorted(glob.glob(os.path.join(curr_dir, "*output*.bin")))
    return golden_file_lists, output_file_lists


def process(dtype):
    golden_file_lists, output_file_lists = get_file_lists(dtype)
    return compare_data(golden_file_lists, output_file_lists, dtype)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python compare_data.py <dtype>")
        sys.exit(1)
    try:
        sys.exit(0 if process(sys.argv[1]) else 1)
    except (OSError, ValueError) as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
