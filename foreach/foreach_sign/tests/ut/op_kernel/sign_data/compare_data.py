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
import filecmp
import glob
import os
import sys

curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file_lists, output_file_lists):
    expected = [
        os.path.join(
            curr_dir, os.path.basename(gold).replace("_golden_t_", "_output_t_", 1)
        )
        for gold in golden_file_lists
    ]
    if not golden_file_lists or set(expected) != set(output_file_lists):
        print("FAILED: expected matching golden and output files")
        return False
    data_same = True
    for gold, out in zip(golden_file_lists, expected):
        if os.path.getsize(gold) == 0 or not filecmp.cmp(gold, out, shallow=False):
            print(f"FAILED: {os.path.basename(out)}")
            data_same = False
        else:
            print(f"PASSED: {os.path.basename(out)}")
    return data_same


def get_file_lists():
    golden_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, "*_golden_t_foreach_sign_*.bin"))
    )
    output_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, "*_output_t_foreach_sign_*.bin"))
    )
    return golden_file_lists, output_file_lists


def process():
    golden_file_lists, output_file_lists = get_file_lists()
    return compare_data(golden_file_lists, output_file_lists)


if __name__ == "__main__":
    try:
        sys.exit(0 if process() else 1)
    except OSError as exc:
        print(f"FAILED: {exc}")
        sys.exit(1)
