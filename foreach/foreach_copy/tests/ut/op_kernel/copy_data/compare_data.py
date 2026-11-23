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
from pathlib import Path

curr_dir = Path(__file__).resolve().parent


def compare_data(golden_file_lists, output_file_lists, d_type, expected_count=None):
    # Copy must preserve every input bit, including NaN payloads and signed zero.
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        return False
    if expected_count is not None and len(golden_file_lists) != expected_count:
        return False
    for gold, out in zip(golden_file_lists, output_file_lists):
        gold, out = Path(gold), Path(out)
        if gold.name.replace("_golden_", "_output_") != out.name:
            return False
        golden, output = gold.read_bytes(), out.read_bytes()
        if not golden or golden != output:
            print(f"FAILED: {out.name}")
            return False
    print("PASSED!")
    return True


def get_file_lists(dtype):
    return (sorted(curr_dir.glob(dtype + "_golden_t_foreach_copy_*.bin")),
            sorted(curr_dir.glob(dtype + "_output_t_foreach_copy_*.bin")))


def process(d_type, expected_count):
    return compare_data(*get_file_lists(d_type), d_type, expected_count)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(2)
    sys.exit(0 if process(sys.argv[1], int(sys.argv[2])) else 1)
