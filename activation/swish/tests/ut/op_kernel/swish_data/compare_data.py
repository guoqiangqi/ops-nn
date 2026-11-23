#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import math
import os
import struct
import sys


def read_float32(path):
    with open(path, "rb") as data_file:
        data = data_file.read()
    if not data or len(data) % struct.calcsize("f") != 0:
        raise ValueError(f"invalid float32 data size: {path}")
    return struct.unpack(f"{len(data) // struct.calcsize('f')}f", data)


def main():
    current_dir = os.path.dirname(os.path.realpath(__file__))
    golden_path = os.path.join(current_dir, "golden.bin")
    output_path = os.path.join(current_dir, "output.bin")
    if not os.path.isfile(golden_path) or not os.path.isfile(output_path):
        print("golden.bin or output.bin is missing")
        return 1

    try:
        golden = read_float32(golden_path)
        output = read_float32(output_path)
    except (OSError, ValueError) as error:
        print(error)
        return 1
    if len(golden) != len(output):
        print(f"size mismatch: output={len(output)}, golden={len(golden)}")
        return 1

    rtol = 1e-4
    atol = 1e-5
    mismatches = [
        index
        for index, (actual, expected) in enumerate(zip(output, golden))
        if not (
            actual == expected
            or (math.isnan(actual) and math.isnan(expected))
            or math.isclose(actual, expected, rel_tol=rtol, abs_tol=atol)
        )
    ]
    if mismatches:
        index = mismatches[0]
        print(
            f"mismatch_count={len(mismatches)}; first mismatch at {index}: "
            f"output={output[index]}, golden={golden[index]}"
        )
        return 1

    print("COMPARE DATA PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
