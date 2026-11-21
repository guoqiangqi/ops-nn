#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import math
import struct
import sys
from pathlib import Path


def read_float32(path):
    data = Path(path).read_bytes()
    if len(data) % 4 != 0:
        raise ValueError(f"{path} size is not a multiple of float32 size")
    return struct.unpack(f"<{len(data) // 4}f", data)


def compare_files(golden_path, output_path):
    golden = read_float32(golden_path)
    output = read_float32(output_path)
    if not golden or not output:
        print(f"{golden_path} and {output_path} must not be empty")
        return False
    if len(golden) != len(output):
        print(
            f"size mismatch: {output_path}={len(output)}, "
            f"{golden_path}={len(golden)}"
        )
        return False

    rtol = 1e-4
    atol = 1e-5
    for index, (actual, expected) in enumerate(zip(output, golden)):
        if math.isnan(actual) and math.isnan(expected):
            continue
        if actual != expected and abs(actual - expected) > atol + rtol * abs(expected):
            print(
                f"mismatch in {output_path} at {index}: "
                f"output={actual}, golden={expected}"
            )
            return False
    return True


def main():
    files = (
        ("golden_dx.bin", "output_dx.bin"),
        ("golden_update.bin", "output_update.bin"),
    )
    passed = True
    for golden_path, output_path in files:
        passed = compare_files(golden_path, output_path) and passed
    if not passed:
        return 1
    print("COMPARE DATA PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
