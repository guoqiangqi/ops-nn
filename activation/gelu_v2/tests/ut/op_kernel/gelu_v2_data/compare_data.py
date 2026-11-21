#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys

import numpy as np


def compare_data():
    try:
        output = np.fromfile("output.bin", dtype=np.float32)
        golden = np.fromfile("golden.bin", dtype=np.float32)
    except OSError as exc:
        print(f"Failed to read comparison data: {exc}")
        return False

    if output.size == 0 or golden.size == 0:
        print("Output and golden files must not be empty.")
        return False
    if output.size != golden.size:
        print(f"Output size {output.size} does not match golden size {golden.size}.")
        return False

    diff_indices = np.flatnonzero(
        ~np.isclose(output, golden, rtol=1e-4, atol=1e-4, equal_nan=True)
    )
    if diff_indices.size:
        print("Output does not match golden.")
        for index in diff_indices[:5]:
            print(f"index: {index}, output: {output[index]}, golden: {golden[index]}")
        return False

    print("Output matches golden.")
    return True


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] != "float32":
        print("Usage: python compare_data.py float32")
        sys.exit(1)
    sys.exit(0 if compare_data() else 1)
