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

import sys
from pathlib import Path

import numpy as np


def main():
    output_path = Path("output.bin")
    golden_path = Path("golden.bin")
    if not output_path.is_file() or not golden_path.is_file():
        print("output.bin or golden.bin is missing")
        return 1

    output = np.fromfile(output_path, dtype=np.float32)
    golden = np.fromfile(golden_path, dtype=np.float32)
    if output.size == 0:
        print("output.bin and golden.bin must not be empty")
        return 1
    if output.size != golden.size:
        print(f"output size {output.size} does not match golden size {golden.size}")
        return 1

    matches = np.isclose(output, golden, rtol=1e-4, atol=1e-5, equal_nan=False)
    if not np.all(matches):
        for index in np.flatnonzero(~matches)[:5]:
            print(f"index {index}: output={output[index]}, golden={golden[index]}")
        return 1

    print("MishGrad output matches golden data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
