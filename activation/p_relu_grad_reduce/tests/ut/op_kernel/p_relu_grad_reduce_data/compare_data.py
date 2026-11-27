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
import struct
import sys
from pathlib import Path


def read_float32_scalar(path):
    file_path = Path(path)
    if not file_path.is_file():
        raise ValueError(f"{path} is missing")

    data = file_path.read_bytes()
    if len(data) != 4:
        raise ValueError(f"{path} must contain exactly one float32 value")
    return struct.unpack("<f", data)[0]


def main():
    try:
        output = read_float32_scalar("output_da.bin")
        golden = read_float32_scalar("golden_da.bin")
    except (OSError, ValueError) as error:
        print(error)
        return 1

    if not math.isclose(output, golden, rel_tol=1e-4, abs_tol=1e-5):
        print(f"output_da mismatch: output={output}, golden={golden}")
        return 1

    print("PReluGradReduce output matches golden data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
