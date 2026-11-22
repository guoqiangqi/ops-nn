#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""Compare the ReLU kernel output with its generated golden data."""

from pathlib import Path
import struct
import sys

EXPECTED_ELEMENT_COUNT = 256


def main():
    if len(sys.argv) != 2 or sys.argv[1] != "float32":
        print("Usage: python3 compare_data.py float32", file=sys.stderr)
        return 2

    data_dir = Path(__file__).resolve().parent
    golden_path = data_dir / "golden.bin"
    output_path = data_dir / "output.bin"
    expected_size = EXPECTED_ELEMENT_COUNT * struct.calcsize("<f")

    for file_path in (golden_path, output_path):
        if not file_path.is_file():
            print(f"Missing comparison file: {file_path}", file=sys.stderr)
            return 1
        actual_size = file_path.stat().st_size
        if actual_size != expected_size:
            print(
                f"Unexpected file size for {file_path}: {actual_size} bytes; "
                f"expected {expected_size} bytes",
                file=sys.stderr,
            )
            return 1

    try:
        with golden_path.open("rb") as golden_file:
            golden = struct.unpack(f"<{EXPECTED_ELEMENT_COUNT}f", golden_file.read())
        with output_path.open("rb") as output_file:
            output = struct.unpack(f"<{EXPECTED_ELEMENT_COUNT}f", output_file.read())
    except OSError as error:
        print(f"Unable to read comparison data: {error}", file=sys.stderr)
        return 1

    mismatch_indices = [index for index, (actual, expected) in enumerate(zip(output, golden)) if actual != expected]
    if mismatch_indices:
        print(
            f"ReLU output differs from golden at {len(mismatch_indices)} element(s); "
            f"first mismatches: {mismatch_indices[:5]}",
            file=sys.stderr,
        )
        return 1

    print("ReLU output matches golden data")
    return 0


if __name__ == "__main__":
    sys.exit(main())
