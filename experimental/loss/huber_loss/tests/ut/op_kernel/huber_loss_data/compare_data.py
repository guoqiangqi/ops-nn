# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
from pathlib import Path

import numpy as np


REDUCTIONS = {"none": 0, "mean": 1, "sum": 2, "0": 0, "1": 1, "2": 2}
DEFAULT_ACCURACY = {
    "float32": (1e-4, 1e-4),
    "float16": (1e-3, 1e-3),
    "bfloat16": (4e-3, 4e-3),
}


def read_tensor(path, dtype):
    if dtype == "bfloat16":
        values = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
        return values.view(np.float32)
    return np.fromfile(path, dtype=dtype).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description="Compare HuberLoss output with golden data."
    )
    parser.add_argument("dtype", choices=("float16", "float32", "bfloat16"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--golden", type=Path)
    parser.add_argument(
        "--reduction",
        choices=tuple(REDUCTIONS),
        default="mean",
        help="Reduction name or API value: none/0, mean/1, sum/2",
    )
    args = parser.parse_args()
    golden_path = args.golden
    if golden_path is None:
        golden_path = (
            Path(__file__).resolve().parent / f"{args.dtype}_golden_huber_loss.bin"
        )

    output = read_tensor(args.output, args.dtype)
    golden = read_tensor(golden_path, args.dtype)
    if REDUCTIONS[args.reduction] != 0 and golden.size != 1:
        print(
            f"FAILED: reduced golden output must be scalar, got {golden.size} elements"
        )
        return 1
    if REDUCTIONS[args.reduction] != 0 and output.size != 1:
        print(
            f"FAILED: reduced device output must be scalar, got {output.size} elements"
        )
        return 1
    tolerance, allowed_error_ratio = DEFAULT_ACCURACY[args.dtype]
    if output.shape != golden.shape:
        print(f"FAILED: output size {output.size} != golden size {golden.size}")
        return 1
    difference = np.abs(output - golden)
    denominator = np.maximum(np.abs(output), np.abs(golden)) + 1e-9
    valid = np.where(
        np.abs(golden) >= 1,
        difference / denominator <= tolerance,
        difference <= tolerance,
    )
    valid |= np.isnan(output) & np.isnan(golden)
    valid |= np.isinf(output) & (output == golden)
    mismatches = np.flatnonzero(~valid)
    mismatch_ratio = mismatches.size / max(1, golden.size)
    if mismatch_ratio <= allowed_error_ratio:
        print(f"PASSED: mismatch ratio {mismatch_ratio:.6f}")
        return 0
    print(f"FAILED: {mismatches.size} mismatches, ratio={mismatch_ratio:.6f}")
    for index in mismatches[:10]:
        print(f"index={index}, output={output[index]}, golden={golden[index]}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
