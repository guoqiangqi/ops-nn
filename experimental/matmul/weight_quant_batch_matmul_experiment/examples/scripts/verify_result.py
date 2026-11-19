#!/usr/bin/python3
# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import sys

import numpy as np

relative_tol = 1e-6
absolute_tol = 1e-9
error_tol = 1e-3


def verify_result(output, golden):
    output = np.fromfile(output, dtype=np.float16).astype(np.float32).reshape(-1)
    golden = np.fromfile(golden, dtype=np.float16).astype(np.float32).reshape(-1)
    if output.size != golden.size or golden.size == 0:
        raise ValueError(
            "output and golden must have the same nonzero number of elements"
        )

    different_element_results = np.isclose(
        output, golden, rtol=relative_tol, atol=absolute_tol, equal_nan=True
    )
    different_element_indexes = np.flatnonzero(~different_element_results)
    actual = output[different_element_indexes].astype(np.float64)
    expected = golden[different_element_indexes].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        relative_differences = np.abs(actual - expected) / np.abs(expected)
    # Unequal non-finite values must count as failures; equal NaNs are filtered above.
    relative_differences[~np.isfinite(actual) | ~np.isfinite(expected)] = np.inf
    out_tolerance_num = np.count_nonzero(relative_differences > error_tol)

    for real_index, rdiff in zip(
        different_element_indexes[:100], relative_differences[:100]
    ):
        print(
            f"data index: {real_index:06d}, expected: {golden[real_index]:.9f}, "
            f"actual: {output[real_index]:.9f}, rdiff: {rdiff:.6f}"
        )
    error_ratio = float(out_tolerance_num) / golden.size
    print(f"error ratio: {error_ratio:.4f}, tolerance: {error_tol:.4f}")
    return error_ratio <= error_tol


if __name__ == "__main__":
    try:
        res = verify_result(sys.argv[1], sys.argv[2])
        if not res:
            raise ValueError("[ERROR] result error")
        else:
            print("test pass")
    except Exception as e:  # noqa: BLE001
        print(e)
        sys.exit(1)
