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
import os


GENERATED_DATA_FILES = ("shape_a.bin", "shape_b.bin", "shape_output.bin")


def gen_matmul_v3_data(B, M, K, N):
    import numpy as np

    shape_a = np.random.uniform(-1, 1, [int(B), int(M), int(K)]).astype(np.float16)
    shape_b = np.random.uniform(-1, 1, [int(B), int(K), int(N)]).astype(np.float16)
    shape_output = np.random.uniform(-1, 1, [int(B), int(M), int(N)]).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_output.bin")


def gen_ppmatmul_data(B, M, K, N):
    import numpy as np

    shape_a = np.random.uniform(-1, 1, [int(M), int(B), int(K)]).astype(np.float16)
    shape_b = np.random.uniform(-1, 1, [int(B), int(N), int(K)]).astype(np.float16)
    shape_output = np.random.uniform(-1, 1, [int(M), int(B), int(N)]).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_output.bin")


def cleanup_previous_outputs():
    for filename in GENERATED_DATA_FILES:
        try:
            os.remove(filename)
        except FileNotFoundError:
            pass


def main(args=None):
    if args is None:
        args = sys.argv[1:]
    if len(args) != 5:
        print("Expected B, M, K, N and Mode")
        return 1

    try:
        B, M, K, N, mode = (int(value) for value in args)
    except ValueError as exc:
        print(f"Invalid numeric argument: {exc}")
        return 1

    if min(B, M, K, N) <= 0:
        print("B, M, K and N must be positive")
        return 1
    if mode not in (0, 1):
        print(f"Unsupported Mode: {mode}")
        return 1

    cleanup_previous_outputs()
    if mode == 0:
        gen_matmul_v3_data(B, M, K, N)
    else:
        gen_ppmatmul_data(B, M, K, N)
    return 0


if __name__ == "__main__":
    sys.exit(main())
