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
import numpy as np

def gen_matmul_v3_data(B, M, K, N):
    shape_a = np.random.uniform(-1 , 1, [int(B), int(M), int(K)]).astype(np.float16)
    shape_b = np.random.uniform(-1 , 1, [int(B), int(K), int(N)]).astype(np.float16)
    shape_output = np.random.uniform(-1 , 1, [int(B), int(M), int(N)]).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_output.bin")

def gen_ppmatmul_data(B, M, K, N):
    shape_a = np.random.uniform(-1 , 1, [int(M), int(B), int(K)]).astype(np.float16)
    shape_b = np.random.uniform(-1 , 1, [int(B), int(N), int(K)]).astype(np.float16)
    shape_output = np.random.uniform(-1 , 1, [int(M), int(B), int(N)]).astype(np.float16)

    shape_a.tofile("shape_a.bin")
    shape_b.tofile("shape_b.bin")
    shape_output.tofile("shape_output.bin")

GENERATED_FILES = ("shape_a.bin", "shape_b.bin", "shape_output.bin")


def parse_args(argv):
    if len(argv) != 5:
        print("Usage: gen_data.py <B> <M> <K> <N> <Mode>", file=sys.stderr)
        sys.exit(1)
    try:
        B, M, K, N, mode = [int(p) for p in argv]
    except ValueError:
        print("All arguments must be integers.", file=sys.stderr)
        sys.exit(1)
    if mode not in (0, 1):
        print("Mode should be 0 (transpose_batch_mat_mul) or 1 (ppmatmul).", file=sys.stderr)
        sys.exit(1)
    return B, M, K, N, mode


def clean_generated_files():
    # 只删除本脚本生成的数据文件，避免误删工作目录中的其他 .bin
    for name in GENERATED_FILES:
        if os.path.exists(name):
            os.remove(name)


if __name__ == "__main__":
    B, M, K, N, Mode = parse_args(sys.argv[1:])
    clean_generated_files()
    if Mode == 0:
        gen_matmul_v3_data(B, M, K, N)
    else:
        gen_ppmatmul_data(B, M, K, N)