#!/usr/bin/env python3
# -*- coding: utf-8 -*-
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
from pathlib import Path
import numpy as np

np.random.seed(0)


def _clean_bin_files():
    for bin_file in Path(".").glob("*.bin"):
        if bin_file.is_file():
            bin_file.unlink()


def _resolve_dtype(dtype_name):
    if dtype_name == "fp32":
        return np.float32
    if dtype_name == "fp16":
        return np.float16
    if dtype_name == "bf16":
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    raise ValueError(f"Unsupported dtype: {dtype_name!r}")


def gen_input_data(dtype, batchSize, targetNum):
    batchSize = int(batchSize)
    targetNum = int(targetNum)
    if batchSize <= 0 or targetNum <= 0:
        raise ValueError(
            f"batchSize and targetNum must be positive, got ({batchSize}, {targetNum})"
        )
    dtype = _resolve_dtype(dtype)
    input = np.random.uniform(0, 1, [batchSize, targetNum]).astype(dtype)
    target = np.ones(
        [
            batchSize,
        ],
        dtype=np.int64,
    )
    weight = np.random.uniform(0.9, 0.9999, targetNum).astype(np.float32)
    return input, target, weight


def gen_golden_data(dtype, batchSize, targetNum):
    input, target, weight = gen_input_data(dtype, batchSize, targetNum)
    _clean_bin_files()
    input.tofile("input.bin")
    target.tofile("target.bin")
    weight.tofile("weight.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage: python gen_data.py <dtype> <batchSize> <targetNum>", file=sys.stderr
        )
        sys.exit(1)
    gen_golden_data(sys.argv[1], sys.argv[2], sys.argv[3])
