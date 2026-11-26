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
import numpy as np

np.random.seed(0)


def resolve_dtype(dtype_name):
    if dtype_name == "fp32":
        return np.float32
    if dtype_name == "fp16":
        return np.float16
    if dtype_name == "bf16":
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    raise ValueError(f"Unsupported dtype: {dtype_name}. Use fp32, fp16, or bf16.")


def gen_input_data(dtype_name, batch_size, target_num):
    try:
        batch_size = int(batch_size)
        target_num = int(target_num)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "batch size and target count must be positive integers"
        ) from error
    if batch_size <= 0 or target_num <= 0:
        raise ValueError("batch size and target count must be positive integers")

    dtype = resolve_dtype(dtype_name)
    input_data = np.random.uniform(0, 1, [batch_size, target_num]).astype(dtype)
    target = np.ones([batch_size], dtype=np.int64)
    weight = np.random.uniform(0.9, 0.9999, target_num).astype(np.float32)
    return input_data, target, weight


def gen_golden_data(dtype_name, batch_size, target_num):
    input_data, target, weight = gen_input_data(dtype_name, batch_size, target_num)
    input_data.tofile("input.bin")
    target.tofile("target.bin")
    weight.tofile("weight.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(
            "Usage: gen_data.py <fp32|fp16|bf16> <batch_size> <target_num>",
            file=sys.stderr,
        )
        sys.exit(1)
    try:
        gen_golden_data(sys.argv[1], sys.argv[2], sys.argv[3])
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
