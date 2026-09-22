#!/usr/bin/env python3
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import sys

import numpy as np


def fp32_to_bf16(values):
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    rounded = bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (rounded >> np.uint32(16)).astype(np.uint16)


def bf16_to_fp32(values):
    return (
        np.asarray(values, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    ).view(np.float32)


def make_input(name, count, alpha):
    base = np.linspace(-6.0, 6.0, count, dtype=np.float32)
    if "special" in name:
        values = np.array(
            [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0, -1.0, 1e-8, -1e-8],
            dtype=np.float32,
        )
        base = np.resize(values, count).astype(np.float32)
    elif "inner_guard" in name:
        base = np.resize(
            np.array([-1e-8 * alpha, 0.0, 1e-8 * alpha], dtype=np.float32), count
        )
    elif "outer_guard" in name:
        base = np.linspace(-100.0, 100.0, count, dtype=np.float32)
    return base


def main(name, dtype, count_text, alpha_text):
    count = int(count_text)
    alpha = np.float32(alpha_text)
    source = make_input(name, count, alpha)
    if dtype == "float16":
        input_data = source.astype(np.float16)
        compute_input = input_data.astype(np.float32)
    elif dtype == "bfloat16":
        input_data = fp32_to_bf16(source)
        compute_input = bf16_to_fp32(input_data)
    elif dtype == "float32":
        input_data = source.astype(np.float32)
        compute_input = input_data
    else:
        raise ValueError(f"unsupported dtype: {dtype}")

    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        golden_fp32 = np.maximum(np.float32(0.0), compute_input) + np.minimum(
            np.float32(0.0), alpha * np.expm1(compute_input / alpha)
        )
    if dtype == "float16":
        golden = golden_fp32.astype(np.float16)
    elif dtype == "bfloat16":
        golden = fp32_to_bf16(golden_fp32)
    else:
        golden = golden_fp32.astype(np.float32)

    input_data.tofile(f"{name}_input.bin")
    golden.tofile(f"{name}_golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("usage: gen_data.py <name> <dtype> <count> <alpha>")
    main(*sys.argv[1:])
