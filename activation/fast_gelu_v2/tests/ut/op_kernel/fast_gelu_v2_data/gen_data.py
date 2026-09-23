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


def oracle(x):
    """Independent spec oracle with explicit exceptional-value semantics."""
    x = x.astype(np.float32)
    finite = np.isfinite(x)
    sign = np.empty_like(x)
    x_eps = x[finite] + np.float32(1.0e-12)
    sign[finite] = x_eps / np.abs(x_eps)
    clipped = np.minimum(np.float32(0.7071) * np.abs(x[finite]), np.float32(1.769))
    inner = np.float32(-0.1444) * np.square(clipped - np.float32(1.769)) + np.float32(
        0.5
    )
    result = np.empty_like(x)
    result[finite] = x[finite] * (sign[finite] * inner + np.float32(0.5))
    result[np.isposinf(x)] = np.float32(np.inf)
    result[np.isneginf(x) | np.isnan(x)] = np.float32(np.nan)
    return result


def float_to_bf16(values):
    raw = values.astype(np.float32).view(np.uint32)
    rounded = raw + np.uint32(0x7FFF) + ((raw >> 16) & np.uint32(1))
    return (rounded >> 16).astype(np.uint16)


def bf16_to_float(values):
    return (values.astype(np.uint32) << 16).view(np.float32)


def generate(name, dtype, count, scenario):
    rng = np.random.default_rng(20260917)
    x = rng.uniform(-8.0, 8.0, count).astype(np.float32)
    if scenario == "special":
        special = np.array(
            [np.nan, np.inf, -np.inf, 0.0, -0.0, 1.0e-30, -1.0e-30], dtype=np.float32
        )
        x[: special.size] = special

    if dtype == "float32":
        stored = x.astype(np.float32)
        golden = oracle(stored).astype(np.float32)
    elif dtype == "float16":
        stored = x.astype(np.float16)
        golden = oracle(stored.astype(np.float32)).astype(np.float16)
    elif dtype == "bfloat16":
        stored = float_to_bf16(x)
        golden = float_to_bf16(oracle(bf16_to_float(stored)))
    else:
        raise ValueError(f"unsupported dtype: {dtype}")

    stored.tofile(f"{name}_input.bin")
    golden.tofile(f"{name}_golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Usage: gen_data.py <name> <dtype> <count> <random|special>")
    generate(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
