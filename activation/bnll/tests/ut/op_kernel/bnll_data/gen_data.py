#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT OF MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys

import numpy as np


def oracle(x):
    """Independent spec oracle: float64 stable formula y = max(x, 0) + log1p(exp(-|x|)).

    Exceptional values follow the spec semantics: NaN -> NaN, +Inf -> +Inf,
    -Inf -> +0, +/-0 -> log(2).
    """
    x64 = x.astype(np.float64)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        y = np.maximum(x64, np.float64(0.0)) + np.log1p(np.exp(-np.abs(x64)))
    return y


def generate(name, dtype, count, scenario):
    rng = np.random.default_rng(20260919)
    x = rng.uniform(-30.0, 30.0, count).astype(np.float32)
    if scenario == "special":
        special = np.array(
            [
                np.nan, np.inf, -np.inf, 0.0, -0.0,
                1.0, -1.0, 1.0e-3, -1.0e-3,
                100.0, -100.0, 1024.0, -1024.0,
                65504.0, -65504.0, 1.0e-30, -1.0e-30,
            ],
            dtype=np.float32,
        )
        x[:special.size] = special
        if count > special.size:
            x[special.size:] = rng.uniform(-2.0, 2.0, count - special.size).astype(np.float32)
    elif scenario == "special_mock":
        # CPU mock (TmSim) 的 fp32->fp16 Cast 会把 Inf/NaN 饱和为 65504/0，与真机
        # （真机保留 Inf/NaN，已由 TTK bnll_fp16_special_values 在 NPU 上验证）不一致。
        # 因此 mock 侧 fp16 特殊值集合剔除 NaN/+Inf，其余语义（-Inf->+0、±0->log2、
        # 有限极值）与真机一致。
        special = np.array(
            [
                -np.inf, 0.0, -0.0,
                1.0, -1.0, 1.0e-3, -1.0e-3,
                100.0, -100.0, 1024.0, -1024.0,
                65504.0, -65504.0, 1.0e-30, -1.0e-30,
            ],
            dtype=np.float32,
        )
        x[:special.size] = special
        if count > special.size:
            x[special.size:] = rng.uniform(-2.0, 2.0, count - special.size).astype(np.float32)

    if dtype == "float32":
        stored = x.astype(np.float32)
        golden = oracle(stored).astype(np.float32)
    elif dtype == "float16":
        stored = x.astype(np.float16)
        golden = oracle(stored).astype(np.float16)
    else:
        raise ValueError(f"unsupported dtype: {dtype}")

    stored.tofile(f"{name}_input.bin")
    golden.tofile(f"{name}_golden.bin")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit("Usage: gen_data.py <name> <dtype> <count> <random|special>")
    generate(sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4])
