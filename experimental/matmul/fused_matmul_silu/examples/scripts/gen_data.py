#!/usr/bin/env python3
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

from pathlib import Path

import numpy as np


M = 2
K = 256
N = 4096


def to_bf16_bits(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype=np.float32)
    bits = data.view(np.uint32)
    rounding = np.uint32(0x7FFF) + ((bits >> 16) & 1)
    return ((bits + rounding) >> 16).astype(np.uint16)


def from_bf16_bits(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    input_dir = root / "input"
    output_dir = root / "output"
    input_dir.mkdir(exist_ok=True)
    output_dir.mkdir(exist_ok=True)

    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 0.1, size=(M, K)).astype(np.float32)
    weight = rng.normal(0.0, 0.1, size=(N, K)).astype(np.float32)
    bias = rng.normal(0.0, 0.1, size=(N,)).astype(np.float32)

    x_bf16 = to_bf16_bits(x)
    weight_bf16 = to_bf16_bits(weight)
    bias_bf16 = to_bf16_bits(bias)

    x_bf16.tofile(input_dir / "x.bin")
    weight_bf16.tofile(input_dir / "weight.bin")
    bias_bf16.tofile(input_dir / "bias.bin")

    linear = from_bf16_bits(x_bf16) @ from_bf16_bits(weight_bf16).T + from_bf16_bits(
        bias_bf16
    )
    golden = linear / (1.0 + np.exp(-linear))
    to_bf16_bits(golden).tofile(output_dir / "golden.bin")
    print(f"generated shape M={M}, K={K}, N={N}")


if __name__ == "__main__":
    main()
