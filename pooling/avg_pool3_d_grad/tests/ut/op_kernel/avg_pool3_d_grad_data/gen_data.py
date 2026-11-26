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
import torch


GENERATED_FILES = ("grads.bin", "golden.bin", "orig-input-shape.bin")
SUPPORTED_DTYPES = {"float16", "float32"}


def parse_positive_int(value, name):
    value_str = str(value).strip()
    if not value_str.isdecimal() or int(value_str) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value_str)


def validate_inputs(d, h, w, nc, dtype, k):
    if dtype not in SUPPORTED_DTYPES:
        raise ValueError(f"unsupported dtype: {dtype}")
    return (
        parse_positive_int(d, "d"),
        parse_positive_int(h, "h"),
        parse_positive_int(w, "w"),
        parse_positive_int(nc, "nc"),
        dtype,
        parse_positive_int(k, "k"),
    )


def clean_generated_data_files(directory=Path(".")):
    for name in GENERATED_FILES:
        path = directory / name
        if path.is_file():
            path.unlink()


def gen_data_and_golden(d, h, w, nc, dtype, k):
    d, h, w, nc, dtype, k = validate_inputs(d, h, w, nc, dtype, k)
    grads_data = np.random.uniform(-2, 2, [d, h, w, nc]).astype(dtype)
    grads_tensor = torch.from_numpy(grads_data.astype("float32"))
    grads_tensor = grads_tensor.permute(3, 0, 1, 2)
    grads_tensor = grads_tensor.reshape(
        1,
        grads_tensor.shape[0],
        grads_tensor.shape[1],
        grads_tensor.shape[2],
        grads_tensor.shape[3],
    )

    input_d = d * k
    input_h = h * k
    input_w = w * k
    input_tensor = torch.ones(1, nc, input_d, input_h, input_w, requires_grad=True).to(
        torch.float32
    )

    orig_input_shape = torch.tensor(
        [1, nc, input_d, input_h, input_w], dtype=torch.int32
    )

    m = torch.nn.AvgPool3d(k)
    output = m(input_tensor)
    output.backward(grads_tensor)

    golden_tensor = input_tensor.grad  # NCDHW
    golden_tensor = golden_tensor.reshape(
        golden_tensor.shape[1],
        golden_tensor.shape[2],
        golden_tensor.shape[3],
        golden_tensor.shape[4],
    )
    golden_tensor = golden_tensor.permute(1, 2, 3, 0)
    golden_data = golden_tensor.numpy()
    orig_input_shape_data = orig_input_shape.numpy()

    grads_data.tofile("./grads.bin")
    golden_data.tofile("./golden.bin")
    orig_input_shape_data.tofile("./orig-input-shape.bin")


def main():
    if len(sys.argv) != 7:
        print("Usage: gen_data.py <d> <h> <w> <nc> <dtype> <k>", file=sys.stderr)
        return 2

    args = sys.argv[1:]
    try:
        validate_inputs(*args)
        clean_generated_data_files()
        gen_data_and_golden(*args)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
