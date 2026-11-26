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
import os
import sys


GENERATED_FILE_SUFFIXES = (
    "_input_x_flat_quant.bin",
    "_input_kronecker_p1_flat_quant.bin",
    "_input_kronecker_p2_flat_quant.bin",
    "_input_group_list_flat_quant.bin",
    "_golden_quant_scale_flat_quant.bin",
)


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip()
    if not (shape_str.startswith("(") and shape_str.endswith(")")):
        raise ValueError(f"Invalid shape: {shape_str}")
    shape_list = [int(x.strip()) for x in shape_str[1:-1].split(",")]
    if not shape_list or any(size <= 0 for size in shape_list):
        raise ValueError(f"Shape dimensions must be positive: {shape_str}")
    return shape_list, shape_list


def do_golden(x, kronecker_p1, kronecker_p2):
    import torch

    x1 = x @ kronecker_p2
    x2 = kronecker_p1 @ x1
    x2 = x2.flatten(-2, -1)
    quant_scale = x2.max(dim=-1, keepdim=True)[0].to(dtype=torch.float) / 7
    return quant_scale


def gen_data_and_golden(
    x_shape_str,
    kronecker_p1_shape_str,
    kronecker_p2_shape_str,
    group_list_shape_str,
    d_type="float16",
):
    import numpy as np
    import torch

    d_type_dict = {
        "float16": np.float16,
    }
    torch_type_dict = {
        "float16": torch.float16,
    }
    np_type = d_type_dict[d_type]
    torch_type = torch_type_dict[d_type]

    x_shape, _ = parse_str_to_shape_list(x_shape_str)
    kronecker_p1_shape, _ = parse_str_to_shape_list(kronecker_p1_shape_str)
    kronecker_p2_shape, _ = parse_str_to_shape_list(kronecker_p2_shape_str)

    tem_x = np.random.random(np.prod(x_shape)).reshape(x_shape).astype(np_type)
    tem_kronecker_p1 = (
        np.random.random(np.prod(kronecker_p1_shape))
        .reshape(kronecker_p1_shape)
        .astype(np_type)
    )
    tem_kronecker_p2 = (
        np.random.random(np.prod(kronecker_p2_shape))
        .reshape(kronecker_p2_shape)
        .astype(np_type)
    )
    tem_group_list = np.array([1], dtype=np.int64)

    x_tensor = torch.tensor(tem_x, dtype=torch_type)
    kronecker_p1_tensor = torch.tensor(tem_kronecker_p1, dtype=torch_type)
    kronecker_p2_tensor = torch.tensor(tem_kronecker_p2, dtype=torch_type)
    group_list = (
        None
        if group_list_shape_str == "(0)"
        else torch.tensor(tem_group_list, dtype=torch.int64)
    )

    quant_scale = do_golden(
        x_tensor.to(torch.float),
        kronecker_p1_tensor.to(torch.float),
        kronecker_p2_tensor.to(torch.float),
    )

    tmp_quant_scale_golden = np.array(quant_scale.cpu()).astype(np.float32)

    tem_x.astype(np_type).tofile(f"{d_type}_input_x_flat_quant.bin")
    tem_kronecker_p1.tofile(f"{d_type}_input_kronecker_p1_flat_quant.bin")
    tem_kronecker_p2.tofile(f"{d_type}_input_kronecker_p2_flat_quant.bin")
    if group_list is not None:
        tem_group_list.tofile(f"{d_type}_input_group_list_flat_quant.bin")

    tmp_quant_scale_golden.tofile(f"{d_type}_golden_quant_scale_flat_quant.bin")


def cleanup_previous_outputs(d_type):
    for suffix in GENERATED_FILE_SUFFIXES:
        try:
            os.remove(f"{d_type}{suffix}")
        except FileNotFoundError:
            pass


def main(args=None):
    if args is None:
        args = sys.argv[1:]
    if len(args) != 5:
        print("Param num must be 5, actually is ", len(args))
        return 1

    x_shape_str, p1_shape_str, p2_shape_str, group_list_shape_str, d_type = args
    if d_type != "float16":
        print(f"Unsupported dtype: {d_type}")
        return 1

    try:
        for shape_str in (x_shape_str, p1_shape_str, p2_shape_str):
            parse_str_to_shape_list(shape_str)
        if group_list_shape_str != "(0)":
            parse_str_to_shape_list(group_list_shape_str)
    except ValueError as exc:
        print(f"Invalid input: {exc}")
        return 1

    cleanup_previous_outputs(d_type)
    gen_data_and_golden(
        x_shape_str,
        p1_shape_str,
        p2_shape_str,
        group_list_shape_str,
        d_type,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
