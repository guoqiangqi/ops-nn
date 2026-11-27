#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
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

IGNORE_INDEX = -100


def parse_str_to_shape_list(shape_str):
    shape_text = shape_str.strip().strip("()").strip()
    try:
        shape_list = [int(x.strip()) for x in shape_text.split(",")]
    except ValueError as exc:
        raise ValueError(f"Invalid shape: {shape_str}") from exc
    if len(shape_list) != 2 or any(dim <= 0 for dim in shape_list):
        raise ValueError(f"Shape must contain two positive dimensions: {shape_str}")
    return np.array(shape_list)


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    try:
        np_type = d_type_dict[d_type]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {d_type}") from exc

    shape = parse_str_to_shape_list(shape_str)
    row_num = int(shape[0])
    class_num = int(shape[1])

    x = np.random.uniform(-2.0, 2.0, (row_num, class_num)).astype(np_type)
    target = np.random.randint(0, class_num, (row_num,)).astype(np.int32)

    # NLLLoss golden（无 weight，reduction=mean）：与算子内核保持一致的计算路径
    # loss_i = -x[i, target[i]]（ignore_index 的行不计入），mean = sum(loss_i) / valid_count
    picked = x[np.arange(row_num), target].astype(np.float32)
    valid = (target != IGNORE_INDEX).astype(np.float32)
    loss = -picked * valid
    total_weight = valid.sum()
    y = loss.sum() / total_weight if total_weight > 0 else np.float32(0.0)
    golden = np.array([y], dtype=np_type)

    generated_data = {
        f"{d_type}_input_x_nll_loss.bin": x.astype(np_type),
        "int32_input_target_nll_loss.bin": target.astype(np.int32),
        f"{d_type}_golden_y_nll_loss.bin": golden.astype(np_type),
    }
    stale_file_patterns = (
        "*_input_x_nll_loss.bin",
        "int32_input_target_nll_loss.bin",
        "*_golden_y_nll_loss.bin",
        "*_output_y_nll_loss.bin",
    )
    for pattern in stale_file_patterns:
        for old_file in Path(".").glob(pattern):
            old_file.unlink()

    for file_name, data in generated_data.items():
        data.tofile(file_name)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: gen_data.py <shape> <dtype>", file=sys.stderr)
        sys.exit(2)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[2])
    except ValueError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
