#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import re
import sys
from pathlib import Path

import numpy as np

TAIL_MARKER = -999.0


def parse_str_to_shape_list(shape_str):
    normalized = shape_str.strip()
    if normalized.startswith("{{") and normalized.endswith("}}"):
        normalized = normalized[1:-1]

    matches = list(re.finditer(r"\{([^{}]*)\}", normalized))
    if not matches:
        raise ValueError("shape_str must contain at least one shape")

    shape_list = []
    previous_end = 0
    for match in matches:
        separator = normalized[previous_end : match.start()]
        if shape_list and not re.fullmatch(r"\s*,\s*", separator):
            raise ValueError("shapes must be separated by commas")
        if not shape_list and separator and not separator.isspace():
            raise ValueError("shape_str contains invalid text before the first shape")

        dimensions = match.group(1)
        if not re.fullmatch(r"\s*\d+\s*(?:,\s*\d+\s*)*", dimensions):
            raise ValueError(
                "each shape must contain comma-separated positive dimensions"
            )
        shape = [int(value.strip()) for value in dimensions.split(",")]
        if any(dimension <= 0 for dimension in shape):
            raise ValueError("shape dimensions must be positive")
        shape_list.append(shape)
        previous_end = match.end()

    if normalized[previous_end:].strip():
        raise ValueError("shape_str contains invalid text after the last shape")
    return shape_list


def gen_data_and_golden(
    shape_str, scale_value=2.0, d_type="float32", out_shape_str=None
):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
    }
    shape_list = parse_str_to_shape_list(shape_str)
    out_shape_list = (
        parse_str_to_shape_list(out_shape_str) if out_shape_str is not None else None
    )

    if not np.isfinite(scale_value):
        raise ValueError("scale_value must be finite")
    if out_shape_list is not None:
        if len(out_shape_list) != len(shape_list):
            raise ValueError("out_shape_str must define one shape per input shape")
        for shape, out_shape in zip(shape_list, out_shape_list):
            if np.prod(out_shape) < np.prod(shape):
                raise ValueError("each output shape must hold all input elements")

    if d_type == "bfloat16_t":
        import tensorflow as tf

        np_type = tf.bfloat16.as_numpy_dtype
    elif d_type in d_type_dict:
        np_type = d_type_dict[d_type]
    else:
        raise ValueError(f"unsupported data type: {d_type}")

    for generated_file in Path(".").glob("*_t_foreach_addcmul*.bin"):
        if generated_file.is_file():
            generated_file.unlink()

    if d_type == "bfloat16_t":
        scalars = np.array([scale_value for i in range(len(shape_list))]).astype(
            np.float32
        )
    else:
        scalars = np.array([scale_value for i in range(len(shape_list))]).astype(
            np_type
        )
    for index, shape in enumerate(shape_list):
        tmp_input = np.ones(shape) * 10
        tmp_input = tmp_input.astype(np_type)
        tmp_tensor1 = np.ones(shape) * 10
        tmp_tensor1 = tmp_tensor1.astype(np_type)
        tmp_tensor2 = np.ones(shape) * 10
        tmp_tensor2 = tmp_tensor2.astype(np_type)
        tmp_golden = np.ones(shape) * 10
        tmp_golden = tmp_golden.astype(np_type)

        for i in range(len(tmp_golden)):
            tmp_golden[i] = (
                tmp_input[i] + tmp_tensor1[i] * tmp_tensor2[i] * scalars[index]
            )

        if out_shape_list is not None:
            # out 元素数大于 x1 的场景：golden 覆盖 out 全长（前 x1 numel 为计算值，尾部为标记值），
            # 另生成 outinit 文件（全长标记值）作为 out 的初始内存——kernel 只应写前 x1 numel 个元素
            out_numel = int(np.prod(out_shape_list[index]))
            x_numel = int(np.prod(shape))
            tmp_out_init = np.full((out_numel,), TAIL_MARKER, dtype=np_type)
            tmp_golden = np.full((out_numel,), TAIL_MARKER, dtype=np_type)
            # 用 flat 索引逐元素取值，兼容输入为多维 shape（如 {4,6}）的场景
            tmp_input_flat = tmp_input.flatten()
            tmp_tensor1_flat = tmp_tensor1.flatten()
            tmp_tensor2_flat = tmp_tensor2.flatten()
            for i in range(x_numel):
                tmp_golden[i] = (
                    tmp_input_flat[i]
                    + tmp_tensor1_flat[i] * tmp_tensor2_flat[i] * scalars[index]
                )

        tmp_golden = tmp_golden.astype(np_type)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_addcmul{index}.bin")
        tmp_tensor1.astype(np_type).tofile(
            f"{d_type}_tensor1_t_foreach_addcmul{index}.bin"
        )
        tmp_tensor2.astype(np_type).tofile(
            f"{d_type}_tensor2_t_foreach_addcmul{index}.bin"
        )
        tmp_golden.astype(np_type).tofile(
            f"{d_type}_golden_t_foreach_addcmul{index}.bin"
        )
        if out_shape_list is not None:
            tmp_out_init.astype(np_type).tofile(
                f"{d_type}_outinit_t_foreach_addcmul{index}.bin"
            )


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print("Param num must be 4 or 5 (with optional out_shape).")
        sys.exit(1)
    out_shape_str = sys.argv[4] if len(sys.argv) == 5 else None
    try:
        scale_value = float(sys.argv[2])
        gen_data_and_golden(sys.argv[1], scale_value, sys.argv[3], out_shape_str)
    except (ImportError, ValueError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
