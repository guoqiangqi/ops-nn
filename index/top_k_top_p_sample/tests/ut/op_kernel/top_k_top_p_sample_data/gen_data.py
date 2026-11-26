#!/usr/bin/env python3
# coding: utf-8
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import sys
import numpy as np


def resolve_dtype(data_type):
    if data_type == 0:
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    if data_type == 1:
        return np.float16
    raise ValueError(
        f"Unsupported data type: {data_type}. Use 0 for bfloat16 or 1 for float16."
    )


def parse_args(args):
    if len(args) != 9:
        raise ValueError("Expected 9 integer arguments.")
    try:
        values = [int(value) for value in args]
    except ValueError as error:
        raise ValueError("All arguments must be integers.") from error

    (
        batch,
        voc_size,
        logits_left,
        logits_right,
        top_k_left,
        top_k_right,
        top_p_left,
        top_p_right,
        data_type,
    ) = values
    if batch <= 0 or voc_size <= 0:
        raise ValueError("batch and vocabulary size must be positive integers.")
    if (
        logits_left > logits_right
        or top_k_left > top_k_right
        or top_p_left > top_p_right
    ):
        raise ValueError(
            "Each lower bound must be less than or equal to its upper bound."
        )

    dtype = resolve_dtype(data_type)
    return (
        batch,
        voc_size,
        logits_left,
        logits_right,
        top_k_left,
        top_k_right,
        top_p_left,
        top_p_right,
        dtype,
    )


def gen_top_k_top_p_sample_data(
    batch,
    voc_size,
    logitsLeft,
    logitsRight,
    topKsleft,
    topksRight,
    topPsleft,
    topPsRight,
    dtype,
):
    logits = np.random.uniform(
        logitsLeft, logitsRight, [int(batch), int(voc_size)]
    ).astype(dtype)
    topKs = np.random.uniform(topKsleft, topksRight, int(batch)).astype(np.int32)
    topPs = np.random.uniform(topPsleft, topPsRight, int(batch)).astype(dtype)

    logits.tofile("logits.bin")
    topKs.tofile("topKs.bin")
    topPs.tofile("topPs.bin")


if __name__ == "__main__":
    try:
        gen_top_k_top_p_sample_data(*parse_args(sys.argv[1:]))
    except ValueError as error:
        print(error, file=sys.stderr)
        sys.exit(1)
