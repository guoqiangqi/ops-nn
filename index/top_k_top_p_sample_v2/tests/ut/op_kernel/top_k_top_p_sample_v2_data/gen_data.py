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
import tensorflow as tf


GENERATED_FILES = ("logits.bin", "topKs.bin", "topPs.bin", "q.bin", "minPs.bin")
DTYPE_MAP = {
    0: tf.bfloat16.as_numpy_dtype,  # bfloat16
    1: np.float16,  # float16
    2: np.float32,  # float32
}


def validate_inputs(args):
    if len(args) != 12:
        raise ValueError("expected 12 parameters")
    try:
        values = [int(value) for value in args]
    except ValueError as error:
        raise ValueError("all parameters must be integers") from error

    (
        batch,
        voc_size,
        logits_left,
        logits_right,
        top_ks_left,
        top_ks_right,
        top_ps_left,
        top_ps_right,
        data_type,
        input_is_logits,
        input_q,
        input_min_ps,
    ) = values
    if batch <= 0 or voc_size <= 0:
        raise ValueError("batch and voc_size must be positive")
    if logits_left > logits_right:
        raise ValueError("logitsLeft must not exceed logitsRight")
    if top_ks_left > top_ks_right:
        raise ValueError("topKsleft must not exceed topksRight")
    if top_ps_left > top_ps_right:
        raise ValueError("topPsleft must not exceed topPsRight")
    if data_type not in DTYPE_MAP:
        raise ValueError(f"unsupported dataType: {data_type}")
    if (
        input_is_logits not in {0, 1}
        or input_q not in {0, 1}
        or input_min_ps not in {0, 1}
    ):
        raise ValueError("inputIsLogits, InputQ and isInputMinPs must be 0 or 1")
    return values


def clean_generated_data_files(directory=Path(".")):
    for name in GENERATED_FILES:
        path = directory / name
        if path.is_file():
            path.unlink()


def gen_top_k_top_p_sample_v2_data(
    batch,
    voc_size,
    logitsLeft,
    logitsRight,
    topKsleft,
    topksRight,
    topPsleft,
    topPsRight,
    dtype,
    inputIsLogits,
    InputQ,
    isInputMinPs,
):
    logits = np.random.uniform(
        logitsLeft, logitsRight, [int(batch), int(voc_size)]
    ).astype(dtype)
    if inputIsLogits == 0:
        logits_max = np.max(logits, axis=-1, keepdims=True)
        logits_shifted = logits - logits_max
        exp_logits = np.exp(logits_shifted)
        logits_softmax = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
        logits_softmax.tofile("logits.bin")
    else:
        logits.tofile("logits.bin")

    topKs = np.random.uniform(topKsleft, topksRight, int(batch)).astype(np.int32)
    topPs = np.random.uniform(topPsleft, topPsRight, int(batch)).astype(dtype)

    topKs.tofile("topKs.bin")
    topPs.tofile("topPs.bin")

    if InputQ == 1:
        q = np.random.uniform(
            topPsleft, topPsRight, [int(batch), int(voc_size)]
        ).astype(np.float32)
        q.tofile("q.bin")

    if isInputMinPs == 1:
        minPs = np.random.uniform(-1, 2, int(batch)).astype(dtype)
        minPs.tofile("minPs.bin")


def main():
    try:
        values = validate_inputs(sys.argv[1:])
        clean_generated_data_files()
        *params, data_type, input_is_logits, input_q, input_min_ps = values
        (
            batch,
            voc_size,
            logits_left,
            logits_right,
            top_ks_left,
            top_ks_right,
            top_ps_left,
            top_ps_right,
        ) = params
        gen_top_k_top_p_sample_v2_data(
            batch,
            voc_size,
            logits_left,
            logits_right,
            top_ks_left,
            top_ks_right,
            top_ps_left,
            top_ps_right,
            DTYPE_MAP[data_type],
            input_is_logits,
            input_q,
            input_min_ps,
        )
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
