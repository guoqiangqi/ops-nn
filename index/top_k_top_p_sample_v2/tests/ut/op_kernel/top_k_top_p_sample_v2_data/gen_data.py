#!/usr/bin/env python3
# coding: utf-8
# This program is free software, you can redistribute it and/or modify.
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf


def clean_generated_bin_files():
    for file_name in ("logits.bin", "topKs.bin", "topPs.bin", "q.bin", "minPs.bin"):
        file_path = Path(file_name)
        if file_path.is_file():
            file_path.unlink()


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
        logits = logits_softmax

    topKs = np.random.uniform(topKsleft, topksRight, int(batch)).astype(np.int32)
    topPs = np.random.uniform(topPsleft, topPsRight, int(batch)).astype(dtype)

    q = None
    if InputQ == 1:
        q = np.random.uniform(
            topPsleft, topPsRight, [int(batch), int(voc_size)]
        ).astype(np.float32)

    minPs = None
    if isInputMinPs == 1:
        minPs = np.random.uniform(-1, 2, int(batch)).astype(dtype)

    clean_generated_bin_files()
    logits.tofile("logits.bin")
    topKs.tofile("topKs.bin")
    topPs.tofile("topPs.bin")
    if q is not None:
        q.tofile("q.bin")
    if minPs is not None:
        minPs.tofile("minPs.bin")


DTYPE_MAP = {
    0: tf.bfloat16.as_numpy_dtype,  # bfloat16
    1: np.float16,  # float16
    2: np.float32,  # float32
}

if __name__ == "__main__":
    if len(sys.argv) != 13:
        raise SystemExit("Expected 12 integer arguments")
    (
        batch,
        voc_size,
        logitsLeft,
        logitsRight,
        topKsleft,
        topksRight,
        topPsleft,
        topPsRight,
        dataType,
        inputIsLogits,
        InputQ,
        isInputMinPs,
    ) = [int(p) for p in sys.argv[1:]]
    dtype = DTYPE_MAP[dataType]
    gen_top_k_top_p_sample_v2_data(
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
    )
