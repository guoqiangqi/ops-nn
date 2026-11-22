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
from pathlib import Path
import numpy as np


def _clean_bin_files():
    for bin_file in Path(".").glob("*.bin"):
        if bin_file.is_file():
            bin_file.unlink()


def _resolve_dtype(data_type: int):
    if data_type == 0:
        import tensorflow as tf

        return tf.bfloat16.as_numpy_dtype
    if data_type == 1:
        return np.float16
    raise ValueError(f"Unsupported dataType: {data_type!r}")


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

    _clean_bin_files()
    logits.tofile("logits.bin")
    topKs.tofile("topKs.bin")
    topPs.tofile("topPs.bin")


if __name__ == "__main__":
    if len(sys.argv) != 10:
        print(
            "Usage: python gen_data.py <batch> <voc_size> <logitsLeft> <logitsRight> <topKsLeft> <topKsRight> <topPsLeft> <topPsRight> <dataType>",
            file=sys.stderr,
        )
        sys.exit(1)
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
    ) = [int(p) for p in sys.argv[1:]]
    if batch <= 0 or voc_size <= 0:
        raise ValueError(
            f"batch and voc_size must be positive, got ({batch}, {voc_size})"
        )
    dtype = _resolve_dtype(dataType)
    gen_top_k_top_p_sample_data(
        batch,
        voc_size,
        logitsLeft,
        logitsRight,
        topKsleft,
        topksRight,
        topPsleft,
        topPsRight,
        dtype,
    )
