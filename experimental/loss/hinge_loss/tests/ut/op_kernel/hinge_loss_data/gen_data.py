# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import sys
import numpy as np


def hinge_loss_golden(predict, target):
    return np.maximum(0.0, 1.0 - target * predict)


def pack_bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(
        np.uint16
    )


def clean_generated_bin_files(dtype):
    file_names = (
        f"{dtype}_predict_t_hinge_loss.bin",
        f"{dtype}_target_t_hinge_loss.bin",
        f"{dtype}_golden_loss_t_hinge_loss.bin",
        f"{dtype}_output_loss_t_hinge_loss.bin",
    )
    for file_name in file_names:
        if os.path.isfile(file_name):
            os.remove(file_name)


def generate(shape_text, dtype):
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError(
            f"Unsupported dtype: {dtype}, must be float32, float16, or bfloat16"
        )
    shape = tuple(
        int(value.strip())
        for value in shape_text.strip("()").split(",")
        if value.strip()
    )
    size = int(np.prod(shape))
    predict = np.resize(
        np.array([-2.0, -1.0, 0.0, 0.5, 1.0, 2.0], dtype=np.float32), size
    ).reshape(shape)
    target = np.resize(np.array([1.0, -1.0], dtype=np.float32), size).reshape(shape)
    golden = hinge_loss_golden(predict, target)
    if dtype == "bfloat16":
        predict_data = pack_bf16(predict)
        target_data = pack_bf16(target)
        golden_data = pack_bf16(golden)
        clean_generated_bin_files(dtype)
        predict_data.tofile("bfloat16_predict_t_hinge_loss.bin")
        target_data.tofile("bfloat16_target_t_hinge_loss.bin")
        golden_data.tofile("bfloat16_golden_loss_t_hinge_loss.bin")
        return
    np_dtype = np.float16 if dtype == "float16" else np.float32
    predict_data = predict.astype(np_dtype)
    target_data = target.astype(np_dtype)
    golden_data = golden.astype(np_dtype)
    clean_generated_bin_files(dtype)
    predict_data.tofile(f"{dtype}_predict_t_hinge_loss.bin")
    target_data.tofile(f"{dtype}_target_t_hinge_loss.bin")
    golden_data.tofile(f"{dtype}_golden_loss_t_hinge_loss.bin")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: gen_data.py <shape> <float32|float16|bfloat16>")
    generate(sys.argv[1], sys.argv[2])
