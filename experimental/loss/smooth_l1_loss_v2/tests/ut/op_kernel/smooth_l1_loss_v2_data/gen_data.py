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
import os
import numpy as np

def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",") if x.strip() != ""]
    return np.array(shape_list, dtype=np.int64)

def float32_to_bfloat16(x):
    x_fp32 = x.astype(np.float32, copy=False)
    u32 = x_fp32.view(np.uint32)
    return (u32 >> 16).astype(np.uint16)

def bfloat16_to_float32(x):
    u32 = x.astype(np.uint32) << 16
    return u32.view(np.float32)

def smooth_l1_loss_v2(predict, label, sigma=1.0):
    diff = predict - label
    abs_diff = np.abs(diff)
    mask = abs_diff < sigma
    loss = np.where(mask, 0.5 * diff ** 2 / sigma, abs_diff - 0.5 * sigma)
    return loss

def gen_data_and_golden(shape_str, d_type="float32", sigma=1.0):
    if d_type not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"Unsupported dtype: {d_type}")
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)

    np.random.seed(0)
    predict_f = np.random.uniform(-2, 2, size).reshape(shape).astype(np.float32)
    label_f = np.random.uniform(-2, 2, size).reshape(shape).astype(np.float32)

    loss_f = smooth_l1_loss_v2(predict_f, label_f, sigma=sigma).astype(np.float32)

    if d_type == "float32":
        predict = predict_f
        label = label_f
        loss = loss_f
    elif d_type == "float16":
        predict = predict_f.astype(np.float16)
        label = label_f.astype(np.float16)
        loss = loss_f.astype(np.float16)
    else:
        predict = float32_to_bfloat16(predict_f)
        label = float32_to_bfloat16(label_f)
        loss = float32_to_bfloat16(loss_f)

    predict.tofile(f"{d_type}_input_t_predict.bin")
    label.tofile(f"{d_type}_input_t_label.bin")
    loss.tofile(f"{d_type}_golden_t_loss.bin")

if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        print("Param num must be 3 or 4.")
        exit(1)
    os.system("rm -rf *.bin")
    sigma = 1.0 if len(sys.argv) == 3 else float(sys.argv[3])
    gen_data_and_golden(sys.argv[1], sys.argv[2], sigma)