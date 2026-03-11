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
    shape_str = shape_str.strip().strip("(").strip(")")
    if shape_str == "":
        return np.array([], dtype=np.int64)
    shape_list = [int(x) for x in shape_str.split(",") if x.strip() != ""]
    return np.array(shape_list, dtype=np.int64)


def parse_optional_shape(shape_str):
    if shape_str is None:
        return None
    shape_str = shape_str.strip().lower()
    if shape_str in ("none", "null", ""):
        return None
    return parse_str_to_shape_list(shape_str)


def sigmoid_cross_entropy_with_logits_grad(predict, target, dout, weight=None, pos_weight=None, reduction="none"):
    predict_f = predict.astype(np.float32)
    target_f = target.astype(np.float32)
    dout_f = dout.astype(np.float32)

    sigmoid = 1.0 / (1.0 + np.exp(-predict_f))

    if pos_weight is not None:
        pos_weight_f = pos_weight.astype(np.float32)
        pos_weight_b = np.broadcast_to(pos_weight_f, predict_f.shape)
        tmp = pos_weight_b * target_f
        grad = (tmp - target_f + 1.0) * sigmoid - tmp
    else:
        grad = sigmoid - target_f

    grad = grad * dout_f

    if weight is not None:
        weight_f = weight.astype(np.float32)
        weight_b = np.broadcast_to(weight_f, predict_f.shape)
        grad = grad * weight_b

    if reduction == "mean":
        grad = grad / float(predict_f.size)

    return grad.astype(np.float32)


def gen_data_and_golden(shape_str, d_type="float32", weight_shape_str="none", pos_weight_shape_str="none", reduction="none"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    weight_shape = parse_optional_shape(weight_shape_str)
    pos_weight_shape = parse_optional_shape(pos_weight_shape_str)

    rng = np.random.default_rng(0)
    predict = rng.uniform(-5.0, 5.0, size=tuple(shape)).astype(np_type)
    target = rng.integers(0, 2, size=tuple(shape)).astype(np_type)
    dout = rng.uniform(0.5, 1.5, size=tuple(shape)).astype(np_type)

    weight = None
    pos_weight = None
    if weight_shape is not None:
        weight = rng.uniform(0.5, 1.5, size=tuple(weight_shape)).astype(np_type)
    if pos_weight_shape is not None:
        pos_weight = rng.uniform(0.5, 1.5, size=tuple(pos_weight_shape)).astype(np_type)

    golden = sigmoid_cross_entropy_with_logits_grad(predict, target, dout, weight, pos_weight, reduction)

    predict.astype(np_type).tofile(f"{d_type}_predict.bin")
    target.astype(np_type).tofile(f"{d_type}_target.bin")
    dout.astype(np_type).tofile(f"{d_type}_dout.bin")
    if weight is not None:
        weight.astype(np_type).tofile(f"{d_type}_weight.bin")
    if pos_weight is not None:
        pos_weight.astype(np_type).tofile(f"{d_type}_pos_weight.bin")
    golden.astype(np.float32).tofile(f"{d_type}_golden_sigmoid_cross_entropy_with_logits_grad_v2.bin")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        print("Param num must be 6: <shape> <dtype> <weight_shape|none> <pos_weight_shape|none> <reduction|none|mean>.")
        exit(1)
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
