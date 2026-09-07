#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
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
import os
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip("(").strip(")")
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def gen_data_and_golden(shape_str, d_type="float16", eps=1e-5, zoom_scale=1.0):
    d_type_dict = {"float32": np.float32, "float16": np.float16}
    np_type = d_type_dict[d_type]
    shape = parse_str_to_shape_list(shape_str)
    size = np.prod(shape)
    num_col = shape[-1]
    num_row = size // num_col

    np.random.seed(2026)
    # 输入（fp16 存储）：x / res_in 主体输入，gamma / beta 仿射参数（单行）
    tmp_x = np.random.uniform(-2.0, 2.0, size).reshape(shape).astype(np_type)
    tmp_res_in = np.random.uniform(-2.0, 2.0, size).reshape(shape).astype(np_type)
    tmp_gamma = np.random.uniform(0.2, 1.2, num_col).astype(np_type)
    tmp_beta = np.random.uniform(-0.5, 0.5, num_col).astype(np_type)

    # golden（中间全程 fp32，对齐 kernel 运算顺序，输出转 fp16 RNE）：
    #   r = fp32(x) + zoomScale * fp32(res_in)
    #   mu = sum(r) / N            （先求和后除 N）
    #   var = sum((r - mu)^2) / N  （有偏方差，先求和后除 N）
    #   std = sqrt(var + eps)      （eps 在开方号内）
    #   result = fp16(fp32(gamma) * (r - mu) / std + fp32(beta))
    x_fp32 = tmp_x.astype(np.float32).reshape(num_row, num_col)
    res_fp32 = tmp_res_in.astype(np.float32).reshape(num_row, num_col)
    r = x_fp32 + np.float32(zoom_scale) * res_fp32
    mu = np.sum(r, axis=-1, keepdims=True) / np.float32(num_col)
    diff = r - mu
    var = np.sum(diff * diff, axis=-1, keepdims=True) / np.float32(num_col)
    std = np.sqrt(var + np.float32(eps))
    gamma_fp32 = tmp_gamma.astype(np.float32)
    beta_fp32 = tmp_beta.astype(np.float32)
    tmp_golden = (gamma_fp32 * diff / std + beta_fp32).astype(np_type).reshape(shape)

    tmp_x.astype(np_type).tofile(f"{d_type}_x_post_layer_norm.bin")
    tmp_res_in.astype(np_type).tofile(f"{d_type}_res_in_post_layer_norm.bin")
    tmp_gamma.astype(np_type).tofile(f"{d_type}_gamma_post_layer_norm.bin")
    tmp_beta.astype(np_type).tofile(f"{d_type}_beta_post_layer_norm.bin")
    tmp_golden.astype(np_type).tofile(f"{d_type}_golden_post_layer_norm.bin")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Param num must be 5: shape, d_type, eps, zoom_scale.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(
        sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
    )
