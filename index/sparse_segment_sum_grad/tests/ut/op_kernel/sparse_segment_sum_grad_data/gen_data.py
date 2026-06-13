#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# This program is free software, you can redistribute it and/or modify it.
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
# BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import sys
import os
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip('(').strip(')')
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list)


def gen_data_and_golden(grad_shape_str, indices_shape_str, segment_ids_shape_str, output_dim0_str,
                        grad_dtype="float32", indices_dtype="int32", segment_ids_dtype="int32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "bfloat16": np.float32,  # numpy doesn't have bfloat16, use float32
        "double": np.float64,
        "int32": np.int32,
        "int64": np.int64
    }

    grad_np_type = d_type_dict[grad_dtype]
    indices_np_type = d_type_dict[indices_dtype]
    segment_ids_np_type = d_type_dict[segment_ids_dtype]

    grad_shape = parse_str_to_shape_list(grad_shape_str)
    indices_shape = parse_str_to_shape_list(indices_shape_str)
    segment_ids_shape = parse_str_to_shape_list(segment_ids_shape_str)
    output_dim0 = int(output_dim0_str)

    # Generate grad data
    grad_size = np.prod(grad_shape)
    tmp_grad = np.random.uniform(-1.0, 1.0, size=grad_size).reshape(grad_shape).astype(grad_np_type)

    # Generate indices: random integers in [0, output_dim0)
    K = int(indices_shape[0])
    tmp_indices = np.random.randint(0, output_dim0, size=K).astype(indices_np_type)

    # Generate segment_ids: random integers in [0, grad_shape[0])
    tmp_segment_ids = np.random.randint(0, int(grad_shape[0]), size=K).astype(segment_ids_np_type)

    # Generate output_dim0 as scalar
    tmp_output_dim0 = np.array([output_dim0], dtype=np.int32)

    # Compute golden: output[indices[j]] += grad[segment_ids[j]]
    inner_shape = grad_shape[1:]
    tmp_golden = np.zeros((output_dim0,) + tuple(inner_shape), dtype=grad_np_type)
    for j in range(K):
        idx = int(tmp_indices[j])
        seg_id = int(tmp_segment_ids[j])
        tmp_golden[idx] += tmp_grad[seg_id]

    # Save files
    prefix = f"{grad_dtype}_{indices_dtype}_{segment_ids_dtype}"
    tmp_grad.astype(grad_np_type).tofile(f"{prefix}_grad_sparse_segment_sum_grad.bin")
    tmp_indices.astype(indices_np_type).tofile(f"{prefix}_indices_sparse_segment_sum_grad.bin")
    tmp_segment_ids.astype(segment_ids_np_type).tofile(f"{prefix}_segment_ids_sparse_segment_sum_grad.bin")
    tmp_output_dim0.tofile(f"{prefix}_output_dim0_sparse_segment_sum_grad.bin")
    tmp_golden.astype(grad_np_type).tofile(f"{prefix}_golden_sparse_segment_sum_grad.bin")


if __name__ == "__main__":
    if len(sys.argv) != 8:
        print("Usage: gen_data.py <grad_shape> <indices_shape> <segment_ids_shape> <output_dim0> <grad_dtype> <indices_dtype> <segment_ids_dtype>")
        exit(1)
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4],
                        sys.argv[5], sys.argv[6], sys.argv[7])
