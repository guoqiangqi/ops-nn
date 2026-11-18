#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You should use this file only in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

__input__ = {"kernel": {"sorted_sparse_segment_mean_grad": "sorted_sparse_segment_mean_grad_input"}}


def sorted_sparse_segment_mean_grad_input(x, sorted_indices, pre_location_indices, segment_ids,
                                          output_dim0, **kwargs):
    """
    Input function for sorted_sparse_segment_mean_grad.
    All the parameters (names and order) follow @sorted_sparse_segment_mean_grad_proto.h without outputs.
    All the input Tensors are numpy.ndarray.

    Builds the sorted inputs the way the decomposition chain produces them:
    1. take the raw index values, clip them into [0, output_dim0);
    2. sort them ascending -> sorted_indices, and record the original
       positions -> pre_location_indices (argsort permutation);
    3. segment_ids stays in original order but must be sorted (TF
       SparseSegment* contract and the kernel segment-offset scan), so clip
       into [0, x.shape[0]) and sort ascending; force the last element to
       x.shape[0]-1 so the largest segment is always referenced;
    4. output_dim0 carries the output row count.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        List of input tensors
    """
    out_dim0 = int(kwargs["output_ori_shapes"][0][0])
    x_dim0 = x.shape[0]

    raw_indices = np.mod(np.asarray(sorted_indices), out_dim0).astype(sorted_indices.dtype)
    order = np.argsort(raw_indices, kind="stable")
    input_sorted_indices = raw_indices[order]
    input_pre_location = order.astype(pre_location_indices.dtype)

    input_segment_ids = np.mod(np.asarray(segment_ids), x_dim0).astype(segment_ids.dtype)
    input_segment_ids = np.sort(input_segment_ids)
    input_segment_ids[-1] = x_dim0 - 1

    input_output_dim0 = np.full(output_dim0.shape, out_dim0).astype(output_dim0.dtype)

    return [x, input_sorted_indices, input_pre_location, input_segment_ids, input_output_dim0]
