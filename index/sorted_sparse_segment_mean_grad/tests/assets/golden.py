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

__golden__ = {"kernel": {"sorted_sparse_segment_mean_grad": "sorted_sparse_segment_mean_grad_golden"}}


def sorted_sparse_segment_mean_grad_golden(x, sorted_indices, pre_location_indices, segment_ids,
                                           output_dim0, **kwargs):
    """
    Golden function for sorted_sparse_segment_mean_grad.
    All the parameters (names and order) follow @sorted_sparse_segment_mean_grad_proto.h without outputs.
    All the input Tensors are numpy.ndarray.

    Semantics (per op_kernel/arch35/sorted_sparse_segment_mean_grad_simt_base.h):
    for each output row m, y[m] = sum over k with sorted_indices[k] == m of
    x[segment_ids[pre_location_indices[k]]] / count(segment_ids[pre_location_indices[k]]),
    where count(s) is the number of occurrences of s in segment_ids.
    pre_location_indices therefore maps each sorted position back to its
    original position in segment_ids. The golden expresses this with
    tf.sparse.segment_mean_grad by passing the position-matched segment ids
    segment_ids[pre_location_indices] (reordering preserves per-segment counts).

    Verified against examples/test_geir_sorted_sparse_segment_mean_grad.cpp
    (identity location: x={2,4}, sorted_indices={0,1,2}, segment_ids={0,0,1},
    output_dim0=3 yields y={1,1,4}) and against a non-identity-location case
    (x={2,4,8}, original indices={2,0,1}, segment_ids={0,0,1} yields y={1,4,1}).

    sorted_indices and segment_ids must be sorted per the proto contract;
    sorted inputs are a legal subset of the TF API (value-indexed computation).

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import tensorflow as tf

    input_x = x
    input_x_dtype = x.dtype
    if input_x_dtype.name == "bfloat16":
        input_x = input_x.astype("float32")

    matched_segment_ids = np.asarray(segment_ids)[np.asarray(pre_location_indices)]

    tf.compat.v1.disable_v2_behavior()
    result = tf.sparse.segment_mean_grad(input_x, sorted_indices, matched_segment_ids, output_dim0)
    init_op = tf.compat.v1.global_variables_initializer()
    with tf.compat.v1.Session() as sess:
        sess.run(init_op)
        output = sess.run(result)
    res_output = output.astype(input_x_dtype)
    return np.array(res_output)
